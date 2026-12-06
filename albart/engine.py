"""DJ Engine — state owner.

Owns the ``DJState``, runs the poll loop, dispatches commands to effects,
and provides thread-safe snapshots for the server.

Threading model:
  - Engine thread: runs ``run()``; each tick holds ``_tick_mutex`` from
    reading the state to publishing the new one.
  - Server threads: read via ``get_snapshot()``.  ``update_param`` and
    ``enqueue_action`` are queued and re-applied by the tick, so they are
    never lost to a tick in flight.  ``skip()`` and ``new_set()`` still run
    on the server thread, but under ``_tick_mutex``, so they never
    interleave with a tick or with each other.
  - UDP listener thread: writes to its own locked field; engine reads
    via ``UDPListener.get_latest()``.
  - Ingestion thread: background ThreadPoolExecutor for on-the-fly
    track ingestion (max 1 worker).
"""

from __future__ import annotations

import logging
import time
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from albart.core.commands import (
    BroadcastToMapCommand,
    Command,
    ComputeLongHopTargetCommand,
    ComputeMoodMaskCommand,
    ComputeTransitTargetCommand,
    FindNeighborsCommand,
    IngestTrackCommand,
    PlayTrackCommand,
    ResumePlaybackCommand,
    UpdateOrbitPositionCommand,
)
from albart.core.navigation import (
    PLAY_LEAD_MS,
    on_activate,
    on_neighbors_found,
    on_pick_failed,
    on_poll_tick,
    on_track_played,
)
from albart.core.orbit_logic import transit_done
from albart.core.state import DJState, PlaybackSnapshot
from albart.effects.broadcast import BroadcastClient
from albart.effects.database import DatabaseClient
from albart.effects.playback import MetadataClient, PlaybackClient
from albart.effects.udp_listener import UDPListener
from albart.utils import DATA_DIR

logger = logging.getLogger(__name__)

POLL_INTERVAL_SECONDS = 5.0

OVERRIDE_PATH = DATA_DIR / "dj_override.txt"


class Engine:
    """Single-threaded DJ engine.

    The server interacts via:
      - ``get_snapshot()`` — thread-safe read of immutable state
      - ``update_param(name, value)`` — thread-safe parameter updates
      - ``enqueue_action(action)`` — thread-safe action queue
    """

    def __init__(
        self,
        db: DatabaseClient,
        playback: PlaybackClient,
        broadcast: BroadcastClient,
        udp_listener: UDPListener,
        *,
        mode: str = "exact",
        temperature: float = 0.5,
        hop_multiplier: float = 5.0,
        hop_interval_minutes: float = 30.0,
        projector=None,  # UmapProjector | None
        norm_target: float = 0.12,
    ) -> None:
        self._db = db
        self._playback = playback
        self._broadcast = broadcast
        self._udp = udp_listener
        self._projector = projector
        self._norm_target = norm_target

        self._state = DJState(
            mode=mode,
            temperature=temperature,
            hop_multiplier=hop_multiplier,
            hop_interval_seconds=hop_interval_minutes * 60.0,
            total_tracks=db.get_total_tracks(),
        )
        self._lock = threading.Lock()
        # Serializes whole read → compute → publish sequences (a tick, a
        # skip, a new set) so none of them overwrites another's result.
        self._tick_mutex = threading.RLock()
        self._play_failed = False   # set by _execute_commands when Spotify refuses a play
        self._stop_event = threading.Event()
        self._rng = np.random.default_rng()

        # Derived data (not in state — cached here)
        self._mood_mask: Optional[frozenset[str]] = None
        self._track_artists: dict[str, str] = {}
        self._target_embeddings: dict[str, np.ndarray] = {}

        # Action queue for server → engine communication
        self._action_queue: list[Callable[[DJState], DJState]] = []
        self._action_lock = threading.Lock()

        # Background ingestion of unknown tracks
        self._ingestion_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="Ingest",
        )
        self._ingestion_futures: dict[str, Future] = {}
        # Tracks whose ingestion failed this session — not retried, so a
        # track with no preview does not hammer Spotify/Deezer/iTunes on
        # every tick for as long as it plays.
        self._ingest_failed: set[str] = set()
        self._clap_model = None  # lazy-loaded on first ingestion
        self._clap_lock = threading.Lock()
        self._display_cache: dict[str, tuple[str | None, str | None]] = {}

    # ── Thread-safe interface for the server ──────────────────────────

    def get_snapshot(self) -> DJState:
        """Return a read-only snapshot of the current state."""
        with self._lock:
            return self._state

    def get_mood_in_count(self) -> int:
        """Number of tracks passing the mood filter."""
        if self._mood_mask is not None:
            return len(self._mood_mask)
        return self._state.total_tracks

    def update_param(self, name: str, value: Any) -> None:
        """Thread-safe parameter update from the server.

        Applied at once so snapshots show it, and also queued: a tick in
        flight publishes a state computed before this call, and re-applies
        the queue when it does, so the update is never lost.
        """
        self.enqueue_action(lambda s: s.model_copy(update={name: value}))
        with self._lock:
            self._state = self._state.model_copy(update={name: value})

    def enqueue_action(self, action: Callable[[DJState], DJState]) -> None:
        """Enqueue a state-modifying action from the server thread."""
        with self._action_lock:
            self._action_queue.append(action)

    def activate(self, resumed: bool = False) -> None:
        """Hand control to the DJ and make sure music follows.

        Unlike ``update_param("dj_active", True)``, this arms stall recovery
        when nothing is playing, so the DJ cannot end up active but silent.
        """
        now = time.monotonic()
        self.enqueue_action(lambda s: on_activate(s, now, resumed))
        with self._lock:
            self._state = on_activate(self._state, now, resumed)

    def play(self, track_id: str) -> bool:
        """Play a specific track now.  Called from server thread.

        Goes through the same override path as a map click, so history,
        the pending pick and ``dj_active`` are all kept consistent.
        Returns False if the track could not be started.
        """
        from albart.core.navigation import on_override
        with self._tick_mutex:
            try:
                before = self._read_for_update()
                self._publish(before)
                now = time.monotonic()
                result = on_override(before, track_id, now)
                if result.log_message:
                    logger.info(result.log_message)
                self._play_failed = False
                state = self._execute_commands(result.state, result.commands, None, now)
                if self._play_failed:
                    # Nothing changed: a paused DJ stays visibly paused
                    # rather than active with nothing playing.
                    return False
                self._publish(state)
                return True
            except Exception:
                logger.exception("Play failed for %s", track_id)
                return False

    def request_stop(self) -> None:
        """Signal the engine to stop (wakes the loop immediately)."""
        self._stop_event.set()
        self.update_param("stop_requested", True)

    def skip(self) -> Optional[str]:
        """Immediately pick the next track and play it.  Called from server thread.

        Returns the track_id played, or None on failure.
        """
        with self._tick_mutex:
            try:
                return self._skip()
            except Exception:
                logger.exception("Skip failed")
                return None

    def new_set(self) -> Optional[str]:
        """Force a long hop — pick and play immediately.  Called from server thread.

        Returns the track_id played, or None on failure.
        """
        with self._tick_mutex:
            try:
                return self._new_set()
            except Exception:
                logger.exception("New set failed")
                return None

    def _skip(self) -> Optional[str]:
        state = self._read_for_update()
        # Queued actions are consumed by the read; publish them now so a
        # failure below cannot lose them.
        self._publish(state)
        if not state.history:
            return None

        # Asking the DJ for a track puts it back in control; otherwise a
        # paused DJ plays this one track and then stalls in silence.
        state = state.model_copy(update={"dj_active": True})
        if state.next_pick is not None:
            # The pending pick is replaced: it gives back the orbit step
            # or set change it had claimed.
            state = on_pick_failed(state).model_copy(update={
                "next_pick": None, "monitored_track": None,
            })

        now = time.monotonic()
        last_tid = state.history[-1]

        # In orbit transit, skip should play the already-queued next_pick
        # if one exists (the engine eagerly picks in orbit mode). This avoids
        # double-consuming transit steps.
        if state.orbit is not None and state.orbit.phase.value == "transit" and state.next_pick:
            next_tid = state.next_pick
            state = state.model_copy(update={
                "next_pick": None,
                "monitored_track": None,
            })
            success = self._playback.play_track(next_tid)
            if not success:
                return None
            result = on_track_played(state, next_tid, now)
            state = result.state
            state = self._execute_commands(state, result.commands, None, now)
            state = self._check_orbit_arrival(state, next_tid, now)
            self._publish(state)
            track = self._db.get_track(next_tid)
            name = f"{track.title} — {track.artist}" if track else next_tid
            logger.info("▶  SKIP → %s  [played: %d / %d]", name, len(state.played), state.total_tracks)
            return next_tid

        # Pick a new track
        anchor_ids = frozenset(
            a.track_id for a in state.orbit.anchors
        ) if state.orbit else frozenset()
        mood_ids = self._mood_mask if state.mood.descriptors else None

        if state.orbit is not None and state.orbit.phase.value == "dwell":
            # Orbit dwell: 25D neighbor around anchor (exclude anchor tracks)
            anchor_tid = state.orbit.anchors[state.orbit.current_index].track_id
            target = self._db.get_embedding_25d(anchor_tid)
            if target is not None:
                exclude = state.played | anchor_ids
                candidates = self._db.find_neighbors_25d(
                    target, 100, exclude, mood_ids,
                )
            else:
                candidates = []
        else:
            # Normal hop: 25D neighbor from current track
            target = self._db.get_embedding_25d(last_tid)
            if target is not None:
                candidates = self._db.find_neighbors_25d(
                    target, 100, state.played,
                    self._mood_mask,
                )
            else:
                candidates = []

        if not candidates:
            return None

        track_artists = self._db.get_artists_for_tracks([c[0] for c in candidates])
        result = on_neighbors_found(
            state, candidates, track_artists, "normal", now, self._rng,
        )
        next_tid = result.state.next_pick
        if next_tid is None:
            return None

        # Play immediately
        success = self._playback.play_track(next_tid)
        if not success:
            return None

        state, _ = self._record_play(result.state, next_tid, now, None, "SKIP → ")
        self._publish(state)
        return next_tid

    def _new_set(self) -> Optional[str]:
        state = self._read_for_update()
        self._publish(state)
        if not state.history:
            return None

        # Asking the DJ for a track puts it back in control; otherwise a
        # paused DJ plays this one track and then stalls in silence.
        state = state.model_copy(update={"dj_active": True})
        if state.next_pick is not None:
            # The pending pick is replaced: it gives back the orbit step
            # or set change it had claimed.
            state = on_pick_failed(state).model_copy(update={
                "next_pick": None, "monitored_track": None,
            })

        now = time.monotonic()

        # For orbit mode with force_transit, start transit then pick
        if state.orbit is not None:
            from albart.core.orbit_logic import start_transit
            last_tid = state.history[-1]
            next_anchor_idx = (state.orbit.current_index + 1) % len(state.orbit.anchors)
            anchor_tid = state.orbit.anchors[next_anchor_idx].track_id
            initial_dist = self._db.compute_initial_transit_distance(last_tid, anchor_tid)
            orbit = start_transit(state.orbit, initial_distance=initial_dist, start_tid=last_tid)
            state = state.model_copy(update={
                "orbit": orbit,
                "pending_hop_type": "ORBIT TRANSIT",
            })
            target = self._db.compute_transit_target(last_tid, anchor_tid, 0.1)
            if target is not None:
                candidates = self._db.find_neighbors_25d(
                    target, 100, state.played,
                    self._mood_mask,
                )
            else:
                candidates = []
        elif len(state.history) >= 2:
            # Long hop: extrapolate trajectory in 25D
            target = self._db.compute_long_hop_target(
                state.history[-2], state.history[-1],
                state.hop_multiplier, self._rng,
            )
            state = state.model_copy(update={
                "pending_hop_type": "NEW SET",
                "last_hop_time": now,
            })
            if target is not None:
                candidates = self._db.find_neighbors_25d(
                    target, 20, state.played,
                    self._mood_mask,
                )
            else:
                candidates = []
        else:
            # Not enough history for long hop — do a normal hop
            target = self._db.get_embedding_25d(state.history[-1])
            state = state.model_copy(update={"pending_hop_type": "NEW SET"})
            if target is not None:
                candidates = self._db.find_neighbors_25d(
                    target, 100, state.played,
                    self._mood_mask,
                )
            else:
                candidates = []

        if not candidates:
            return None

        track_artists = self._db.get_artists_for_tracks([c[0] for c in candidates])
        result = on_neighbors_found(
            state, candidates, track_artists, "NEW SET", now, self._rng,
        )
        next_tid = result.state.next_pick
        if next_tid is None:
            return None

        success = self._playback.play_track(next_tid)
        if not success:
            return None

        state, _ = self._record_play(result.state, next_tid, now, None, "NEW SET → ")
        self._publish(state)
        return next_tid

    @property
    def db(self) -> DatabaseClient:
        """Expose database client for server queries."""
        return self._db

    @property
    def playback(self) -> PlaybackClient:
        """Expose playback client for server-initiated actions."""
        return self._playback

    # ── Main loop ────────────────────────────────────────────────────

    def run(self, seed_track_id: Optional[str] = None, autoplay: bool = True) -> None:
        """Main engine loop.  Runs in the DJ thread.

        ``autoplay=False`` (server auto-start) never starts music by itself.
        """
        try:
            self._udp.start()
        except Exception:
            logger.exception("Live-audio listener failed to start — continuing without it")

        # A map click left over from an earlier session must not play now.
        try:
            OVERRIDE_PATH.unlink(missing_ok=True)
        except OSError as e:
            logger.warning("Could not clear stale override file: %s", e)

        # Seed
        with self._tick_mutex:
            with self._lock:
                state = self._state
            try:
                state = self._seed(state, seed_track_id, autoplay)
            except Exception:
                logger.exception("Seeding failed — waiting for playback to start")
            self._publish(state)

        try:
            while not self._stop_event.is_set():
                if self._stop_event.wait(self._seconds_until_next_tick()):
                    break
                self.tick()
        except KeyboardInterrupt:
            pass
        with self._lock:
            played = len(self._state.played)
        logger.info("Engine stopped. Played %d tracks.", played)

    def _seconds_until_next_tick(self) -> float:
        """Normally the poll interval; sooner when a pick is waiting for the
        current track to end, so the next track starts just before it does
        instead of up to one poll interval late."""
        with self._lock:
            state = self._state
        pb = state.playback
        if state.next_pick is None or not pb.is_playing or pb.duration_ms <= 0:
            return POLL_INTERVAL_SECONDS
        elapsed_ms = (time.monotonic() - pb.snapshot_time) * 1000.0
        if elapsed_ms > (POLL_INTERVAL_SECONDS + 1) * 1000.0:
            # The snapshot is old, so polls are failing: keep the normal
            # pace rather than retrying twice a second through an outage.
            return POLL_INTERVAL_SECONDS
        remaining_ms = pb.duration_ms - pb.progress_ms - elapsed_ms
        # Wake when a little less than PLAY_LEAD_MS remains.
        until_lead = (remaining_ms - (PLAY_LEAD_MS - 500)) / 1000.0
        return max(0.5, min(POLL_INTERVAL_SECONDS, until_lead))

    def tick(self) -> None:
        """One poll cycle: gather inputs → pure logic → effects → publish.

        Never raises.  An exception anywhere in the cycle is logged and the
        state reached so far is published, so one bad tick (a database
        blip, a failed model load) cannot end the DJ.
        """
        with self._tick_mutex:
            with self._lock:
                state = self._state
            try:
                # Process queued actions from the server
                state = self._apply_queued(state)
                if state.stop_requested:
                    return
                self._target_embeddings.clear()

                # Gather external inputs
                playback = self._playback.poll_playback()
                live_emb, _ = self._udp.get_latest()
                override = self._check_override(state)
                now = time.monotonic()

                # Call pure logic
                result = on_poll_tick(
                    state,
                    playback,
                    now,
                    override_tid=override,
                    has_live_emb=live_emb is not None,
                )
                if result.log_message:
                    logger.info(result.log_message)

                # Execute commands
                before = state
                self._play_failed = False
                state = result.state
                state = self._execute_commands(state, result.commands, live_emb, now)
                if override is not None and self._play_failed:
                    # A map click that Spotify refused changes nothing: a
                    # paused DJ stays visibly paused instead of becoming
                    # active with nothing playing.
                    logger.warning("Map click on %s could not be played — ignored", override)
                    state = before

                # Patch transit initial distance if pure logic started transit
                # with a placeholder (it can't call the database)
                state = self._patch_transit_distance(state)

                # In roomear mode, broadcast live embedding every tick
                if state.mode == "roomear" and live_emb is not None and state.history:
                    self._broadcast.broadcast_raw(live_emb, state.history[-1])

                # Check if current track is unknown → trigger ingestion
                state = self._maybe_ingest_unknown(state)

                # Check completed ingestion futures
                state = self._check_ingestion_completions(state)
            except Exception:
                logger.exception("Engine tick failed — continuing")
            finally:
                self._publish(state)

    def _read_for_update(self) -> DJState:
        """Current state with everything queued by server threads applied.

        Start any read → compute → publish sequence from this, so an
        earlier queued update (e.g. a pause) cannot be re-applied on top
        of a later decision (e.g. the skip that reactivates the DJ).
        """
        with self._lock:
            state = self._state
        return self._apply_queued(state)

    def _publish(self, state: DJState) -> None:
        """Publish a newly computed state.

        Re-applies anything queued by server threads while it was being
        computed, so their updates are not overwritten.
        """
        state = self._apply_queued(state)
        with self._lock:
            self._state = state

    # ── Seeding ──────────────────────────────────────────────────────

    def _seed(
        self,
        state: DJState,
        seed_track_id: Optional[str] = None,
        autoplay: bool = True,
    ) -> DJState:
        """Decide where the session starts.

        * An explicit seed (asked for by the user, or the first orbit
          anchor) is played, unless it is already what is playing.
        * With no seed, continue from whatever Spotify is playing.
        * With nothing playing: ``autoplay`` (the user pressed Start)
          starts a random track; otherwise (the server came up by itself)
          the DJ does not start music on its own — a paused track is
          adopted with the DJ paused, and an idle Spotify is waited for.
        """
        if seed_track_id is None and state.orbit is not None:
            anchor_tid = state.orbit.anchors[state.orbit.current_index].track_id
            if anchor_tid:
                seed_track_id = anchor_tid
                logger.info("Seeding from orbit anchor: %s", seed_track_id)

        pb = self._playback.poll_playback()
        now = time.monotonic()

        if seed_track_id is not None:
            if pb.current_track_id == seed_track_id and pb.is_playing:
                return self._adopt(state, seed_track_id, now)
            if self._db.get_embedding_25d(seed_track_id) is None:
                logger.warning("Seed %s is not on the map — ignoring it", seed_track_id)
            elif self._playback.play_track(seed_track_id):
                state, _ = self._record_play(state, seed_track_id, now, None, "SEED → ")
                return state
            else:
                logger.warning("Could not start seed %s (no active device?)", seed_track_id)
                if not pb.is_playing:
                    return state

        if pb.current_track_id and pb.is_playing:
            return self._adopt(state, pb.current_track_id, now)

        if not autoplay:
            if pb.current_track_id:
                logger.info("Spotify is paused — the DJ starts paused; press Resume to carry on")
                state = self._adopt(state, pb.current_track_id, now)
                return state.model_copy(update={"dj_active": False, "playback": pb})
            logger.info("Nothing is playing — waiting for playback to start")
            return state

        # The user asked for a session with nothing playing: start somewhere.
        seed_track_id = self._db.random_track_id()
        if seed_track_id:
            if self._playback.play_track(seed_track_id):
                state, _ = self._record_play(state, seed_track_id, now, None, "SEED → ")
            else:
                logger.info("No Spotify device available — waiting for user to start")
        return state

    def _adopt(self, state: DJState, track_id: str, now: float) -> DJState:
        """Take a track Spotify already has as the current position."""
        if self._db.get_embedding_25d(track_id) is not None:
            logger.info("Continuing from: %s", track_id)
        else:
            logger.info("Current track not in library — ingesting in background")
            self._start_ingestion(state, track_id)
        return state.model_copy(update={
            "played": state.played | {track_id},
            "history": (*state.history, track_id),
            "last_hop_time": now,
        })

    # ── Command execution ────────────────────────────────────────────

    def _record_play(
        self,
        state: DJState,
        track_id: str,
        now: float,
        live_emb: Optional[np.ndarray],
        prefix: str = "",
    ) -> tuple[DJState, Optional[str]]:
        """Book-keeping after Spotify accepted a play: the one path shared
        by the poll loop, skip and new set.

        The track is playing whatever happens next, so nothing after
        ``on_track_played`` may lose that fact: follow-up work (logging,
        map broadcast, orbit arrival) is guarded.  Otherwise the caller
        would publish the pre-play state and start the same track again.
        """
        result = on_track_played(state, track_id, now)
        state = result.state
        try:
            title, artist = self._get_track_display(track_id)
            name = f"{title} — {artist}" if title else track_id
            suffix = f" ═══ {result.log_message}" if result.log_message else ""
            logger.info(
                "▶  %s%s  [played: %d / %d]%s",
                prefix, name, len(state.played), state.total_tracks, suffix,
            )
            state = self._execute_commands(state, result.commands, live_emb, now)
            state = self._check_orbit_arrival(state, track_id, now)
        except Exception:
            logger.exception("Follow-up after starting %s failed — the track is playing", track_id)
        return state, result.log_message

    def _execute_commands(
        self,
        state: DJState,
        commands: list[Command],
        live_emb: Optional[np.ndarray],
        now: float,
    ) -> DJState:
        """Execute commands and feed results back into logic."""
        for cmd in commands:
            if isinstance(cmd, PlayTrackCommand):
                # A pause or stop may have arrived while this tick was
                # polling or searching; it wins over an automatic play.
                state = self._apply_queued(state)
                if state.stop_requested or not state.dj_active:
                    logger.info("Play of %s dropped — the DJ was paused or stopped meanwhile", cmd.track_id)
                    continue
                if self._playback.play_track(cmd.track_id):
                    state, _ = self._record_play(state, cmd.track_id, now, live_emb)
                else:
                    self._play_failed = True
                    if state.next_pick is None:
                        # Keep the pick so the retry plays the same track
                        # rather than picking again (which would consume
                        # orbit steps).
                        state = state.model_copy(update={"next_pick": cmd.track_id})

            elif isinstance(cmd, FindNeighborsCommand):
                state = self._execute_find_neighbors(state, cmd, live_emb, now)

            elif isinstance(cmd, ComputeTransitTargetCommand):
                state = self._execute_transit_target(state, cmd, live_emb, now)

            elif isinstance(cmd, ComputeLongHopTargetCommand):
                state = self._execute_long_hop(state, cmd, live_emb, now)

            elif isinstance(cmd, BroadcastToMapCommand):
                # The map is a display: nothing here may disturb playback.
                try:
                    self._broadcast_to_map(state, live_emb)
                except Exception as e:
                    logger.warning("Map broadcast failed: %s", e)

            elif isinstance(cmd, ResumePlaybackCommand):
                self._playback.resume()
                logger.info("Resumed paused playback")

            elif isinstance(cmd, ComputeMoodMaskCommand):
                self._execute_mood_mask(cmd)

            elif isinstance(cmd, UpdateOrbitPositionCommand):
                pass  # Progress tracked via state.orbit.last_played_tid

            elif isinstance(cmd, IngestTrackCommand):
                state = self._start_ingestion(state, cmd.track_id)

        return state

    def _broadcast_to_map(self, state: DJState, live_emb: Optional[np.ndarray]) -> None:
        """Send the current track (``history[-1]``) to the map display."""
        last_tid = state.history[-1] if state.history else None
        if not last_tid:
            return
        if state.mode == "roomear" and live_emb is not None:
            # In roomear mode, always send live audio embedding
            self._broadcast.broadcast_raw(live_emb, last_tid)
            return
        if self._db.get_embedding_25d(last_tid) is not None:
            self._broadcast.broadcast_track(last_tid, self._db)
            return
        # Unknown track: broadcast metadata immediately.  Use live audio
        # embedding if available, otherwise the previous track's stored
        # embedding so MapView holds position while showing the new label.
        title, artist = self._get_track_display(last_tid)
        if live_emb is not None:
            self._broadcast.broadcast_raw(live_emb, last_tid, title=title, artist=artist)
            return
        prev_tid = self._last_known_broadcast_tid(state)
        if prev_tid:
            emb = self._db.get_embedding_512(prev_tid)
            if emb is not None:
                self._broadcast.broadcast_raw(emb, last_tid, title=title, artist=artist)

    def _fallback_target(self, state: DJState) -> Optional[np.ndarray]:
        """A place to navigate from when the current track has no embedding
        (a track the user played that is not in the library and could not
        be ingested).  Without one, no next track could ever be picked."""
        for tid in reversed(state.history[-50:]):
            emb = self._db.get_embedding_25d(tid)
            if emb is not None:
                logger.warning(
                    "Current track has no embedding — navigating from %s instead", tid)
                return emb
        tid = self._db.random_track_id()
        if tid is not None:
            logger.warning(
                "No recent track has an embedding — navigating from a random track")
            return self._db.get_embedding_25d(tid)
        return None

    def _execute_find_neighbors(
        self,
        state: DJState,
        cmd: FindNeighborsCommand,
        live_emb: Optional[np.ndarray],
        now: float,
    ) -> DJState:
        """Execute a neighbor search and feed results to logic."""
        # Resolve the query embedding
        if cmd.use_target_embedding and cmd.use_target_embedding in self._target_embeddings:
            target = self._target_embeddings[cmd.use_target_embedding]
        elif cmd.target_track_id:
            target = self._db.get_embedding_25d(cmd.target_track_id)
            if target is None:
                logger.debug("No 25D embedding for %s", cmd.target_track_id)
                # Roomear fallback: project live embedding to 25D
                if state.mode == "roomear" and live_emb is not None and self._projector is not None:
                    target = self._projector.project(live_emb)
                    logger.info("Using roomear live embedding (projected to 25D)")
        else:
            target = None

        # Roomear mode: if no stored embedding, use live audio
        if target is None and state.mode == "roomear" and live_emb is not None and self._projector is not None:
            target = self._projector.project(live_emb)
            logger.info("Using roomear live embedding for neighbor search")

        if target is None and cmd.hop_type == "normal":
            target = self._fallback_target(state)

        if target is None:
            logger.warning("No embedding available for neighbor search (%s)", cmd.hop_type)
            return state

        # All navigation uses 25D
        mood_ids = self._mood_mask if cmd.mood_mask_active else None
        candidates = self._db.find_neighbors_25d(
            target, cmd.k, cmd.exclude_played, mood_ids,
        )

        # Get artist info for penalty — include recent history tracks
        # so the penalty can look back further than just the candidates
        cand_ids = [c[0] for c in candidates]
        recent_ids = list(state.history[-8:])
        track_artists = self._db.get_artists_for_tracks(cand_ids + recent_ids)

        # Feed back to logic
        result = on_neighbors_found(
            state, candidates, track_artists, cmd.hop_type, now, self._rng,
            query=cmd,
        )
        state = result.state
        if result.log_message:
            logger.info(result.log_message)
        return self._execute_commands(state, result.commands, live_emb, now)

    def _execute_transit_target(
        self,
        state: DJState,
        cmd: ComputeTransitTargetCommand,
        live_emb: Optional[np.ndarray],
        now: float,
    ) -> DJState:
        """Compute transit interpolation point and issue neighbor search.

        Interpolates from the CURRENT track (wherever we actually are)
        toward the target anchor.  The fraction is step/total of the
        distance from the current track to the anchor — step 10/10
        targets the anchor exactly.  Because we interpolate from the
        current track (not a fixed origin), different tracks get
        picked each transit, creating varied paths.
        """
        origin_tid = cmd.current_track_id
        if state.orbit is not None:
            # Size the transit from the real distance (the pick logic had
            # only a placeholder), so far anchors get more steps than near ones.
            from albart.core.orbit_logic import plan_transit
            dist = self._db.compute_initial_transit_distance(
                origin_tid, cmd.target_anchor_track_id)
            if state.orbit.transit_initial_dist == 1.0 and dist != 1.0:
                planned = plan_transit(state.orbit, dist)
                if planned is not state.orbit:
                    logger.info("Transit planned: distance %.3f → %d steps", dist, planned.transit_total)
                    cmd = cmd.model_copy(update={"transit_remaining": planned.transit_remaining + 1})
                    state = state.model_copy(update={"orbit": planned})
        total = state.orbit.transit_total if state.orbit else 10
        steps_used = total - cmd.transit_remaining + 1
        fraction = steps_used / total
        target = self._db.compute_transit_target(
            origin_tid, cmd.target_anchor_track_id, fraction,
        )
        if target is None:
            logger.warning("Transit target could not be computed — step not taken")
            return on_pick_failed(state)

        # Log transit step details (in 25D)
        anchor_emb = self._db.get_embedding_25d(cmd.target_anchor_track_id)
        origin_emb = self._db.get_embedding_25d(origin_tid)
        if anchor_emb is not None and origin_emb is not None:
            dist_origin_to_anchor = float(np.linalg.norm(
                anchor_emb.astype(np.float64) - origin_emb.astype(np.float64)
            ))
            dist_target_to_anchor = float(np.linalg.norm(
                anchor_emb.astype(np.float64) - target.astype(np.float64)
            ))
            logger.info(
                "Transit step: remaining=%d frac=%.3f  "
                "origin→anchor=%.4f  target_point→anchor=%.4f",
                cmd.transit_remaining, fraction,
                dist_origin_to_anchor, dist_target_to_anchor,
            )

        # Search around the interpolated point, excluding all anchor tracks.
        # Goes through the normal neighbour path so an empty result is
        # widened (play history, then mood) instead of silently dropped.
        anchor_ids = frozenset(
            a.track_id for a in state.orbit.anchors
        ) if state.orbit else frozenset()
        self._target_embeddings[cmd.result_key] = target
        query = FindNeighborsCommand(
            use_target_embedding=cmd.result_key,
            space="25d",
            k=100,
            exclude_played=state.played | anchor_ids,
            mood_mask_active=bool(state.mood.descriptors),
            hop_type="orbit_transit",
        )
        return self._execute_find_neighbors(state, query, live_emb, now)

    def _execute_long_hop(
        self,
        state: DJState,
        cmd: ComputeLongHopTargetCommand,
        live_emb: Optional[np.ndarray],
        now: float,
    ) -> DJState:
        """Compute long-hop target and issue neighbor search."""
        target = self._db.compute_long_hop_target(
            cmd.prev_track_id, cmd.current_track_id,
            cmd.hop_multiplier, self._rng,
        )
        if target is None:
            return state

        self._target_embeddings[cmd.result_key] = target

        from albart.core.neighbor import build_neighbor_query
        query = build_neighbor_query(
            state,
            use_target_embedding=cmd.result_key,
            space="25d",
            k=20,  # wider search for long hops
            hop_type="NEW SET",
        )
        return self._execute_commands(state, [query], live_emb, now)

    def _execute_mood_mask(self, cmd: ComputeMoodMaskCommand) -> None:
        """Compute and cache the mood mask.

        Descriptors are cluster labels (from the interpret step).
        Positive labels are included, NOT:-prefixed labels are excluded.
        Matches labels to cluster IDs and computes the distance-based mask.
        Falls back to CLAP text embeddings if clusters.json is missing.
        """
        if not cmd.descriptors:
            self._mood_mask = None
            logger.info("Mood mask cleared")
            return

        from albart.core.mood import parse_mood_descriptors
        positive, negative = parse_mood_descriptors(list(cmd.descriptors))

        # Try cluster-based filtering
        clusters_path = DATA_DIR / "clusters.json"
        if clusters_path.exists():
            import json
            data = json.loads(clusters_path.read_text())
            labels = data["labels"]
            centroids = np.array(data["centroids"], dtype=np.float32)
            mean_radii = np.array(data["mean_radii"], dtype=np.float32)

            # Match descriptor strings to cluster IDs
            label_to_id = {label.lower(): i for i, label in enumerate(labels)}
            pos_ids = [label_to_id[d.lower()] for d in positive if d.lower() in label_to_id]
            neg_ids = [label_to_id[d.lower()] for d in negative if d.lower() in label_to_id]

            if pos_ids or neg_ids:
                pos_labels = [labels[i] for i in pos_ids]
                neg_labels = [labels[i] for i in neg_ids]
                logger.info(
                    "Cluster mood: +[%s] -[%s]",
                    ", ".join(pos_labels), ", ".join(neg_labels),
                )
                self._mood_mask = self._db.compute_cluster_mood_mask(
                    pos_ids, neg_ids, centroids, mean_radii,
                )
                return
            else:
                logger.warning("No descriptors matched cluster labels")

        # Fallback: legacy CLAP text embedding approach
        logger.info("Falling back to CLAP text mood filter")
        pos_embs = None
        neg_embs = None
        if positive or negative:
            from albart.text_embedder import embed_texts
            if positive:
                pos_embs = embed_texts(positive)
            if negative:
                neg_embs = embed_texts(negative)

        self._mood_mask = self._db.compute_mood_mask(pos_embs, neg_embs, cmd.threshold)

    def _patch_transit_distance(self, state: DJState) -> DJState:
        """If orbit just entered transit with placeholder distance, compute the real one."""
        orbit = state.orbit
        if orbit is None or orbit.phase.value != "transit":
            return state
        if orbit.transit_initial_dist != 1.0:
            return state  # already computed
        if not state.history:
            return state
        last_tid = state.history[-1]
        target_tid = orbit.anchors[orbit.current_index].track_id
        real_dist = self._db.compute_initial_transit_distance(last_tid, target_tid)
        if real_dist == 1.0:
            return state  # couldn't compute
        updates = {"transit_initial_dist": real_dist}
        if not orbit.transit_start_tid:
            updates["transit_start_tid"] = last_tid
        new_orbit = orbit.model_copy(update=updates)
        return state.model_copy(update={"orbit": new_orbit})

    def _check_orbit_arrival(
        self, state: DJState, track_id: str, now: float,
    ) -> DJState:
        """Check if a transit track has arrived at the target anchor."""
        orbit = state.orbit
        if orbit is None or orbit.phase.value != "transit":
            return state

        track_emb = self._db.get_embedding_25d(track_id)
        if track_emb is None:
            return state

        target_tid = orbit.anchors[orbit.current_index].track_id
        target_emb = self._db.get_embedding_25d(target_tid)
        if target_emb is None:
            return state

        dist = float(np.linalg.norm(
            target_emb.astype(np.float64) - track_emb.astype(np.float64)
        ))

        # Arrival is determined by the step counter only — step 10/10
        # targets the anchor exactly, so we always arrive in N steps.
        # No distance-based early arrival (which caused premature 6/10 arrivals
        # when a transit track happened to land near the anchor by chance).
        arrived = transit_done(orbit)
        if arrived and not orbit.arrived:
            # Mark as arrived but stay in transit phase — the actual
            # transition to dwell happens when the next pick cycle runs
            # (i.e., when this arriving track is about to end).
            # This prevents the UI from showing "Dwelling" while the
            # last transit track is still playing.
            new_orbit = orbit.model_copy(update={"arrived": True})
            state = state.model_copy(update={"orbit": new_orbit})
            logger.info(
                "Orbit transit arrived at [%d] (dist=%.4f, steps used=%d/%d) — "
                "will transition to dwell when track ends",
                orbit.current_index,
                dist,
                orbit.transit_total - orbit.transit_remaining,
                orbit.transit_total,
            )
        return state

    # ── Track ingestion ────────────────────────────────────────────

    def _get_clap_model(self) -> tuple:
        """Lazy-load CLAP model for ingestion (heavy, ~300MB).

        Called on the ingestion worker thread, never on the poll loop.
        """
        with self._clap_lock:
            if self._clap_model is None:
                from albart.pipeline.embedder import load_model
                model, processor, device = load_model(allow_mps=True)
                self._clap_model = (model, processor, device)
                logger.info("CLAP model loaded for ingestion (device=%s)", device)
            return self._clap_model

    def _ingest_worker(self, track_id: str, sp):
        """Runs on the ingestion thread: load the model if needed, ingest."""
        from albart.effects.ingest import ingest_track
        clap_model, clap_processor, clap_device = self._get_clap_model()
        return ingest_track(
            track_id, sp, self._db, self._projector,
            clap_model, clap_processor, clap_device, self._norm_target,
        )

    def _start_ingestion(self, state: DJState, track_id: str) -> DJState:
        """Launch background ingestion if not already running for this track."""
        if track_id in self._ingestion_futures:
            return state
        if track_id in state.ingesting_tracks:
            return state
        if track_id in self._ingest_failed:
            return state
        # Skip if already in database with embedding
        if self._db.get_embedding_25d(track_id) is not None:
            return state

        # Pass the raw Spotify client for ingestion (needs sp.track() for
        # metadata + preview URL).  Non-Spotify backends would implement
        # their own ingestion pipeline.
        sp = getattr(self._playback, "sp", None)
        if sp is None:
            logger.warning("Ingestion not supported for this playback backend")
            self._ingest_failed.add(track_id)
            return state
        future = self._ingestion_executor.submit(self._ingest_worker, track_id, sp)
        self._ingestion_futures[track_id] = future
        state = state.model_copy(update={
            "ingesting_tracks": state.ingesting_tracks | {track_id},
        })
        logger.info("Started background ingestion for %s", track_id)
        return state

    def _check_ingestion_completions(self, state: DJState) -> DJState:
        """Check for completed ingestion futures and update state."""
        completed = []
        for tid, future in self._ingestion_futures.items():
            if future.done():
                try:
                    success = future.result()
                except Exception as e:
                    logger.error("Ingestion failed for %s: %s", tid, e)
                    success = False
                alias_of = getattr(success, "alias_of", None)
                if alias_of:
                    # Another release of a library track: from the next
                    # poll on it is reported under the library's ID.
                    if hasattr(self._playback, "add_alias"):
                        self._playback.add_alias(tid, alias_of)
                    self._ingest_failed.add(tid)     # nothing to ingest, ever
                    logger.info("%s is the library's %s — using that", tid, alias_of)
                elif success and self._db.get_embedding_25d(tid) is not None:
                    logger.info("Ingestion complete: %s", tid)
                    state = state.model_copy(update={
                        "total_tracks": self._db.get_total_tracks(),
                    })
                else:
                    # Not retried this session (see _ingest_failed).
                    logger.warning(
                        "Could not ingest %s — it will play, but the DJ "
                        "navigates from the previous track", tid)
                    self._ingest_failed.add(tid)
                completed.append(tid)
        for tid in completed:
            del self._ingestion_futures[tid]
        if completed:
            remaining = state.ingesting_tracks - set(completed)
            state = state.model_copy(update={"ingesting_tracks": remaining})
        return state

    def _maybe_ingest_unknown(self, state: DJState) -> DJState:
        """If the current Spotify track is unknown, trigger ingestion."""
        pb = state.playback
        if not pb.current_track_id or not pb.is_playing:
            return state
        tid = pb.current_track_id
        if tid in state.ingesting_tracks:
            return state
        if tid in self._ingestion_futures or tid in self._ingest_failed:
            return state
        return self._start_ingestion(state, tid)

    # ── Helpers ──────────────────────────────────────────────────────

    def _last_known_broadcast_tid(self, state: DJState) -> Optional[str]:
        """Find the most recent track in history that has a stored embedding."""
        for tid in reversed(state.history):
            if self._db.get_embedding_512(tid) is not None:
                return tid
        return None

    def _get_track_display(self, track_id: str) -> tuple[str | None, str | None]:
        """Get display title/artist for a track, from cache/DB/Spotify API."""
        if track_id in self._display_cache:
            return self._display_cache[track_id]
        # Try database first (fast, works for known tracks)
        track = self._db.get_track(track_id)
        if track:
            result = (track.title, track.artist)
            self._display_cache[track_id] = result
            return result
        # Try playback client's metadata lookup (if supported)
        if hasattr(self._playback, "get_track_metadata"):
            meta = self._playback.get_track_metadata(track_id)
            if meta is not None:
                self._display_cache[track_id] = meta
                return meta
        return None, None

    def _check_override(self, state: DJState) -> Optional[str]:
        """Check for map click override file."""
        if OVERRIDE_PATH.exists():
            try:
                tid = OVERRIDE_PATH.read_text().strip()
                OVERRIDE_PATH.unlink()
                if tid:
                    # Navigation happens in 25D: a track without that
                    # embedding could be played but not navigated from.
                    if self._db.get_embedding_25d(tid) is not None:
                        return tid
                    logger.warning("Map click ignored — %s is not navigable", tid)
            except Exception as e:
                logger.warning("Could not read map-click override: %s", e)
        return None

    def _apply_queued(self, state: DJState) -> DJState:
        """Apply and clear the actions queued by server threads."""
        with self._action_lock:
            actions = list(self._action_queue)
            self._action_queue.clear()
        for action in actions:
            try:
                state = action(state)
            except Exception:
                logger.exception("Queued action failed — skipped")
        return state
