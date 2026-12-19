"""Immutable state models for the DJ engine.

All models are frozen Pydantic types.  Logic functions receive state and
return new copies via ``model_copy(update={...})``.  No mutation, no I/O.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Track reference (lightweight — no embedding data)
# ---------------------------------------------------------------------------

class TrackRef(BaseModel, frozen=True):
    """Minimal track metadata returned by database queries."""
    track_id: str
    title: str
    artist: str
    album: str


# ---------------------------------------------------------------------------
# Playback snapshot (from Spotify polling)
# ---------------------------------------------------------------------------

class PlaybackSnapshot(BaseModel, frozen=True):
    """Cached Spotify playback state.

    Written by the effects layer after each poll; read by pure logic to
    decide when to pick the next track.
    """
    progress_ms: int = 0
    duration_ms: int = 0
    snapshot_time: float = 0.0   # monotonic seconds when last polled
    is_playing: bool = False
    volume: int = -1             # -1 = unknown
    current_track_id: str | None = None
    # False when the poll itself failed (network error, timeout).  Such a
    # snapshot carries no information: it does NOT mean playback stopped.
    ok: bool = True


# ---------------------------------------------------------------------------
# Orbit state
# ---------------------------------------------------------------------------

class OrbitPhase(str, Enum):
    DWELL = "dwell"
    TRANSIT = "transit"


class OrbitAnchorState(BaseModel, frozen=True):
    """One waypoint in the orbit.  Embedding data lives in the database —
    only IDs and descriptions travel in state."""
    description: str
    track_id: str


class OrbitState(BaseModel, frozen=True):
    """Complete orbit navigation state.  Pure logic updates this via
    ``model_copy``; the engine dispatches resulting commands."""
    anchors: tuple[OrbitAnchorState, ...] = ()
    current_index: int = 0
    allow_same_artist: bool = False

    phase: OrbitPhase = OrbitPhase.DWELL
    dwell_start_mono: float = 0.0
    transit_remaining: int = 0
    transit_total: int = 10            # total steps for this transit (dynamic)
    transit_initial_dist: float = 1.0
    transit_start_tid: str | None = None   # track playing when transit began
    arrived: bool = False
    completed_segments: frozenset[int] = frozenset()

    # Track ID of the last track played during this orbit (for transit
    # progress computation — the actual embedding is fetched by the engine).
    last_played_tid: str | None = None


# ---------------------------------------------------------------------------
# Mood state
# ---------------------------------------------------------------------------

class MoodState(BaseModel, frozen=True):
    """Mood descriptor state.

    The mood *mask* (a numpy bool array over all tracks) is derived data
    computed by the effects layer and cached in the engine — it is NOT
    stored here, keeping state serialisable and small.
    """
    mood_text: str | None = None
    descriptors: tuple[str, ...] = ()
    threshold: float = 0.35


# ---------------------------------------------------------------------------
# DJ state — the single source of truth
# ---------------------------------------------------------------------------

class DJState(BaseModel, frozen=True):
    """Complete DJ state.  Immutable — logic returns new copies.

    Contains everything the pure navigation logic needs to decide what
    happens next.  Does NOT contain numpy arrays (embeddings are
    reference data held by the database / engine cache).
    """

    # ── Navigation parameters ────────────────────────────────────────
    temperature: float = 0.5
    hop_multiplier: float = 5.0
    # Set length: how long the DJ stays in one neighbourhood — the orbit's
    # dwell at an anchor, and without an orbit the time between long hops.
    hop_interval_seconds: float = 1200.0   # 20 min default
    # How gradual an orbit transit is: tracks per unit of 25D distance
    # (0 = abrupt, one track; see core/orbit_logic.py).
    transit_steps_per_unit: float = 1.0
    mode: str = "exact"                    # "exact" or "roomear"
    dj_active: bool = True                 # False = Spotify Control (passive monitor)

    # ── Track history ────────────────────────────────────────────────
    history: tuple[str, ...] = ()          # ordered track IDs
    played: frozenset[str] = frozenset()
    # Maps track_id → set label for tracks that start a new set.
    # Labels: "NEW SET", "ORBIT DWELL", "ORBIT TRANSIT"
    set_starts: tuple[tuple[str, str], ...] = ()  # ((track_id, label), ...)

    # ── Timing ───────────────────────────────────────────────────────
    last_hop_time: float = 0.0             # monotonic seconds
    last_play_time: float = 0.0            # when the DJ last started a track
    # Set while playback is stalled: Spotify reports no session at all, or
    # sits stopped at the start of a finished track.  (A user pause
    # mid-track is not a stall.)
    idle_since: float | None = None        # when the stall was seen / last retry
    # The track the DJ started that has not yet been seen to keep playing,
    # and how many times it has been sent (see navigation.CONFIRM_SECONDS).
    unconfirmed_play: str | None = None
    start_attempts: int = 0
    idle_was_playing: bool = False         # it stopped on its own → recover

    # ── Pending-pick state machine ───────────────────────────────────
    next_pick: str | None = None           # picked but not yet played
    monitored_track: str | None = None     # Spotify ID we're watching
    monitor_start: float = 0.0             # when monitoring began
    pending_hop_type: str | None = None    # "NEW SET", "ORBIT DWELL", "ORBIT TRANSIT", or None
    orbit_picked: bool = False
    # The pick that has been handed to Spotify's queue.  Spotify will play
    # it after the current track whatever we do next, so it stays set until
    # it starts or is taken out of the queue again.
    queued_pick: str | None = None
    # Hand picks to Spotify's queue (it changes track by itself) rather than
    # starting them directly at the end.  Turned off for the session if
    # Spotify fails to advance to a queued track.
    queue_ahead: bool = True
    # The user asked for the next track now (skip / new set): the pick being
    # made is started as soon as it is found instead of at the track's end.
    play_now: bool = False
    # Orbit and hop timer as they were before the pending pick advanced them.
    # A pick that never plays (no candidates, replaced by the user) gives its
    # progress back, so a failed search cannot burn transit steps.
    orbit_before_pick: OrbitState | None = None
    hop_time_before_pick: float | None = None

    # ── Sub-states ───────────────────────────────────────────────────
    orbit: OrbitState | None = None
    mood: MoodState = Field(default_factory=MoodState)
    playback: PlaybackSnapshot = Field(default_factory=PlaybackSnapshot)

    # ── Flags ────────────────────────────────────────────────────────
    live_emb_available: bool = False
    stop_requested: bool = False

    # ── Ingestion ────────────────────────────────────────────────────
    ingesting_tracks: frozenset[str] = frozenset()

    # ── Library size (for display / exhaustion check) ────────────────
    total_tracks: int = 0
