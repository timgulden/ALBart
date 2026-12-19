"""Pure navigation logic — the heart of the DJ.

Every function takes immutable state and returns ``LogicResult(state, commands)``.
No I/O, no side effects, no ``time.monotonic()`` calls — current time is a
parameter.

This module replaces the body of ``DJ.run()`` and the four picking methods.
"""

from __future__ import annotations

import numpy as np

from albart.core.commands import (
    BroadcastToMapCommand,
    Command,
    ComputeLongHopTargetCommand,
    ComputeTransitTargetCommand,
    FindNeighborsCommand,
    LogicResult,
    PlayTrackCommand,
    QueueTrackCommand,
    TrackStartedCommand,
    UpdateOrbitPositionCommand,
)
from albart.core.neighbor import build_neighbor_query
from albart.core.orbit_logic import (
    advance_transit_step,
    record_played,
    should_leave_dwell,
    start_dwell,
    start_transit,
    transit_done,
)
from albart.core.sampling import get_recent_artists, select_from_candidates
from albart.core.state import DJState, OrbitPhase, PlaybackSnapshot

# How long Spotify may report no playback session before we restart it.
IDLE_RECOVERY_SECONDS = 15.0
# A track sitting stopped at 0:00 has ended.  Right after the DJ starts a
# track Spotify can briefly look the same, so within START_SETTLE_SECONDS of
# a play the shape must persist this long before it counts.
ENDED_RECOVERY_SECONDS = 10.0
START_SETTLE_SECONDS = 20.0
# Spotify accepting a play does not mean the player is playing it: on a
# slow network its servers report the track playing for some seconds and
# then report no session at all, the player never having loaded it.  A
# start counts once the track is seen playing this long after it was sent
# (or this far in); if playback stops before that, the same track is sent
# again, up to MAX_START_ATTEMPTS times, instead of moving on.
CONFIRM_SECONDS = 20.0
MAX_START_ATTEMPTS = 4
# Start the pending pick when this little of the current track remains.
PLAY_LEAD_MS = 2000
# Normal mode picks the next track once this little remains.  Several poll
# intervals, so a pick exists — and is in Spotify's queue — well before the
# track ends.
PICK_WINDOW_MS = 20000
# A pending pick is handed to Spotify's queue once this little remains, so
# Spotify changes track by itself.  Late on purpose: until then a skip, a new
# set or a change of mood needs no queued track taken back.  Too close to the
# end it is not attempted any more; the pick is started directly instead.
QUEUE_LEAD_MS = PICK_WINDOW_MS
QUEUE_MIN_MS = 5000
# When candidates run out, forget the play history except the most recent.
RECENT_KEEP = 20
# Last resort before ignoring the mood: only the last few tracks stay excluded,
# so a mood with a handful of tracks cycles through them instead of being dropped.
MIN_KEEP = 2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _remaining_ms(playback: PlaybackSnapshot, now: float) -> int:
    """Estimate remaining playback time from cached snapshot."""
    if playback.duration_ms <= 0:
        return 0
    # A paused track does not advance.
    elapsed = now - playback.snapshot_time if playback.is_playing else 0.0
    estimated_progress = playback.progress_ms + int(elapsed * 1000)
    return max(0, playback.duration_ms - estimated_progress)


def _play(state: DJState, track_id: str) -> PlayTrackCommand:
    """Start a track directly — taking our queued pick out of Spotify's
    queue first if there is one, or it would play after this track."""
    return PlayTrackCommand(track_id=track_id, flush_queue=state.queued_pick is not None)


def _should_queue(state: DJState, playback: PlaybackSnapshot, now: float) -> bool:
    """Is it time to hand the pending pick to Spotify's queue?"""
    return (
        state.queue_ahead
        and state.dj_active
        and state.next_pick is not None
        and state.queued_pick is None
        and playback.is_playing
        and QUEUE_MIN_MS <= _remaining_ms(playback, now) <= QUEUE_LEAD_MS
    )


def _noop(state: DJState) -> LogicResult:
    """No action this tick."""
    return LogicResult(state=state)


# ---------------------------------------------------------------------------
# on_poll_tick — called every ~5 seconds by the engine
# ---------------------------------------------------------------------------

def on_poll_tick(
    state: DJState,
    playback: PlaybackSnapshot,
    now: float,
    *,
    override_tid: str | None = None,
    has_live_emb: bool = False,
) -> LogicResult:
    """Main decision function.  Replaces the body of ``DJ.run()``'s while loop.

    Args:
        state: current immutable DJ state.
        playback: latest Spotify playback snapshot (from effects poll).
        now: current monotonic time.
        override_tid: track ID from map click override (if any).
        has_live_emb: whether a live audio embedding is available.

    Returns:
        LogicResult with updated state and commands to execute.
    """
    prev_playback = state.playback
    if playback.ok:
        state = state.model_copy(update={"playback": playback})
        if (
            state.unconfirmed_play is not None
            and playback.is_playing
            and playback.current_track_id == state.unconfirmed_play
            and (now - state.last_play_time >= CONFIRM_SECONDS
                 or playback.progress_ms >= CONFIRM_SECONDS * 1000)
        ):
            state = state.model_copy(update={"unconfirmed_play": None, "start_attempts": 0})
    else:
        # The poll failed: no information.  Keep the last real snapshot —
        # its progress is extrapolated from its timestamp, so a pending
        # pick still starts on time — and never read it as "stopped".
        playback = prev_playback
    state = state.model_copy(update={"live_emb_available": has_live_emb})

    if state.stop_requested:
        return _noop(state)

    if not state.history:
        # Session started with nothing playing (e.g. no active Spotify
        # device).  Once the user starts playback, adopt that track as the
        # first entry so navigation, skip, and status all have a position.
        current = playback.current_track_id
        if current is not None and playback.is_playing:
            state = state.model_copy(update={
                "played": state.played | {current},
                "history": (current,),
                "last_hop_time": now,
            })
            return LogicResult(
                state=state,
                commands=[BroadcastToMapCommand(track_id=current)],
                log_message=f"Adopted playing track: {current}",
            )
        return _noop(state)

    # ── Handle override ──────────────────────────────────────────────
    if override_tid is not None:
        return on_override(state, override_tid, now)

    # ── Broadcast current track to map ───────────────────────────────
    commands: list[Command] = []
    last_tid = state.history[-1]
    commands.append(BroadcastToMapCommand(track_id=last_tid))

    # ── Spotify moved on to the pick we queued ───────────────────────
    if (
        playback.ok
        and state.queued_pick is not None
        and playback.current_track_id == state.queued_pick
    ):
        return _on_queued_track_started(state, playback, now)

    # ── Paused / Spotify Control mode: don't pick or auto-resume ───
    if not state.dj_active:
        if state.idle_since is not None:
            state = state.model_copy(update={"idle_since": None, "idle_was_playing": False})
        # Still follow what the user plays, so the map, the history and
        # the next skip start from the real position.
        followed = _follow_manual_change(state, playback, now)
        if followed is not None:
            return followed
        return LogicResult(state=state, commands=commands)

    # ── Something we cannot identify is playing (podcast, ad, local file)
    # Leave it alone; when it ends, the session stops and recovery below
    # carries on with music.
    if playback.current_track_id is None and playback.is_playing:
        if state.idle_since is not None:
            state = state.model_copy(update={"idle_since": None, "idle_was_playing": False})
        return LogicResult(state=state, commands=commands)

    # ── Check: playback has stalled → restart it ─────────────────────
    # Two shapes mean nothing is playing and nothing will start by itself:
    #   vanished — Spotify has no playback session at all (the device
    #              dropped, or a track ended and the session expired);
    #   ended    — Spotify sits stopped at 0:00 on a finished track.
    # A user pause looks different: the track is reported, part-way
    # through.  That is never a stall, and if the session vanishes from
    # such a pause the user stopped on purpose, so we stay quiet.
    current = playback.current_track_id
    vanished = current is None
    ended = (
        current is not None
        and not playback.is_playing
        and playback.progress_ms == 0
    )
    if vanished or ended:
        if state.idle_since is None:
            state = state.model_copy(update={
                "idle_since": now,
                "idle_was_playing": ended or prev_playback.is_playing,
            })
        if not state.idle_was_playing:
            return LogicResult(state=state, commands=commands)
        saw_it_playing = (
            prev_playback.is_playing
            and prev_playback.current_track_id == current
        )
        if vanished:
            wait = IDLE_RECOVERY_SECONDS
        elif state.queued_pick is not None:
            # Spotify should be moving on to the queued track: give it time
            # before concluding that it will not.
            wait = ENDED_RECOVERY_SECONDS
        elif now - state.last_play_time < START_SETTLE_SECONDS or not saw_it_playing:
            # Either we just started it, or we never saw it playing (the
            # user started or restarted something and it is still loading,
            # or this is a retry): the shape must persist before it counts.
            wait = ENDED_RECOVERY_SECONDS
        else:
            wait = 0.0
        if now - state.idle_since < wait:
            return LogicResult(state=state, commands=commands)
        # Reset the timer so a failed attempt is retried at this pace.
        state = state.model_copy(update={"idle_since": now})
        message = "Playback stopped — starting next track"
        if ended and state.queued_pick is not None and state.queue_ahead:
            state = state.model_copy(update={"queue_ahead": False})
            message = ("Spotify did not move on to the queued track — starting it "
                       "directly; tracks are started directly from now on")
        if (
            state.unconfirmed_play == last_tid
            and state.start_attempts < MAX_START_ATTEMPTS
        ):
            # Spotify took the track but the player never got going with
            # it: nobody has heard it, so it is still the track to play.
            return LogicResult(
                state=state,
                commands=[_play(state, last_tid)],
                log_message=(f"{last_tid} did not keep playing after it was started — "
                             f"sending it again (attempt {state.start_attempts + 1})"),
            )
        if state.next_pick is not None:
            # The pick stays pending until the play succeeds
            # (on_track_played clears it), so a failed play is retried.
            return LogicResult(
                state=state,
                commands=[_play(state, state.next_pick)],
                log_message=message,
            )
        result = _initiate_pick(state, now, commands)
        return result.model_copy(update={
            "log_message": "Playback stopped with nothing queued — picking next track",
        })
    if state.idle_since is not None:
        state = state.model_copy(update={"idle_since": None, "idle_was_playing": False})

    # ── Manual track change detection ────────────────────────────────
    followed = _follow_manual_change(state, playback, now)
    if followed is not None:
        return followed
    if current != last_tid:
        # A poll from just before our own play: wait for Spotify to catch up
        # (picking now would monitor the wrong track and cut the new one).
        return LogicResult(state=state, commands=commands)

    # ── Pending pick: play when song ends ────────────────────────────
    remaining = _remaining_ms(playback, now)

    if state.next_pick is not None:
        if state.queued_pick is not None:
            # In Spotify's queue: Spotify starts it when this track ends.
            return LogicResult(state=state, commands=commands)
        track_changed = (
            state.monitored_track is not None
            and current != state.monitored_track
        )
        elapsed_monitoring = now - state.monitor_start
        track_restarted = (
            current == state.monitored_track
            and playback.is_playing
            and elapsed_monitoring > 10
            and playback.progress_ms < 3000
        )
        if track_changed or track_restarted or remaining <= PLAY_LEAD_MS:
            # The pick stays pending until the play succeeds
            # (on_track_played clears it), so a failed play is retried on
            # the next tick instead of being forgotten.
            return LogicResult(
                state=state,
                commands=[_play(state, state.next_pick)],
            )
        if _should_queue(state, playback, now):
            commands.append(QueueTrackCommand(track_id=state.next_pick))
        return LogicResult(state=state, commands=commands)

    # ── Decide whether it's time to pick ─────────────────────────────
    if state.orbit is not None:
        # Orbit mode: pick eagerly once track starts playing
        if remaining == 0:
            return LogicResult(state=state, commands=commands)  # wait for track to start
        # Fall through to pick
    else:
        # Normal mode: only pick near end of song
        if remaining == 0 or remaining > PICK_WINDOW_MS:
            return LogicResult(state=state, commands=commands)

    # ── Pick next track ──────────────────────────────────────────────
    return _initiate_pick(state, now, commands)


def _follow_manual_change(
    state: DJState,
    playback: PlaybackSnapshot,
    now: float,
) -> LogicResult | None:
    """The user put on a different track in Spotify: follow it.

    The user's choice wins over a pending pick, which is dropped (giving
    back any orbit step it claimed); the DJ carries on from the new track.
    Returns None when there is no manual change to follow.
    """
    current = playback.current_track_id
    if current is None or not state.history or current == state.history[-1]:
        return None
    just_played = now - state.last_play_time < START_SETTLE_SECONDS
    if just_played and current in state.history[-2:-1]:
        return None     # stale poll: Spotify still reports the track before ours
    had_pick = state.next_pick is not None
    if state.queued_pick is not None:
        # Our pick is in Spotify's queue and plays after the user's track
        # whatever we do, so it stays the pick.
        note = " (the queued pick stays next)"
        state = state.model_copy(update={"monitored_track": current, "monitor_start": now})
    else:
        note = " (pending pick dropped)" if had_pick else ""
        state = on_pick_failed(state) if had_pick else state
        state = state.model_copy(update={"next_pick": None, "monitored_track": None})
    state = state.model_copy(update={
        "played": state.played | {current},
        "history": (*state.history, current),
        "last_hop_time": now,
    })
    return LogicResult(
        state=state,
        commands=[BroadcastToMapCommand(track_id=current)],
        log_message=f"Manual change: {current}{note}",
    )


def _on_queued_track_started(
    state: DJState,
    playback: PlaybackSnapshot,
    now: float,
) -> LogicResult:
    """Spotify moved on to the pick we queued: the same book-keeping as a
    play we started ourselves, with the real playback position kept."""
    track_id = state.queued_pick
    assert track_id is not None
    # A different pick may have been made since (the "Next" button): it is
    # still to come, after this track.
    later_pick = state.next_pick if state.next_pick != track_id else None
    result = on_track_played(state, track_id, now)
    # Spotify changed track by itself: the player is running.
    state = result.state.model_copy(update={
        "playback": playback, "unconfirmed_play": None, "start_attempts": 0})
    if later_pick is not None:
        state = state.model_copy(update={
            "next_pick": later_pick,
            "monitored_track": track_id,
            "monitor_start": now,
        })
    return LogicResult(
        state=state,
        commands=[*result.commands,
                  TrackStartedCommand(track_id=track_id, label=result.log_message)],
    )


def on_track_queued(state: DJState, track_id: str) -> DJState:
    """Spotify accepted a track into its queue: it plays after the current
    one, so from here on the pick is not started directly at the end."""
    return state.model_copy(update={"queued_pick": track_id})


def _initiate_pick(
    state: DJState,
    now: float,
    pending_commands: list[Command],
) -> LogicResult:
    """Decide which pick strategy to use and issue the right command.

    The actual neighbor search happens asynchronously — the engine will
    call ``on_neighbors_found`` with the results.
    """
    last_tid = state.history[-1]
    time_since_hop = now - state.last_hop_time

    commands: list[Command] = list(pending_commands)

    # ── Orbit mode ───────────────────────────────────────────────────
    if state.orbit is not None:
        return _initiate_orbit_pick(state, now, commands)

    # ── Long hop (set change) ────────────────────────────────────────
    if time_since_hop >= state.hop_interval_seconds and len(state.history) >= 2:
        return _initiate_long_hop(state, now, commands)

    # ── Normal hop ───────────────────────────────────────────────────
    query = build_neighbor_query(
        state,
        target_track_id=last_tid,
        space="25d",
        hop_type="normal",
    )
    commands.append(query)
    return LogicResult(state=state, commands=commands)


def _initiate_long_hop(
    state: DJState,
    now: float,
    commands: list[Command],
) -> LogicResult:
    """Start a set change: jump along the recent trajectory."""
    state = state.model_copy(update={
        "hop_time_before_pick": state.last_hop_time,
        "last_hop_time": now,
        "pending_hop_type": "NEW SET",
    })
    commands.append(ComputeLongHopTargetCommand(
        prev_track_id=state.history[-2],
        current_track_id=state.history[-1],
        hop_multiplier=state.hop_multiplier,
    ))
    return LogicResult(state=state, commands=commands)


def _initiate_orbit_pick(
    state: DJState,
    now: float,
    pending_commands: list[Command],
) -> LogicResult:
    """Orbit-mode picking: dwell or transit."""
    orbit = state.orbit
    assert orbit is not None
    last_tid = state.history[-1]
    commands: list[Command] = list(pending_commands)
    # Everything below advances the orbit for a pick that may never play.
    state = state.model_copy(update={"orbit_before_pick": orbit})

    # ── Check transit arrival → transition to dwell ────────────────────
    # arrived=True is set at pick time when the last transit step runs.
    # That track (step N/N, targeting the anchor) is now ending.
    # Transition to dwell and pick from the anchor neighborhood.
    if orbit.phase == OrbitPhase.TRANSIT and orbit.arrived:
        orbit = start_dwell(orbit, now)
        state = state.model_copy(update={
            "orbit": orbit,
            "pending_hop_type": "ORBIT DWELL",
        })
        # Falls through to the DWELL block below

    # ── Check dwell → transit transition ─────────────────────────────
    if orbit.phase == OrbitPhase.DWELL and should_leave_dwell(
            orbit, now, state.hop_interval_seconds):
        # Compute initial distance for the transit (engine handles this
        # via the ComputeTransitTargetCommand).  For now, start transit
        # with a placeholder distance — engine will compute the real one.
        target_anchor_tid = orbit.anchors[
            (orbit.current_index + 1) % len(orbit.anchors)
        ].track_id
        # Issue transit target computation — engine will start_transit
        # on orbit state once it has the initial distance.
        orbit = start_transit(orbit, initial_distance=1.0, start_tid=last_tid,
                              per_unit=state.transit_steps_per_unit)
        state = state.model_copy(update={
            "orbit": orbit,
            "pending_hop_type": "ORBIT TRANSIT",
        })

    # ── DWELL: 25D neighbor search around anchor ─────────────────────
    # Anchor tracks are attractors, not played directly — exclude them
    if orbit.phase == OrbitPhase.DWELL:
        anchor_ids = frozenset(a.track_id for a in orbit.anchors)
        dwell_state = state.model_copy(update={
            "played": state.played | anchor_ids,
        })
        anchor_tid = orbit.anchors[orbit.current_index].track_id
        query = build_neighbor_query(
            dwell_state,
            target_track_id=anchor_tid,
            space="25d",
            hop_type="orbit_dwell",
        )
        commands.append(query)
        return LogicResult(state=state, commands=commands)

    # ── TRANSIT: step through 25D toward next anchor ─────────────────
    orbit, fraction = advance_transit_step(orbit)
    # If this was the last step, mark arrived so the NEXT pick cycle
    # transitions to dwell instead of running another transit step
    if transit_done(orbit):
        orbit = orbit.model_copy(update={"arrived": True})
    state = state.model_copy(update={"orbit": orbit})

    target_anchor_tid = orbit.anchors[orbit.current_index].track_id
    commands.append(ComputeTransitTargetCommand(
        current_track_id=last_tid,
        target_anchor_track_id=target_anchor_tid,
        transit_remaining=orbit.transit_remaining + 1,  # before decrement
    ))
    return LogicResult(state=state, commands=commands)


# ---------------------------------------------------------------------------
# on_neighbors_found — called by the engine after a FindNeighborsCommand
# ---------------------------------------------------------------------------

def on_neighbors_found(
    state: DJState,
    candidates: list[tuple[str, float]],
    track_artists: dict[str, str],
    hop_type: str,
    now: float,
    rng: np.random.Generator,
    *,
    query: FindNeighborsCommand | None = None,
) -> LogicResult:
    """Select from candidates and set up the pending pick.

    Args:
        candidates: ``[(track_id, distance), ...]`` from the database.
        track_artists: ``{track_id: lowercase_artist}`` for the candidates.
        hop_type: ``"normal"``, ``"NEW SET"``, ``"orbit_dwell"``, ``"orbit_transit"``.
        now: current monotonic time.
        rng: numpy random generator.
        query: the command that produced ``candidates``.  When given and
            the search came back empty, a widened retry is returned
            (first forgetting old play history, then ignoring the mood
            filter) so an exhausted neighbourhood cannot silence the DJ.
    """
    in_orbit = state.orbit is not None
    allow_same = in_orbit and state.orbit.allow_same_artist
    penalty = 0.1

    recent = get_recent_artists(state.history, track_artists)

    next_tid = select_from_candidates(
        candidates,
        recent_artists=recent,
        artist_penalty=penalty,
        allow_same_artist=allow_same,
        temperature=state.temperature,
        track_artist_map=track_artists,
        rng=rng,
    )

    if next_tid is None:
        return _on_no_candidates(state, query)

    # Preserve pending_hop_type if already set (e.g. by orbit transition or
    # engine.new_set).  Only set from hop_type if not already labeled.
    pending = state.pending_hop_type
    if pending is None and hop_type == "NEW SET":
        pending = "NEW SET"

    state = state.model_copy(update={
        "next_pick": next_tid,
        "monitored_track": state.playback.current_track_id,
        "monitor_start": now,
        "pending_hop_type": pending,
        "orbit_picked": in_orbit,
    })

    # Nothing is playing (recovering from a stall) or the current track is
    # about to end: start the pick now rather than a poll later.
    if state.play_now:
        return LogicResult(
            state=state,
            commands=[_play(state, next_tid)],
        )
    stalled = state.idle_since is not None and state.idle_was_playing
    playback = state.playback
    ending = (
        playback.is_playing
        and playback.duration_ms > 0
        and _remaining_ms(playback, now) <= PLAY_LEAD_MS
    )
    if stalled or ending:
        return LogicResult(
            state=state,
            commands=[_play(state, next_tid)],
        )
    if _should_queue(state, playback, now):
        return LogicResult(state=state, commands=[QueueTrackCommand(track_id=next_tid)])

    return LogicResult(state=state)


def _on_no_candidates(
    state: DJState,
    query: FindNeighborsCommand | None,
) -> LogicResult:
    """A neighbour search came back empty: widen it rather than go silent."""
    recent = frozenset(state.history[-RECENT_KEEP:])
    anchors = (
        frozenset(a.track_id for a in state.orbit.anchors)
        if state.orbit is not None else frozenset()
    )
    keep_out = recent | anchors

    if query is None or query.relax >= 3:
        return LogicResult(
            state=on_pick_failed(state).model_copy(update={"played": recent}),
            log_message="No candidates found — will retry",
        )

    if query.relax == 0 and query.exclude_played - keep_out:
        # Forget the play history, except the most recent tracks (so the
        # current track cannot be picked straight back).
        return LogicResult(
            state=state.model_copy(update={"played": recent}),
            commands=[query.model_copy(update={
                "exclude_played": keep_out,
                "relax": 1,
            })],
            log_message=(
                f"No unplayed candidates — forgetting play history "
                f"beyond the last {RECENT_KEEP} tracks"
            ),
        )

    if query.relax <= 1 and query.mood_mask_active:
        # A small mood set: allow everything in it except the last couple
        # of tracks before giving up on the mood.
        return LogicResult(
            state=state.model_copy(update={"played": recent}),
            commands=[query.model_copy(update={
                "exclude_played": frozenset(state.history[-MIN_KEEP:]),
                "relax": 2,
            })],
            log_message=(
                f"Few tracks in the mood — allowing repeats beyond the last {MIN_KEEP}"
            ),
        )

    if query.mood_mask_active:
        return LogicResult(
            state=state.model_copy(update={"played": recent}),
            commands=[query.model_copy(update={
                "exclude_played": keep_out,
                "mood_mask_active": False,
                "relax": 3,
            })],
            log_message="No candidates within the mood filter — ignoring mood for this pick",
        )

    return LogicResult(
        state=on_pick_failed(state).model_copy(update={"played": recent}),
        log_message="No candidates found — will retry",
    )


def on_pick_failed(state: DJState) -> DJState:
    """A pick was started but produced no track: give back the progress
    it had claimed (orbit phase and transit step, the set-change timer and
    label), so the next attempt makes the same move again."""
    updates: dict = {
        "play_now": False,
        "pending_hop_type": None,
        "orbit_picked": False,
        "orbit_before_pick": None,
        "hop_time_before_pick": None,
    }
    if state.orbit is not None and state.orbit_before_pick is not None:
        updates["orbit"] = state.orbit_before_pick
    if state.hop_time_before_pick is not None:
        updates["last_hop_time"] = state.hop_time_before_pick
    return state.model_copy(update=updates)


# ---------------------------------------------------------------------------
# on_track_played — called after PlayTrackCommand succeeds
# ---------------------------------------------------------------------------

def _fresh_playback(state: DJState, track_id: str, now: float) -> PlaybackSnapshot:
    """Placeholder snapshot for a track that was just started, so stale
    progress from the previous track cannot trigger the next pick."""
    return state.playback.model_copy(update={
        "progress_ms": 0,
        "duration_ms": 300_000,   # assume ~5 min until the next poll
        "snapshot_time": now,
        "is_playing": True,
        "current_track_id": track_id,
        "ok": True,
    })


def on_track_played(
    state: DJState,
    track_id: str,
    now: float,
) -> LogicResult:
    """Update state after a track starts playing."""
    # Guard: don't double-add if already the last entry (race between
    # server-thread skip/new_set and engine loop)
    if state.history and state.history[-1] == track_id:
        # Still consume the pick, or it would be started again every time
        # this track nears its end.  A pick for the track *after* this one
        # (this track is being sent a second time) stays pending.
        pick_is_this_track = state.next_pick in (None, track_id)
        consumed = {
            "next_pick": None,
            "monitored_track": None,
            "pending_hop_type": None,
            "orbit_picked": False,
        } if pick_is_this_track else {}
        return LogicResult(state=state.model_copy(update={
            **consumed,
            "play_now": False,
            "queued_pick": None,
            "playback": _fresh_playback(state, track_id, now),
            "last_play_time": now,
            "idle_since": None,
            "idle_was_playing": False,
            # The same track sent again: one more attempt at it.
            "unconfirmed_play": track_id,
            "start_attempts": (
                state.start_attempts + 1 if state.unconfirmed_play == track_id else 1),
        }))

    hop_label = state.pending_hop_type  # "NEW SET", "ORBIT DWELL", "ORBIT TRANSIT", or None
    if hop_label:
        new_set_starts = (*state.set_starts, (track_id, hop_label))
    else:
        new_set_starts = state.set_starts

    commands: list[Command] = [
        BroadcastToMapCommand(track_id=track_id),
    ]

    # Update orbit position for progress tracking
    new_orbit = state.orbit
    if new_orbit is not None and state.orbit_picked:
        new_orbit = record_played(new_orbit, track_id)
        commands.append(UpdateOrbitPositionCommand(track_id=track_id))

    state = state.model_copy(update={
        "played": state.played | {track_id},
        "history": (*state.history, track_id),
        "pending_hop_type": None,
        "orbit_picked": False,
        "set_starts": new_set_starts,
        "orbit": new_orbit,
        "playback": _fresh_playback(state, track_id, now),
        "next_pick": None,
        "monitored_track": None,
        # Started directly, the queue was emptied first; started by
        # Spotify, this was the queued track.  Either way nothing is queued.
        "queued_pick": None,
        "last_play_time": now,
        "orbit_before_pick": None,
        "hop_time_before_pick": None,
        "play_now": False,
        # Whatever was known about an earlier stop no longer applies: if
        # this track fails to come up, that is a stall, not a user pause.
        "idle_since": None,
        "idle_was_playing": False,
        "unconfirmed_play": track_id,
        "start_attempts": 1,
    })

    return LogicResult(
        state=state,
        commands=commands,
        log_message=hop_label,
    )


# ---------------------------------------------------------------------------
# on_skip / on_new_set — the user asked for the next track now
# ---------------------------------------------------------------------------

def on_skip(state: DJState, now: float) -> LogicResult:
    """Skip: move on to the next track immediately.

    Uses the same pick path as the end of a track.  If the DJ has already
    chosen what comes next, that track is played (so a skip never spends
    an extra orbit step); otherwise a pick is made and started at once.
    Asking for a track puts a paused DJ back in control.
    """
    if not state.history:
        return LogicResult(state=state, log_message="Skip ignored — nothing has played yet")
    state = state.model_copy(update={"dj_active": True, "play_now": True})
    if state.next_pick is not None:
        return LogicResult(
            state=state,
            commands=[_play(state, state.next_pick)],
            log_message="Skip — starting the pending pick",
        )
    result = _initiate_pick(state, now, [])
    return result.model_copy(update={"log_message": "Skip — picking the next track"})


def on_new_set(state: DJState, now: float) -> LogicResult:
    """New Set: change musical neighbourhood now.

    * Orbit, dwelling: leave for the next anchor (start its transit).
    * Orbit, in transit: arrive — start dwelling at the anchor ahead.
    * Otherwise: a long hop along the recent trajectory (a plain hop
      while there is too little history to extrapolate from).
    A pending pick is dropped first, giving back whatever it had claimed.
    """
    if not state.history:
        return LogicResult(state=state, log_message="New set ignored — nothing has played yet")
    if state.next_pick is not None:
        state = on_pick_failed(state).model_copy(update={
            "next_pick": None, "monitored_track": None,
        })
    state = state.model_copy(update={"dj_active": True, "play_now": True})

    if state.orbit is not None:
        orbit = state.orbit
        if orbit.phase == OrbitPhase.DWELL:
            orbit = orbit.model_copy(update={
                "dwell_start_mono": now - state.hop_interval_seconds})
        else:
            orbit = orbit.model_copy(update={"arrived": True})
        result = _initiate_orbit_pick(state.model_copy(update={"orbit": orbit}), now, [])
        # Giving the step back must not undo the user's request itself.
        result_state = result.state.model_copy(update={"orbit_before_pick": state.orbit})
        return LogicResult(state=result_state, commands=result.commands,
                           log_message="New set — moving the orbit on")

    if len(state.history) >= 2:
        result = _initiate_long_hop(state, now, [])
        return result.model_copy(update={"log_message": "New set — long hop"})

    state = state.model_copy(update={"pending_hop_type": "NEW SET", "last_hop_time": now})
    query = build_neighbor_query(
        state, target_track_id=state.history[-1], space="25d", hop_type="normal")
    return LogicResult(state=state, commands=[query], log_message="New set")


# ---------------------------------------------------------------------------
# on_override — handle map click or manual override
# ---------------------------------------------------------------------------

def on_override(
    state: DJState,
    track_id: str,
    now: float,
) -> LogicResult:
    """Handle an explicit track override (map click or API call).

    Asking for a track puts the DJ back in control: a paused DJ that
    played the one requested track and then nothing would be a silent
    stall.  A request for the track that is already playing is ignored
    rather than restarting it (an impatient second click on the map).
    """
    playback = state.playback
    if (
        state.history
        and state.history[-1] == track_id
        and playback.current_track_id == track_id
        and playback.is_playing
    ):
        return LogicResult(
            state=state.model_copy(update={"dj_active": True}),
            log_message=f"Override ignored — already playing {track_id}",
        )
    # A pending pick is replaced: it gives back the orbit step it claimed.
    state = on_pick_failed(state).model_copy(update={
        "dj_active": True,
        "next_pick": None,
        "monitored_track": None,
        "last_hop_time": now,
    })
    return LogicResult(
        state=state,
        commands=[_play(state, track_id)],
        log_message=f"Override: {track_id}",
    )


# ---------------------------------------------------------------------------
# on_activate — the user handed control (back) to the DJ
# ---------------------------------------------------------------------------

def on_activate(state: DJState, now: float, resumed: bool = False) -> DJState:
    """Put the DJ in control and make sure music follows.

    If nothing is playing at that moment (the device slept during a
    pause, a resume failed), arm stall recovery so the next tick starts
    a track — otherwise the DJ would look active and stay silent.
    """
    state = state.model_copy(update={"dj_active": True})
    if not state.history:
        return state
    playback = state.playback
    if playback.current_track_id is None or not playback.is_playing:
        # If Spotify accepted a resume, give it the normal grace period to
        # show up in a poll; if not, start a track on the next tick.
        state = state.model_copy(update={
            "idle_since": now if resumed else now - IDLE_RECOVERY_SECONDS,
            "idle_was_playing": True,
        })
    return state


# ---------------------------------------------------------------------------
# on_orbit_transit_arrival — called by engine when transit target is reached
# ---------------------------------------------------------------------------

def on_orbit_transit_arrival(
    state: DJState,
    now: float,
) -> DJState:
    """Transition orbit to dwell after transit arrival."""
    if state.orbit is None:
        return state
    new_orbit = start_dwell(state.orbit, now)
    return state.model_copy(update={
        "orbit": new_orbit,
        "pending_hop_type": "ORBIT DWELL",
    })
