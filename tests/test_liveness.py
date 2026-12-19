"""Scenario tests: every state has a way forward (see CLAUDE.md, Liveness).

Each test drives the pure logic through a sequence of events with an
advancing clock and asserts that the next track gets started — or, where
the user stopped on purpose, that it does not.
"""

from __future__ import annotations

import numpy as np
import pytest

from albart.core.commands import (
    BroadcastToMapCommand,
    FindNeighborsCommand,
    PlayTrackCommand,
    QueueTrackCommand,
    TrackStartedCommand,
)
from albart.core.navigation import (
    ENDED_RECOVERY_SECONDS,
    IDLE_RECOVERY_SECONDS,
    RECENT_KEEP,
    on_activate,
    on_neighbors_found,
    on_override,
    on_poll_tick,
    on_track_played,
    on_track_queued,
)
from albart.core.state import (
    DJState,
    MoodState,
    OrbitAnchorState,
    OrbitState,
    PlaybackSnapshot,
)

DURATION = 200_000


def pb(progress_ms, playing=True, t=0.0, track="t1"):
    return PlaybackSnapshot(
        progress_ms=progress_ms, duration_ms=DURATION, is_playing=playing,
        current_track_id=track, snapshot_time=t,
    )


def ended(t, track="t1"):
    """Spotify's shape for a finished track with nothing queued."""
    return pb(0, playing=False, t=t, track=track)


def vanished(t):
    return PlaybackSnapshot(snapshot_time=t)


def failed(t):
    return PlaybackSnapshot(snapshot_time=t, ok=False)


def plays(result):
    return [c.track_id for c in result.commands if isinstance(c, PlayTrackCommand)]


def finds(result):
    return [c for c in result.commands if isinstance(c, FindNeighborsCommand)]


@pytest.fixture
def base():
    """Mid-track, DJ started this track long ago."""
    return DJState(
        history=("t0", "t1"),
        played=frozenset({"t0", "t1"}),
        last_hop_time=1000.0,
        playback=pb(100_000, t=995.0),
    )


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def queues(result):
    return [c.track_id for c in result.commands if isinstance(c, QueueTrackCommand)]


class TestQueueAhead:
    """The pick is handed to Spotify's queue; every branch still leads to
    the next track."""

    @pytest.fixture
    def picked(self, base):
        return base.model_copy(update={"next_pick": "t2", "monitored_track": "t1"})

    def test_pick_is_queued_when_the_end_is_near(self, picked):
        assert queues(on_poll_tick(picked, pb(150_000, t=1000.0), now=1000.0)) == []
        result = on_poll_tick(picked, pb(185_000, t=1000.0), now=1000.0)
        assert queues(result) == ["t2"] and plays(result) == []

    def test_too_close_to_the_end_it_is_started_directly_instead(self, picked):
        result = on_poll_tick(picked, pb(197_000, t=1000.0), now=1000.0)
        assert queues(result) == [] and plays(result) == []
        result = on_poll_tick(picked, pb(198_500, t=1000.0), now=1000.0)
        assert plays(result) == ["t2"] and not result.commands[0].flush_queue

    def test_queue_that_was_refused_is_retried_then_started_directly(self, picked):
        # The engine never confirmed the queueing: state is unchanged.
        assert queues(on_poll_tick(picked, pb(185_000, t=1000.0), now=1000.0)) == ["t2"]
        assert queues(on_poll_tick(picked, pb(190_000, t=1005.0), now=1005.0)) == ["t2"]
        assert plays(on_poll_tick(picked, pb(198_500, t=1013.0), now=1013.0)) == ["t2"]

    def test_queued_pick_is_not_also_started_directly(self, picked):
        state = on_track_queued(picked, "t2")
        result = on_poll_tick(state, pb(199_000, t=1000.0), now=1000.0)
        assert plays(result) == [] and queues(result) == []

    def test_queued_pick_starting_is_recorded_as_a_play(self, picked):
        state = on_track_queued(picked, "t2")
        result = on_poll_tick(state, pb(1_500, t=1005.0, track="t2"), now=1005.0)
        assert result.state.history == ("t0", "t1", "t2")
        assert result.state.next_pick is None and result.state.queued_pick is None
        assert result.state.playback.progress_ms == 1_500         # the real position
        assert [c.track_id for c in result.commands if isinstance(c, TrackStartedCommand)] == ["t2"]

    def test_spotify_not_advancing_is_recovered_and_the_queue_given_up(self, picked):
        """Spotify stops at 0:00 on the last track that was started
        directly (not necessarily the one that just ended)."""
        state = on_track_queued(picked, "t2")
        state = on_poll_tick(state, pb(195_000, t=1000.0), now=1000.0).state
        result = on_poll_tick(state, ended(1005.0, track="t0"), now=1005.0)
        assert plays(result) == []                 # may still be changing track
        assert result.state.history == ("t0", "t1")    # and it is no manual change
        result = on_poll_tick(result.state, ended(1010.0, track="t0"), now=1010.0)
        assert plays(result) == []
        result = on_poll_tick(result.state, ended(1015.0, track="t0"),
                              now=1005.0 + ENDED_RECOVERY_SECONDS)
        assert plays(result) == ["t2"] and result.commands[0].flush_queue
        assert result.state.queue_ahead is False

    def test_session_vanishing_with_a_queued_pick_recovers(self, picked):
        state = on_track_queued(picked, "t2")
        state = on_poll_tick(state, pb(150_000, t=1000.0), now=1000.0).state
        state = on_poll_tick(state, vanished(1005.0), now=1005.0).state
        result = on_poll_tick(state, vanished(1005.0 + IDLE_RECOVERY_SECONDS),
                              now=1005.0 + IDLE_RECOVERY_SECONDS)
        assert plays(result) == ["t2"] and result.commands[0].flush_queue
        assert result.state.queue_ahead is True    # the device dropped: not the queue's fault

    def test_manual_change_keeps_a_queued_pick(self, picked):
        state = on_track_queued(picked, "t2")
        result = on_poll_tick(state, pb(2_000, t=1005.0, track="t9"), now=1005.0)
        assert result.state.history[-1] == "t9"
        assert result.state.next_pick == "t2" and result.state.queued_pick == "t2"
        # Near the end of the user's track nothing more is queued or started.
        result = on_poll_tick(result.state, pb(199_000, t=1200.0, track="t9"), now=1200.0)
        assert plays(result) == [] and queues(result) == []
        result = on_poll_tick(result.state, pb(1_000, t=1205.0, track="t2"), now=1205.0)
        assert result.state.history[-2:] == ("t9", "t2")

    def test_user_pause_with_a_queued_pick_stays_quiet(self, picked):
        state = on_track_queued(picked, "t2")
        result = on_poll_tick(state, pb(190_000, playing=False, t=1000.0), now=1000.0)
        result = on_poll_tick(result.state, pb(190_000, playing=False, t=1100.0), now=1100.0)
        assert plays(result) == []

    def test_direct_play_while_queued_empties_the_queue_first(self, picked):
        state = on_track_queued(picked, "t2")
        result = on_override(state, "t7", now=1000.0)
        assert plays(result) == ["t7"] and result.commands[0].flush_queue
        played = on_track_played(result.state, "t7", 1000.0).state
        assert played.queued_pick is None

    def test_later_pick_survives_the_queued_one_starting(self, picked):
        """The "Next" button replaced the pick after it was queued."""
        state = on_track_queued(picked, "t2").model_copy(update={"next_pick": "t5"})
        result = on_poll_tick(state, pb(1_000, t=1005.0, track="t2"), now=1005.0)
        assert result.state.history[-1] == "t2" and result.state.next_pick == "t5"

    def test_no_queueing_when_turned_off(self, picked):
        state = picked.model_copy(update={"queue_ahead": False})
        assert queues(on_poll_tick(state, pb(185_000, t=1000.0), now=1000.0)) == []


class TestTrackEnd:
    def test_ended_with_pending_pick_plays_it(self, base):
        state = base.model_copy(update={"next_pick": "t2"})
        result = on_poll_tick(state, ended(1000.0), now=1000.0)
        assert plays(result) == ["t2"]

    def test_ended_then_vanished_still_recovers(self, base):
        """A finished track shows as stopped for one poll, then the session
        disappears.  That is a natural end, not a user pause."""
        state = base.model_copy(update={"next_pick": "t2"})
        result = on_poll_tick(state, ended(1000.0), now=1000.0)
        assert plays(result) == ["t2"]
        # The play failed (state left as is); the session then vanishes.
        state, now, started = result.state, 1000.0, []
        for _ in range(8):
            now += 5.0
            result = on_poll_tick(state, vanished(now), now=now)
            started += plays(result)
            state = result.state
        assert started, "must keep trying to start the pending pick"
        assert set(started) == {"t2"}

    def test_ended_with_nothing_picked_picks_and_plays(self, base, rng):
        """The pick window produced nothing; the track then ended."""
        result = on_poll_tick(base, ended(1000.0), now=1000.0)
        queries = finds(result)
        assert len(queries) == 1
        found = on_neighbors_found(
            result.state, [("t5", 0.1), ("t6", 0.2)], {}, "normal", 1000.0, rng,
            query=queries[0],
        )
        assert len(plays(found)) == 1, "stalled: the pick must start at once"

    def test_failed_play_at_track_end_is_retried(self, base):
        state = base.model_copy(update={
            "next_pick": "t2", "monitored_track": "t1", "monitor_start": 990.0,
        })
        result = on_poll_tick(state, pb(199_000, t=1000.0), now=1000.0)
        assert plays(result) == ["t2"]
        # play_track failed: the engine keeps the state logic returned.
        state = result.state
        assert state.next_pick == "t2"
        result = on_poll_tick(state, ended(1005.0), now=1005.0)
        assert plays(result) == ["t2"]

    def test_just_started_track_gets_time_to_settle(self, base):
        """Right after a play Spotify can briefly look stopped at 0:00."""
        state = on_track_played(base, "t2", now=1000.0).state
        state = state.model_copy(update={"next_pick": "t3"})
        result = on_poll_tick(state, ended(1005.0, "t2"), now=1005.0)
        assert plays(result) == []
        later = 1005.0 + ENDED_RECOVERY_SECONDS
        result = on_poll_tick(result.state, ended(later, "t2"), now=later)
        # It never got going, so nobody has heard it: it is sent again, and
        # the pick made for after it is kept.
        assert plays(result) == ["t2"]
        state = on_track_played(result.state, "t2", later).state
        assert state.history[-1] == "t2" and state.next_pick == "t3"

    def test_vanished_with_nothing_picked_plays_within_one_recovery(self, base, rng):
        state = on_poll_tick(base, vanished(1000.0), now=1000.0).state
        now = 1000.0 + IDLE_RECOVERY_SECONDS + 1
        result = on_poll_tick(state, vanished(now), now=now)
        queries = finds(result)
        assert len(queries) == 1
        found = on_neighbors_found(
            result.state, [("t5", 0.1)], {}, "normal", now, rng, query=queries[0],
        )
        assert plays(found) == ["t5"]

    def test_play_does_not_rebroadcast_the_old_track(self, base):
        state = base.model_copy(update={"next_pick": "t2"})
        result = on_poll_tick(state, pb(199_000, t=1000.0), now=1000.0)
        assert not any(isinstance(c, BroadcastToMapCommand) for c in result.commands)


class TestUserPause:
    def test_mid_track_pause_is_left_alone(self, base):
        state = base.model_copy(update={"next_pick": "t2"})
        now = 1000.0
        for _ in range(60):
            now += 5.0
            result = on_poll_tick(state, pb(100_000, playing=False, t=now), now=now)
            assert plays(result) == []
            state = result.state

    def test_pause_then_vanish_stays_quiet(self, base):
        state = base.model_copy(update={"next_pick": "t2"})
        state = on_poll_tick(state, pb(100_000, playing=False, t=1000.0), now=1000.0).state
        now = 1000.0
        for _ in range(60):
            now += 5.0
            result = on_poll_tick(state, vanished(now), now=now)
            assert plays(result) == [] and finds(result) == []
            state = result.state


class TestFailedPolls:
    def test_failed_polls_do_not_cut_the_playing_track(self, base):
        state = base.model_copy(update={
            "next_pick": "t2", "playback": pb(10_000, t=1000.0),
        })
        now = 1000.0
        for _ in range(12):  # a minute of failures, track far from its end
            now += 5.0
            result = on_poll_tick(state, failed(now), now=now)
            assert plays(result) == []
            state = result.state
        assert state.playback.current_track_id == "t1"  # last real snapshot kept
        assert state.idle_since is None

    def test_pending_pick_still_starts_on_time_during_failures(self, base):
        """With polls failing, progress is extrapolated from the last one."""
        state = base.model_copy(update={
            "next_pick": "t2", "playback": pb(190_000, t=1000.0),
        })
        result = on_poll_tick(state, failed(1005.0), now=1005.0)
        assert plays(result) == []
        result = on_poll_tick(result.state, failed(1009.0), now=1009.0)
        assert plays(result) == ["t2"]


class TestOverride:
    def test_override_reactivates_a_paused_dj(self, base):
        state = base.model_copy(update={"dj_active": False})
        result = on_poll_tick(state, pb(50_000, t=1000.0), now=1000.0, override_tid="t9")
        assert plays(result) == ["t9"]
        assert result.state.dj_active

    def test_override_for_the_playing_track_does_not_restart_it(self, base):
        state = base.model_copy(update={"playback": pb(50_000, t=1000.0)})
        result = on_override(state, "t1", now=1000.0)
        assert plays(result) == []

    def test_override_drops_the_discarded_picks_labels(self, base):
        state = base.model_copy(update={
            "next_pick": "t2", "pending_hop_type": "ORBIT TRANSIT", "orbit_picked": True,
        })
        result = on_override(state, "t9", now=1000.0)
        played = on_track_played(result.state, "t9", now=1000.0).state
        assert played.set_starts == ()


class TestActivate:
    def test_activate_with_no_session_starts_music(self, base, rng):
        """Resume pressed after the device went to sleep during a pause."""
        state = base.model_copy(update={"dj_active": False, "playback": vanished(990.0)})
        state = on_poll_tick(state, vanished(995.0), now=995.0).state
        state = on_activate(state, now=1000.0)
        result = on_poll_tick(state, vanished(1005.0), now=1005.0)
        assert finds(result) or plays(result)

    def test_activate_while_playing_changes_nothing_else(self, base):
        state = on_activate(base.model_copy(update={"dj_active": False}), now=1000.0)
        assert state.dj_active and state.idle_since is None


class TestExhaustion:
    def _query(self, state):
        return FindNeighborsCommand(
            target_track_id="t1", space="25d", exclude_played=state.played,
            mood_mask_active=bool(state.mood.descriptors),
        )

    def test_empty_result_widens_by_forgetting_old_history(self, rng):
        history = tuple(f"t{i}" for i in range(40))
        state = DJState(history=history, played=frozenset(history))
        result = on_neighbors_found(state, [], {}, "normal", 0.0, rng, query=self._query(state))
        (retry,) = finds(result)
        recent = frozenset(history[-RECENT_KEEP:])
        assert retry.relax == 1
        assert retry.exclude_played == recent
        assert history[-1] in retry.exclude_played  # never re-pick the current track
        assert result.state.played == recent

    def test_then_ignores_the_mood_filter(self, rng):
        state = DJState(
            history=("t0", "t1"), played=frozenset({"t0", "t1"}),
            mood=MoodState(descriptors=("jazz",)),
        )
        result = on_neighbors_found(state, [], {}, "normal", 0.0, rng, query=self._query(state))
        (retry,) = finds(result)
        # First let the mood's own tracks repeat (all but the last couple)…
        assert retry.relax == 2 and retry.mood_mask_active
        assert retry.exclude_played == frozenset({"t0", "t1"})
        # …and only then give up on the mood.
        result = on_neighbors_found(state, [], {}, "normal", 0.0, rng, query=retry)
        (retry,) = finds(result)
        assert retry.relax == 3 and not retry.mood_mask_active

    def test_gives_up_for_this_tick_when_nothing_is_left_to_widen(self, rng):
        state = DJState(history=("t0", "t1"), played=frozenset({"t0", "t1"}))
        query = self._query(state).model_copy(update={"relax": 3})
        result = on_neighbors_found(state, [], {}, "normal", 0.0, rng, query=query)
        assert result.commands == []

    def test_orbit_search_is_widened_too_and_keeps_anchors_out(self, rng):
        history = tuple(f"t{i}" for i in range(40))
        state = DJState(
            history=history, played=frozenset(history),
            orbit=OrbitState(anchors=(
                OrbitAnchorState(description="A", track_id="a1"),
                OrbitAnchorState(description="B", track_id="a2"),
            )),
        )
        query = self._query(state).model_copy(update={
            "exclude_played": state.played | {"a1", "a2"}, "hop_type": "orbit_dwell",
        })
        result = on_neighbors_found(state, [], {}, "orbit_dwell", 0.0, rng, query=query)
        (retry,) = finds(result)
        assert {"a1", "a2"} <= retry.exclude_played

    def test_non_finite_distance_is_ignored(self, base, rng):
        result = on_neighbors_found(
            base, [("bad", float("nan")), ("t5", 0.2)], {}, "normal", 1000.0, rng,
        )
        assert result.state.next_pick == "t5"


class TestReviewFindings:
    """Core scenarios found by the independent review of the audit fixes."""

    PAUSED = PlaybackSnapshot(
        progress_ms=100_000, duration_ms=200_000, is_playing=False,
        current_track_id="t1", snapshot_time=995.0,
    )

    def _plays_or_picks(self, result):
        return [c for c in result.commands
                if isinstance(c, (PlayTrackCommand, FindNeighborsCommand))]

    def test_successful_resume_gets_a_grace_period(self):
        state = DJState(history=("t0", "t1"), played=frozenset({"t0", "t1"}),
                        dj_active=False, playback=self.PAUSED, next_pick="t2")
        state = on_activate(state, now=1000.0, resumed=True)
        # One empty poll while the device wakes must not replace the track…
        result = on_poll_tick(state, PlaybackSnapshot(snapshot_time=1002.0), now=1002.0)
        assert not self._plays_or_picks(result)
        # …but lasting silence is still recovered.
        result = on_poll_tick(result.state, PlaybackSnapshot(snapshot_time=1020.0), now=1020.0)
        assert self._plays_or_picks(result)

    def test_failed_resume_starts_a_track_on_the_next_tick(self):
        state = DJState(history=("t0", "t1"), played=frozenset({"t0", "t1"}),
                        dj_active=False, playback=self.PAUSED, next_pick="t2")
        state = on_activate(state, now=1000.0)
        result = on_poll_tick(state, PlaybackSnapshot(snapshot_time=1002.0), now=1002.0)
        assert self._plays_or_picks(result)

    def test_track_the_user_just_started_is_not_taken_for_ended(self):
        """One poll catches the user's new track still loading at 0:00."""
        playing = self.PAUSED.model_copy(update={"is_playing": True})
        state = DJState(history=("t0", "t1"), played=frozenset({"t0", "t1"}),
                        last_play_time=500.0, playback=playing)
        loading = PlaybackSnapshot(progress_ms=0, duration_ms=200_000, is_playing=False,
                                   current_track_id="mine", snapshot_time=1000.0)
        result = on_poll_tick(state, loading, now=1000.0)
        assert not self._plays_or_picks(result)

    def test_failed_polls_do_not_play_over_a_user_pause(self):
        state = DJState(history=("t0", "t1"), played=frozenset({"t0", "t1"}),
                        playback=self.PAUSED, next_pick="t2")
        now = 1000.0
        for _ in range(30):
            now += 5
            result = on_poll_tick(state, PlaybackSnapshot(snapshot_time=now, ok=False), now=now)
            state = result.state
            assert not self._plays_or_picks(result)


class TestUserTakesOver:
    def _playing(self, tid, now, progress=60_000):
        return PlaybackSnapshot(progress_ms=progress, duration_ms=200_000, is_playing=True,
                                current_track_id=tid, snapshot_time=now)

    def _state(self, **kw):
        base = dict(history=("t0", "t1"), played=frozenset({"t0", "t1"}),
                    playback=self._playing("t1", 995.0), last_play_time=900.0)
        base.update(kw)
        return DJState(**base)

    def test_manual_change_wins_over_a_pending_pick(self):
        state = self._state(next_pick="t2", monitored_track="t1", monitor_start=950.0)
        result = on_poll_tick(state, self._playing("mine", 1000.0, progress=2_000), now=1000.0)
        assert not [c for c in result.commands if isinstance(c, PlayTrackCommand)]
        assert result.state.history[-1] == "mine" and result.state.next_pick is None

    def test_dropped_orbit_pick_gives_its_step_back(self):
        before = OrbitState(anchors=(
            OrbitAnchorState(description="A", track_id="a1"),
            OrbitAnchorState(description="B", track_id="a2"),
        ), transit_remaining=5, transit_total=8)
        after = before.model_copy(update={"transit_remaining": 4})
        state = self._state(next_pick="t2", monitored_track="t1", orbit=after,
                            orbit_before_pick=before, orbit_picked=True)
        result = on_poll_tick(state, self._playing("mine", 1000.0), now=1000.0)
        assert result.state.orbit.transit_remaining == 5

    def test_going_back_to_the_previous_track_is_followed(self):
        result = on_poll_tick(self._state(), self._playing("t0", 1000.0), now=1000.0)
        assert result.state.history == ("t0", "t1", "t0")

    def test_stale_poll_right_after_our_play_is_not_a_manual_change(self):
        state = self._state(last_play_time=998.0, orbit=OrbitState(anchors=(
            OrbitAnchorState(description="A", track_id="a1"),
            OrbitAnchorState(description="B", track_id="a2"),
        )))
        result = on_poll_tick(state, self._playing("t0", 1000.0, progress=199_000), now=1000.0)
        assert result.state.history == ("t0", "t1")
        assert not finds(result)            # and no pick that would monitor the wrong track

    def test_spotify_control_still_follows_what_the_user_plays(self):
        state = self._state(dj_active=False)
        result = on_poll_tick(state, self._playing("mine", 1000.0), now=1000.0)
        assert result.state.history[-1] == "mine"
        assert not [c for c in result.commands
                    if isinstance(c, (PlayTrackCommand, FindNeighborsCommand))]

    def test_podcast_is_left_alone_then_music_resumes(self):
        """Spotify reports 'playing' with no track for episodes, ads, local files."""
        state = self._state(next_pick="t2", monitored_track="t1")
        now = 1000.0
        for _ in range(60):                 # five minutes of podcast
            now += 5
            result = on_poll_tick(
                state, PlaybackSnapshot(is_playing=True, snapshot_time=now), now=now)
            state = result.state
            assert not [c for c in result.commands if isinstance(c, PlayTrackCommand)]
        played = []
        for _ in range(6):                  # it ends: the session goes away
            now += 5
            result = on_poll_tick(state, PlaybackSnapshot(snapshot_time=now), now=now)
            state = result.state
            played += [c for c in result.commands if isinstance(c, PlayTrackCommand)]
        assert [c.track_id for c in played] == ["t2"]


class TestTrackThatNeverCameUp:
    """Spotify accepts a play, reports the track playing for a few seconds
    and then has no session at all: the player never loaded it (seen on a
    very slow network, 2026-12-19).  The DJ sends the same track again; it
    does not count it as heard and move on through the orbit."""

    def _started(self, base, now=1000.0):
        orbit = OrbitState(anchors=(
            OrbitAnchorState(description="A", track_id="a"),
            OrbitAnchorState(description="B", track_id="b"),
        ), dwell_start_mono=now)
        state = base.model_copy(update={"orbit": orbit})
        return on_track_played(state, "t2", now).state

    def _recover(self, state, now):
        """The session vanishes and stays gone until recovery acts."""
        state = on_poll_tick(state, vanished(now), now=now).state
        now += IDLE_RECOVERY_SECONDS + 1
        return on_poll_tick(state, vanished(now), now=now), now

    def test_same_track_is_sent_again(self, base):
        state = self._started(base)
        # Spotify's servers report it playing although the player is silent.
        state = on_poll_tick(state, pb(5_000, t=1005.0, track="t2"), now=1005.0).state
        state = on_poll_tick(state, pb(10_000, t=1010.0, track="t2"), now=1010.0).state
        result, now = self._recover(state, 1015.0)
        assert plays(result) == ["t2"] and finds(result) == []
        after = on_track_played(result.state, "t2", now).state
        assert after.history == ("t0", "t1", "t2")          # one entry, not two
        assert after.orbit == state.orbit                    # the orbit has not moved

    def test_stopped_at_zero_is_also_sent_again(self, base):
        state = self._started(base)
        state = on_poll_tick(state, ended(1005.0, track="t2"), now=1005.0).state
        now = 1005.0 + ENDED_RECOVERY_SECONDS + 1
        result = on_poll_tick(state, ended(now, track="t2"), now=now)
        assert plays(result) == ["t2"] and finds(result) == []

    def test_after_a_few_attempts_it_moves_on(self, base):
        """A track that cannot be played must not hold the DJ for ever."""
        state, now, sent = self._started(base), 1005.0, 0
        for _ in range(10):
            result, now = self._recover(state, now)
            if finds(result):
                break
            assert plays(result) == ["t2"]
            sent += 1
            state = on_track_played(result.state, "t2", now).state
            now += 5.0
        else:
            pytest.fail("never moved on to another track")
        assert 1 <= sent <= 5

    def test_track_that_really_played_is_not_sent_again(self, base):
        state = self._started(base)
        state = on_poll_tick(state, pb(25_000, t=1025.0, track="t2"), now=1025.0).state
        result, _ = self._recover(state, 1030.0)
        assert plays(result) == [] and len(finds(result)) == 1

    def test_failed_polls_do_not_count_as_playing(self, base):
        state = self._started(base)
        for now in (1005.0, 1010.0, 1015.0, 1020.0, 1025.0, 1030.0):
            state = on_poll_tick(state, failed(now), now=now).state
        result, _ = self._recover(state, 1035.0)
        assert plays(result) == ["t2"]

    def test_users_own_track_is_not_replayed_when_it_ends(self, base):
        state = self._started(base)
        state = on_poll_tick(state, pb(3_000, t=1005.0, track="t9"), now=1005.0).state
        assert state.history[-1] == "t9"
        result, _ = self._recover(state, 1010.0)
        assert plays(result) == [] and len(finds(result)) == 1
