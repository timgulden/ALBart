"""Tests for core/navigation.py — main DJ decision functions."""

from __future__ import annotations

import numpy as np
import pytest

from albart.core.commands import (
    BroadcastToMapCommand,
    ComputeLongHopTargetCommand,
    FindNeighborsCommand,
    PlayTrackCommand,
    UpdateOrbitPositionCommand,
)
from albart.core.navigation import (
    on_neighbors_found,
    on_orbit_transit_arrival,
    on_override,
    on_poll_tick,
    on_track_played,
)
from albart.core.state import (
    DJState,
    OrbitAnchorState,
    OrbitPhase,
    OrbitState,
    PlaybackSnapshot,
)


@pytest.fixture
def playing_state():
    """State with one track in history and active playback."""
    return DJState(
        history=("track_1",),
        played=frozenset({"track_1"}),
        total_tracks=100,
        playback=PlaybackSnapshot(
            progress_ms=180_000,
            duration_ms=200_000,
            snapshot_time=1000.0,
            is_playing=True,
            current_track_id="track_1",
        ),
    )


@pytest.fixture
def rng():
    return np.random.default_rng(42)


class TestOnPollTick:
    def test_noop_when_no_history(self):
        state = DJState()
        pb = PlaybackSnapshot()
        result = on_poll_tick(state, pb, now=0.0)
        assert result.commands == []

    def test_adopts_playing_track_when_no_history(self):
        """Started with no device; user later presses play in Spotify."""
        pb = PlaybackSnapshot(
            is_playing=True, current_track_id="track_9", snapshot_time=50.0,
        )
        result = on_poll_tick(DJState(), pb, now=50.0)
        assert result.state.history == ("track_9",)
        assert "track_9" in result.state.played
        assert result.state.last_hop_time == 50.0
        assert result.commands == [BroadcastToMapCommand(track_id="track_9")]

    def test_no_adopt_when_paused_and_no_history(self):
        pb = PlaybackSnapshot(is_playing=False, current_track_id="track_9")
        result = on_poll_tick(DJState(), pb, now=0.0)
        assert result.state.history == ()
        assert result.commands == []

    def test_noop_when_stop_requested(self, playing_state):
        state = playing_state.model_copy(update={"stop_requested": True})
        result = on_poll_tick(state, state.playback, now=1000.0)
        assert result.commands == []

    def test_vanished_playback_waits_before_recovering(self, playing_state):
        """Session gone for a moment (track transition) — just note the time."""
        result = on_poll_tick(playing_state, PlaybackSnapshot(), now=1000.0)
        assert result.state.idle_since == 1000.0
        assert result.state.idle_was_playing
        assert not any(isinstance(c, PlayTrackCommand) for c in result.commands)

        result = on_poll_tick(result.state, PlaybackSnapshot(), now=1005.0)
        assert not any(isinstance(c, PlayTrackCommand) for c in result.commands)

    def test_vanished_playback_plays_pending_pick(self, playing_state):
        """Track ended / device dropped mid-play: start the pending pick."""
        state = playing_state.model_copy(update={"next_pick": "track_2"})
        state = on_poll_tick(state, PlaybackSnapshot(), now=1000.0).state
        result = on_poll_tick(state, PlaybackSnapshot(), now=1020.0)
        assert PlayTrackCommand(track_id="track_2") in result.commands
        # The pick stays pending until the play succeeds, so it is retried.
        assert result.state.next_pick == "track_2"
        assert result.state.idle_since == 1020.0  # paces the next retry

    def test_vanished_playback_picks_when_nothing_pending(self, playing_state):
        state = on_poll_tick(playing_state, PlaybackSnapshot(), now=1000.0).state
        result = on_poll_tick(state, PlaybackSnapshot(), now=1020.0)
        assert any(isinstance(c, FindNeighborsCommand) for c in result.commands)

    def test_no_recovery_when_vanished_from_pause(self, playing_state):
        """User paused, then Spotify dropped the session — stay quiet."""
        paused = playing_state.playback.model_copy(update={"is_playing": False})
        state = playing_state.model_copy(update={"playback": paused, "next_pick": "track_2"})
        state = on_poll_tick(state, PlaybackSnapshot(), now=1000.0).state
        result = on_poll_tick(state, PlaybackSnapshot(), now=5000.0)
        assert not any(isinstance(c, PlayTrackCommand) for c in result.commands)
        assert result.state.next_pick == "track_2"

    def test_no_recovery_when_dj_paused(self, playing_state):
        state = playing_state.model_copy(update={"dj_active": False, "next_pick": "track_2"})
        state = on_poll_tick(state, PlaybackSnapshot(), now=1000.0).state
        result = on_poll_tick(state, PlaybackSnapshot(), now=1020.0)
        assert not any(isinstance(c, PlayTrackCommand) for c in result.commands)

    def test_idle_cleared_when_playback_returns(self, playing_state):
        state = on_poll_tick(playing_state, PlaybackSnapshot(), now=1000.0).state
        result = on_poll_tick(state, playing_state.playback, now=1005.0)
        assert result.state.idle_since is None

    def test_manual_change_detected(self, playing_state):
        """When Spotify track changes and we have no pending pick."""
        pb = playing_state.playback.model_copy(update={
            "current_track_id": "new_track",
        })
        result = on_poll_tick(playing_state, pb, now=1001.0)
        assert "new_track" in result.state.history
        assert "new_track" in result.state.played

    def test_pending_pick_plays_at_song_end(self, playing_state):
        """When a pick is pending and song is about to end."""
        state = playing_state.model_copy(update={
            "next_pick": "track_2",
            "monitored_track": "track_1",
            "monitor_start": 990.0,
        })
        # Song about to end: 1s remaining
        pb = state.playback.model_copy(update={
            "progress_ms": 199_000,
            "duration_ms": 200_000,
            "snapshot_time": 1000.0,
        })
        result = on_poll_tick(state, pb, now=1000.0)
        play_cmds = [c for c in result.commands if isinstance(c, PlayTrackCommand)]
        assert len(play_cmds) == 1
        assert play_cmds[0].track_id == "track_2"
        # Cleared by on_track_played once the play has succeeded.
        assert result.state.next_pick == "track_2"

    def test_normal_pick_near_song_end(self, playing_state):
        """Should initiate pick when remaining < 8s and no pending pick."""
        pb = playing_state.playback.model_copy(update={
            "progress_ms": 195_000,
            "duration_ms": 200_000,
            "snapshot_time": 1000.0,
        })
        result = on_poll_tick(playing_state, pb, now=1000.0)
        find_cmds = [c for c in result.commands if isinstance(c, FindNeighborsCommand)]
        assert len(find_cmds) == 1
        assert find_cmds[0].hop_type == "normal"

    def test_too_early_to_pick(self, playing_state):
        """Should not pick when most of song remaining."""
        pb = playing_state.playback.model_copy(update={
            "progress_ms": 10_000,
            "duration_ms": 200_000,
            "snapshot_time": 1000.0,
        })
        result = on_poll_tick(playing_state, pb, now=1000.0)
        find_cmds = [c for c in result.commands if isinstance(c, FindNeighborsCommand)]
        assert len(find_cmds) == 0

    def test_long_hop_after_interval(self, playing_state):
        """Should trigger long hop when hop interval has elapsed."""
        state = playing_state.model_copy(update={
            "history": ("track_0", "track_1"),
            "played": frozenset({"track_0", "track_1"}),
            "last_hop_time": 0.0,  # 1800s ago
            "hop_interval_seconds": 1800.0,
        })
        pb = state.playback.model_copy(update={
            "progress_ms": 195_000,
            "duration_ms": 200_000,
            "snapshot_time": 1800.0,
        })
        result = on_poll_tick(state, pb, now=1800.0)
        long_cmds = [c for c in result.commands if isinstance(c, ComputeLongHopTargetCommand)]
        assert len(long_cmds) == 1

    def test_override_takes_priority(self, playing_state):
        result = on_poll_tick(
            playing_state, playing_state.playback,
            now=1000.0, override_tid="override_track",
        )
        play_cmds = [c for c in result.commands if isinstance(c, PlayTrackCommand)]
        assert len(play_cmds) == 1
        assert play_cmds[0].track_id == "override_track"


class TestOnNeighborsFound:
    def test_picks_from_candidates(self, playing_state, rng):
        candidates = [("t2", 0.1), ("t3", 0.2), ("t4", 0.3)]
        artists = {"t2": "a", "t3": "b", "t4": "c"}
        result = on_neighbors_found(
            playing_state, candidates, artists, "normal", 1000.0, rng,
        )
        assert result.state.next_pick in {"t2", "t3", "t4"}
        assert result.state.monitored_track is not None

    def test_no_candidates_resets_played(self, playing_state, rng):
        result = on_neighbors_found(
            playing_state, [], {}, "normal", 1000.0, rng,
        )
        # Only the recent history is kept, so the current track cannot be
        # picked straight back.
        assert result.state.played == frozenset({"track_1"})
        assert result.state.next_pick is None

    def test_orbit_no_candidates_doesnt_reset(self, rng):
        state = DJState(
            orbit=OrbitState(
                anchors=(OrbitAnchorState(description="A", track_id="t1"),),
            ),
            history=("t1",),
            played=frozenset({"t1"}),
        )
        result = on_neighbors_found(state, [], {}, "orbit_dwell", 1000.0, rng)
        assert result.state.played == frozenset({"t1"})  # not cleared


class TestOnTrackPlayed:
    def test_updates_history(self, playing_state):
        result = on_track_played(playing_state, "track_2", now=1001.0)
        assert result.state.history[-1] == "track_2"
        assert "track_2" in result.state.played
        assert result.state.next_pick is None

    def test_long_hop_marks_set_start(self, playing_state):
        state = playing_state.model_copy(update={"pending_hop_type": "NEW SET"})
        result = on_track_played(state, "track_2", now=1001.0)
        labels = dict(result.state.set_starts)
        assert labels["track_2"] == "NEW SET"
        assert result.state.pending_hop_type is None

    def test_orbit_position_update(self):
        state = DJState(
            orbit=OrbitState(
                anchors=(OrbitAnchorState(description="A", track_id="t1"),),
            ),
            orbit_picked=True,
            history=("t1",),
        )
        result = on_track_played(state, "t2", now=100.0)
        assert result.state.orbit.last_played_tid == "t2"
        update_cmds = [c for c in result.commands
                       if isinstance(c, UpdateOrbitPositionCommand)]
        assert len(update_cmds) == 1

    def test_broadcasts_to_map(self, playing_state):
        result = on_track_played(playing_state, "track_2", now=1001.0)
        bcast = [c for c in result.commands if isinstance(c, BroadcastToMapCommand)]
        assert len(bcast) == 1
        assert bcast[0].track_id == "track_2"

    def test_resets_playback_cache(self, playing_state):
        result = on_track_played(playing_state, "track_2", now=1001.0)
        assert result.state.playback.progress_ms == 0
        assert result.state.playback.duration_ms == 300_000


class TestOnOverride:
    def test_override(self, playing_state):
        result = on_override(playing_state, "override_t", now=1002.0)
        assert result.state.last_hop_time == 1002.0
        assert result.state.next_pick is None
        play_cmds = [c for c in result.commands if isinstance(c, PlayTrackCommand)]
        assert play_cmds[0].track_id == "override_t"


class TestOnOrbitTransitArrival:
    def test_transitions_to_dwell(self):
        state = DJState(
            orbit=OrbitState(
                anchors=(
                    OrbitAnchorState(description="A", track_id="t1"),
                    OrbitAnchorState(description="B", track_id="t2"),
                ),
                current_index=1,
                phase=OrbitPhase.TRANSIT,
            ),
        )
        new_state = on_orbit_transit_arrival(state, now=5000.0)
        assert new_state.orbit.phase == OrbitPhase.DWELL
        assert new_state.pending_hop_type == "ORBIT DWELL"

    def test_no_orbit_noop(self):
        state = DJState()
        new_state = on_orbit_transit_arrival(state, now=5000.0)
        assert new_state.orbit is None
