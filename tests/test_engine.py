"""Engine tests: the real poll loop body against fake effects and a fake clock."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import albart.engine as engine_module
from albart.core.state import MoodState
from albart.engine import Engine
from tests.fakes import FakeBroadcast, FakeClock, FakeDB, FakePlayback, FakeUDP

TICK = 5.0


@pytest.fixture
def rig(monkeypatch, tmp_path):
    clock = FakeClock()
    monkeypatch.setattr(engine_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(engine_module, "OVERRIDE_PATH", tmp_path / "dj_override.txt")
    db = FakeDB()
    playback = FakePlayback(clock)
    engine = Engine(db, playback, FakeBroadcast(), FakeUDP())
    # Start as if the DJ had been playing t0 for a while.
    playback.play_track("t0")
    engine._publish(engine._seed(engine.get_snapshot(), "t0"))
    playback.plays.clear()
    return SimpleNamespace(engine=engine, db=db, playback=playback, clock=clock)


def run(rig, seconds: float) -> None:
    for _ in range(int(seconds / TICK)):
        rig.clock.advance(TICK)
        rig.engine.tick()


def no_immediate_repeats(plays: list[str]) -> bool:
    return all(a != b for a, b in zip(plays, plays[1:]))


class TestKeepsPlaying:
    def test_plays_track_after_track(self, rig):
        run(rig, 1000)
        assert len(rig.playback.plays) >= 4
        assert len(set(rig.playback.plays)) == len(rig.playback.plays)

    def test_survives_a_database_outage(self, rig):
        run(rig, 100)
        rig.db.fail = True
        run(rig, 300)          # the current track ends during the outage
        rig.db.fail = False
        before = len(rig.playback.plays)
        run(rig, 300)
        assert len(rig.playback.plays) > before

    def test_failed_plays_are_retried_until_one_succeeds(self, rig):
        rig.playback.play_ok = False
        rig.playback.queue_ok = False      # the device takes nothing at all
        run(rig, 400)          # track ends; every play attempt fails
        assert rig.playback.plays == []
        rig.playback.play_ok = True
        run(rig, 30)
        assert len(rig.playback.plays) == 1

    def test_recovers_when_the_session_vanishes(self, rig):
        run(rig, 50)
        rig.playback.drop_session()
        run(rig, 60)
        assert len(rig.playback.plays) == 1

    def test_failed_polls_do_not_interrupt_the_track(self, rig):
        run(rig, 20)
        rig.playback.poll_ok = False
        run(rig, 100)
        assert rig.playback.plays == []
        assert rig.engine.get_snapshot().history[-1] == "t0"

    def test_tiny_mood_set_never_repeats_the_same_track_back_to_back(self, rig):
        rig.engine._mood_mask = frozenset({"t1", "t2", "t3"})
        rig.engine.update_param("mood", MoodState(descriptors=("x",)))
        run(rig, 3000)
        plays = rig.playback.plays
        assert len(plays) >= 10
        assert no_immediate_repeats(plays)

    def test_empty_mood_set_does_not_silence_the_dj(self, rig):
        rig.engine._mood_mask = frozenset()
        rig.engine.update_param("mood", MoodState(descriptors=("x",)))
        run(rig, 1000)
        assert len(rig.playback.plays) >= 4

    def test_unknown_current_track_still_gets_a_follow_up(self, rig):
        """The user played something that is not in the library."""
        rig.engine._ingest_failed.add("zz")      # ingestion not possible
        rig.playback.play_track("zz")
        rig.playback.plays.clear()
        run(rig, 400)
        assert rig.engine.get_snapshot().history[1] == "zz"
        assert len(rig.playback.plays) >= 1


class TestServerRequests:
    def test_param_set_during_a_tick_is_not_lost(self, rig):
        rig.playback.on_poll = lambda: rig.engine.update_param("temperature", 0.9)
        run(rig, 5)
        rig.playback.on_poll = None
        assert rig.engine.get_snapshot().temperature == 0.9
        run(rig, 5)
        assert rig.engine.get_snapshot().temperature == 0.9

    def test_stop_requested_during_a_tick_is_not_lost(self, rig):
        rig.playback.on_poll = rig.engine.request_stop
        run(rig, 5)
        assert rig.engine.get_snapshot().stop_requested

    def test_skip_after_pause_leaves_the_dj_active(self, rig):
        rig.engine.update_param("dj_active", False)
        assert rig.engine.skip() is not None
        assert rig.engine.get_snapshot().dj_active
        run(rig, 400)                     # the skipped-to track ends
        assert len(rig.playback.plays) >= 2

    def test_play_on_a_paused_dj_is_followed_by_more_music(self, rig):
        rig.engine.update_param("dj_active", False)
        assert rig.engine.play("t20")
        state = rig.engine.get_snapshot()
        assert state.dj_active and state.history[-1] == "t20"
        run(rig, 400)
        assert len(rig.playback.plays) >= 2

    def test_play_reports_failure(self, rig):
        rig.playback.play_ok = False
        assert not rig.engine.play("t20")

    def test_activate_with_no_session_starts_music(self, rig):
        rig.engine.update_param("dj_active", False)
        run(rig, 10)
        rig.playback.drop_session()
        run(rig, 60)
        assert rig.playback.plays == []   # paused: stays quiet
        rig.engine.activate()
        run(rig, 15)
        assert len(rig.playback.plays) == 1

    def test_map_click_on_paused_dj(self, rig):
        rig.engine.update_param("dj_active", False)
        engine_module.OVERRIDE_PATH.write_text("t15")
        run(rig, 400)
        assert rig.playback.plays[0] == "t15"
        assert len(rig.playback.plays) >= 2

    def test_failing_queued_action_does_not_stop_the_engine(self, rig):
        rig.engine.enqueue_action(lambda s: 1 / 0)
        run(rig, 400)
        assert len(rig.playback.plays) >= 1


def run_timed(rig, seconds: float) -> None:
    """Like ``Engine.run()``: sleep for as long as the engine asks."""
    end = rig.clock.now + seconds
    while rig.clock.now < end:
        rig.clock.advance(rig.engine._seconds_until_next_tick())
        rig.engine.tick()


class TestReviewFindings:
    """Scenarios found by the independent review of the audit fixes."""

    def test_next_track_starts_just_before_the_current_one_ends(self, rig, caplog):
        """Without the queue, the designed transition is a direct start just
        before the end — not stall recovery after the fact."""
        import logging
        caplog.set_level(logging.INFO)
        rig.playback.queue_ok = False
        starts = []
        real_play = rig.playback.play_track

        def play(tid):
            starts.append(rig.clock.now - rig.playback.started_at)
            return real_play(tid)

        rig.playback.play_track = play
        run_timed(rig, 700)
        assert len(starts) >= 3
        # 200 s tracks: each next track starts in the last 2.5 s, never late.
        assert all(197.5 <= s <= 200.0 for s in starts), starts
        assert not [r for r in caplog.records if "Playback stopped" in r.getMessage()]

    def test_no_retry_storm_during_an_outage(self, rig):
        run(rig, 190)
        assert rig.engine.get_snapshot().next_pick
        rig.playback.poll_ok = False
        rig.playback.play_ok = False
        ticks, end = 0, rig.clock.now + 60
        while rig.clock.now < end:
            rig.clock.advance(rig.engine._seconds_until_next_tick())
            rig.engine.tick()
            ticks += 1
        assert ticks <= 15

    def test_database_blip_right_after_a_play_does_not_restart_the_track(self, rig):
        run(rig, 190)
        assert rig.engine.get_snapshot().next_pick is not None
        real, calls = rig.db.get_track, {"n": 0}

        def flaky(tid):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("pool exhausted")
            return real(tid)

        rig.db.get_track = flaky
        run(rig, 30)
        assert len(rig.playback.plays) == 1

    def test_failed_skip_does_not_lose_a_queued_action(self, rig):
        rig.engine.enqueue_action(lambda s: s.model_copy(update={"hop_multiplier": 99.0}))
        rig.playback.play_ok = False
        assert rig.engine.skip() is None
        rig.playback.play_ok = True
        run(rig, 10)
        assert rig.engine.get_snapshot().hop_multiplier == 99.0

    def test_queueing_the_current_track_does_not_loop_it_forever(self, rig):
        run(rig, 20)
        rig.engine.enqueue_action(lambda s: s.model_copy(update={"next_pick": "t0"}))
        run(rig, 1500)
        assert set(rig.playback.plays) != {"t0"}

    def test_skip_recovers_when_spotify_accepts_the_play_but_nothing_starts(self, rig):
        """User paused, the session vanished, then Skip: device never comes up."""
        run(rig, 20)
        rig.playback.pause()
        run(rig, 10)
        rig.playback.drop_session()
        run(rig, 30)
        accepted = []
        rig.playback.play_track = lambda tid: (accepted.append(tid) or True)
        assert rig.engine.skip() is not None
        run(rig, 300)
        assert len(accepted) >= 2

    def test_failed_play_request_leaves_a_paused_dj_paused(self, rig):
        """Not 'active' with a pick pending and nothing ever playing."""
        rig.engine.update_param("dj_active", False)
        rig.playback.pause()
        run(rig, 10)
        rig.playback.drop_session()
        run(rig, 30)
        rig.playback.play_ok = False
        assert not rig.engine.play("t20")
        state = rig.engine.get_snapshot()
        assert not state.dj_active and state.next_pick is None
        # The same request works once the device is back, and music continues.
        rig.playback.play_ok = True
        assert rig.engine.play("t20")
        run(rig, 400)
        assert len(rig.playback.plays) >= 2

    def test_failed_play_of_the_current_track_is_reported(self, rig):
        rig.engine.update_param("dj_active", False)
        rig.playback.pause()
        run(rig, 10)
        rig.playback.play_ok = False
        assert not rig.engine.play("t0")

    def test_failed_map_click_leaves_a_paused_dj_paused(self, rig):
        rig.engine.update_param("dj_active", False)
        rig.playback.pause()
        run(rig, 10)
        rig.playback.drop_session()
        rig.playback.play_ok = False
        engine_module.OVERRIDE_PATH.write_text("t15")
        run(rig, 10)
        state = rig.engine.get_snapshot()
        assert not state.dj_active and state.next_pick is None

    def test_pause_arriving_mid_tick_beats_the_automatic_play(self, rig):
        run(rig, 195)
        assert rig.engine.get_snapshot().next_pick

        def user_pauses():
            rig.engine.update_param("dj_active", False)
            rig.playback.pause()
            rig.playback.on_poll = None

        rig.clock.advance(3.5)
        rig.playback.on_poll = user_pauses
        rig.engine.tick()
        assert rig.playback.plays == []
        assert not rig.engine.get_snapshot().dj_active

    def test_small_mood_set_is_cycled_not_abandoned(self, rig):
        mood = frozenset({"t1", "t2", "t3"})
        rig.engine._mood_mask = mood
        rig.engine.update_param("mood", MoodState(descriptors=("x",)))
        run(rig, 3000)
        plays = rig.playback.plays
        assert len(plays) >= 10
        assert all(p in mood for p in plays[1:]), plays
        assert no_immediate_repeats(plays)


def fresh_engine(monkeypatch, tmp_path):
    clock = FakeClock()
    monkeypatch.setattr(engine_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(engine_module, "OVERRIDE_PATH", tmp_path / "dj_override.txt")
    playback = FakePlayback(clock)
    engine = Engine(FakeDB(), playback, FakeBroadcast(), FakeUDP())
    return SimpleNamespace(engine=engine, playback=playback, clock=clock)


class TestQueueAhead:
    """The next pick goes into Spotify's queue shortly before the end and
    Spotify changes track by itself."""

    def _count_direct_plays(self, rig) -> list:
        direct, real_play = [], rig.playback.play_track

        def play(tid):
            direct.append(tid)
            return real_play(tid)

        rig.playback.play_track = play
        return direct

    def test_spotify_changes_track_by_itself(self, rig, caplog):
        import logging
        caplog.set_level(logging.INFO)
        direct = self._count_direct_plays(rig)
        run(rig, 1000)
        assert len(rig.playback.plays) >= 4
        assert direct == []                                   # never started by us
        assert rig.playback.queued == rig.playback.plays      # each queued exactly once
        state = rig.engine.get_snapshot()
        assert state.history == ("t0", *rig.playback.plays)
        assert rig.playback.queue == [] or state.queued_pick == rig.playback.queue[0]
        assert "QUEUED →" in caplog.text

    def test_pick_is_queued_late_not_at_the_start_of_the_track(self, rig):
        run(rig, 170)                  # 30 s of a 200 s track left
        assert rig.playback.queued == []
        run(rig, 20)
        assert len(rig.playback.queued) == 1

    def test_device_that_ignores_the_queue_gets_direct_starts(self, rig, caplog):
        import logging
        caplog.set_level(logging.INFO)
        rig.playback.advance_ok = False
        run(rig, 230)                  # the track ended; nothing followed by itself
        state = rig.engine.get_snapshot()
        assert len(state.history) == 2 and rig.playback.is_playing
        assert state.queue_ahead is False and rig.playback.queue == []
        assert "did not move on to the queued track" in caplog.text
        run(rig, 600)
        assert len(rig.engine.get_snapshot().history) >= 4
        assert len(rig.playback.queued) == 1                 # never tried again

    def test_skip_with_a_queued_pick_plays_it_once(self, rig):
        run(rig, 190)
        pick = rig.engine.get_snapshot().queued_pick
        assert pick is not None
        assert rig.engine.skip() == pick
        state = rig.engine.get_snapshot()
        assert state.history == ("t0", pick) and state.queued_pick is None
        assert rig.playback.queue == []                      # it will not play again
        run(rig, 230)
        assert rig.engine.get_snapshot().history[:2] == ("t0", pick)
        assert rig.engine.get_snapshot().history[2] != pick

    def test_new_set_with_a_queued_pick_takes_it_out_of_the_queue(self, rig):
        run(rig, 190)
        assert rig.engine.get_snapshot().queued_pick is not None
        started = rig.engine.new_set()
        state = rig.engine.get_snapshot()
        assert started is not None and state.history[-1] == started
        assert state.queued_pick is None and rig.playback.queue == []

    def test_manual_change_with_a_queued_pick_is_followed_by_that_pick(self, rig):
        run(rig, 190)
        pick = rig.engine.get_snapshot().queued_pick
        rig.playback.play_track("t20")       # the user puts something on in Spotify
        run(rig, 10)
        state = rig.engine.get_snapshot()
        assert state.history[-1] == "t20" and state.next_pick == pick
        run(rig, 200)                        # the user's track ends: our pick follows
        assert rig.engine.get_snapshot().history[:3] == ("t0", "t20", pick)
        assert rig.playback.queued.count(pick) == 1

    def test_queue_refused_falls_back_to_a_direct_start(self, rig):
        rig.playback.queue_ok = False
        run(rig, 420)
        assert len(rig.playback.plays) >= 2 and rig.playback.queued == []

    def test_queued_track_that_starts_while_the_dj_is_paused_is_still_recorded(self, rig):
        run(rig, 190)
        pick = rig.engine.get_snapshot().queued_pick
        rig.engine.update_param("dj_active", False)
        run(rig, 20)
        state = rig.engine.get_snapshot()
        assert state.history[-1] == pick and state.queued_pick is None


class TestSeeding:
    def _seed(self, rig, *args, **kwargs):
        rig.engine._publish(rig.engine._seed(rig.engine.get_snapshot(), *args, **kwargs))
        return rig.engine.get_snapshot()

    def test_explicit_seed_is_played(self, monkeypatch, tmp_path):
        rig = fresh_engine(monkeypatch, tmp_path)
        rig.playback.play_track("t3")
        rig.playback.plays.clear()
        state = self._seed(rig, "t12")
        assert rig.playback.plays == ["t12"]
        assert state.history == ("t12",)

    def test_seed_already_playing_is_not_restarted(self, monkeypatch, tmp_path):
        rig = fresh_engine(monkeypatch, tmp_path)
        rig.playback.play_track("t12")
        rig.playback.plays.clear()
        state = self._seed(rig, "t12")
        assert rig.playback.plays == [] and state.history == ("t12",)

    def test_seed_that_cannot_start_falls_back_to_what_is_playing(self, monkeypatch, tmp_path):
        rig = fresh_engine(monkeypatch, tmp_path)
        rig.playback.play_track("t3")
        rig.playback.play_ok = False
        state = self._seed(rig, "t12")
        assert state.history == ("t3",)

    def test_server_start_with_spotify_paused_starts_nothing(self, monkeypatch, tmp_path):
        rig = fresh_engine(monkeypatch, tmp_path)
        rig.playback.play_track("t3")
        rig.clock.advance(30)
        rig.playback.pause()
        rig.playback.plays.clear()
        state = self._seed(rig, None, autoplay=False)
        assert rig.playback.plays == []
        assert state.history == ("t3",) and not state.dj_active
        run(rig, 60)
        assert rig.playback.plays == []
        # Resume carries on from there and the DJ keeps going afterwards.
        rig.playback.resume()
        rig.engine.activate(resumed=True)
        run(rig, 400)
        assert len(rig.playback.plays) >= 1

    def test_server_start_with_nothing_playing_waits(self, monkeypatch, tmp_path):
        rig = fresh_engine(monkeypatch, tmp_path)
        state = self._seed(rig, None, autoplay=False)
        assert rig.playback.plays == [] and state.history == ()
        run(rig, 30)
        rig.playback.play_track("t5")          # the user starts something
        rig.playback.plays.clear()
        run(rig, 400)
        assert rig.engine.get_snapshot().history[0] == "t5"
        assert len(rig.playback.plays) >= 1

    def test_pressing_start_with_nothing_playing_starts_music(self, monkeypatch, tmp_path):
        rig = fresh_engine(monkeypatch, tmp_path)
        state = self._seed(rig, None)
        assert len(rig.playback.plays) == 1 and len(state.history) == 1


class TestOrbitTransit:
    def _orbit(self, rig, a="t2", b="t27"):
        from albart.core.state import OrbitAnchorState, OrbitState
        orbit = OrbitState(anchors=(
            OrbitAnchorState(description="A", track_id=a),
            OrbitAnchorState(description="B", track_id=b),
        ), dwell_start_mono=rig.clock.now - 10_000)     # dwell already over
        rig.engine.update_param("orbit", orbit)

    def test_transit_length_follows_the_real_distance(self, rig):
        from albart.core.orbit_logic import compute_transit_steps
        self._orbit(rig)                                 # t0 → t27: far
        run(rig, 10)
        orbit = rig.engine.get_snapshot().orbit
        assert orbit.phase.value == "transit"
        assert orbit.transit_total == compute_transit_steps(27.0) == 10
        assert orbit.transit_remaining == 9

    def test_short_transit_gets_few_steps(self, rig):
        self._orbit(rig, a="t5", b="t1")                 # t0 → t1 on a compressed scale
        rig.db.compute_initial_transit_distance = lambda a, b: 0.3
        run(rig, 10)
        orbit = rig.engine.get_snapshot().orbit
        assert orbit.transit_total == 1 and orbit.arrived

    def test_transition_setting_scales_the_transit(self, rig):
        """Same distance, different settings: abrupt is one track, the
        default about one per unit, gradual as many as the cap allows."""
        rig.db.compute_initial_transit_distance = lambda a, b: 4.0   # a typical distance
        for setting, tracks in ((0.0, 1), (1.0, 4), (3.0, 10)):
            rig.engine.update_param("transit_steps_per_unit", setting)
            self._orbit(rig)
            rig.engine.update_param("next_pick", None)
            run(rig, 10)
            assert rig.engine.get_snapshot().orbit.transit_total == tracks, setting

    def test_abrupt_transit_goes_straight_to_the_anchor(self, rig):
        rig.engine.update_param("transit_steps_per_unit", 0.0)
        self._orbit(rig)                                 # t0 → t27: far
        run(rig, 10)
        orbit = rig.engine.get_snapshot().orbit
        assert orbit.transit_total == 1 and orbit.arrived

    def test_set_length_decides_when_the_dwell_ends(self, rig):
        from albart.core.state import OrbitAnchorState, OrbitState
        rig.engine.update_param("hop_interval_seconds", 60.0)
        rig.engine.update_param("orbit", OrbitState(anchors=(
            OrbitAnchorState(description="A", track_id="t2"),
            OrbitAnchorState(description="B", track_id="t27"),
        ), dwell_start_mono=rig.clock.now))
        run(rig, 50)
        assert rig.engine.get_snapshot().orbit.phase.value == "dwell"
        rig.clock.advance(15)                            # the minute is up
        rig.engine.update_param("next_pick", None)       # (a pick made while dwelling)
        run(rig, 5)
        assert rig.engine.get_snapshot().orbit.phase.value == "transit"

    def test_search_that_finds_nothing_does_not_burn_transit_steps(self, rig):
        self._orbit(rig)
        real = rig.db.find_neighbors_25d
        rig.db.find_neighbors_25d = lambda *a, **k: []
        run(rig, 60)                                     # twelve failed attempts
        state = rig.engine.get_snapshot()
        assert state.next_pick is None
        assert state.orbit.phase.value == "dwell"        # transit not even begun
        rig.db.find_neighbors_25d = real
        run(rig, 10)
        orbit = rig.engine.get_snapshot().orbit
        assert orbit.phase.value == "transit" and orbit.transit_remaining == orbit.transit_total - 1

    def test_whole_transit_plays_one_track_per_step(self, rig):
        self._orbit(rig)
        run(rig, 2300)                                   # 11 tracks of 200 s
        state = rig.engine.get_snapshot()
        labels = [label for _, label in state.set_starts]
        assert labels.count("ORBIT TRANSIT") == 1 and labels.count("ORBIT DWELL") == 1
        assert state.orbit.phase.value == "dwell" and state.orbit.current_index == 1


class TestRequestsRunOnThePollLoop:
    def test_skip_from_another_thread_is_executed_by_the_loop_thread(self, rig):
        import threading
        writers = []
        real_publish = rig.engine._publish

        def publish(state):
            writers.append(threading.current_thread().name)
            real_publish(state)

        rig.engine._publish = publish
        loop = threading.Thread(target=rig.engine.run, name="dj-loop", daemon=True)
        loop.start()
        try:
            for _ in range(200):                      # wait for the loop to be up
                if rig.engine._loop_thread is loop:
                    break
                threading.Event().wait(0.01)
            writers.clear()
            started = rig.engine.skip()               # called from this (test) thread
            assert started is not None
            assert rig.playback.plays[-1] == started
            assert rig.engine.get_snapshot().history[-1] == started
            assert writers and set(writers) == {"dj-loop"}
            assert rig.engine.new_set() is not None
            assert rig.engine.play("t20")
            assert set(writers) == {"dj-loop"}
        finally:
            rig.engine.request_stop()
            loop.join(timeout=5)
        assert not loop.is_alive()

    def test_skip_plays_the_pending_pick_without_spending_another_orbit_step(self, rig):
        from albart.core.state import OrbitAnchorState, OrbitState
        rig.engine.update_param("orbit", OrbitState(anchors=(
            OrbitAnchorState(description="A", track_id="t2"),
            OrbitAnchorState(description="B", track_id="t27"),
        ), dwell_start_mono=rig.clock.now - 10_000))
        run(rig, 10)
        state = rig.engine.get_snapshot()
        pick, remaining = state.next_pick, state.orbit.transit_remaining
        assert pick is not None
        assert rig.engine.skip() == pick
        assert rig.engine.get_snapshot().orbit.transit_remaining == remaining

    def test_new_set_while_dwelling_leaves_for_the_next_anchor(self, rig):
        from albart.core.state import OrbitAnchorState, OrbitState
        rig.engine.update_param("orbit", OrbitState(anchors=(
            OrbitAnchorState(description="A", track_id="t2"),
            OrbitAnchorState(description="B", track_id="t27"),
        ), dwell_start_mono=rig.clock.now))
        run(rig, 10)
        assert rig.engine.get_snapshot().orbit.phase.value == "dwell"
        assert rig.engine.new_set() is not None
        state = rig.engine.get_snapshot()
        assert state.orbit.phase.value == "transit" and state.orbit.current_index == 1
        assert state.set_starts[-1][1] == "ORBIT TRANSIT"

    def test_new_set_in_transit_arrives_at_the_anchor_ahead(self, rig):
        from albart.core.state import OrbitAnchorState, OrbitState
        rig.engine.update_param("orbit", OrbitState(anchors=(
            OrbitAnchorState(description="A", track_id="t2"),
            OrbitAnchorState(description="B", track_id="t27"),
        ), dwell_start_mono=rig.clock.now - 10_000))
        run(rig, 300)                                 # into the transit
        assert rig.engine.get_snapshot().orbit.phase.value == "transit"
        assert rig.engine.new_set() is not None
        state = rig.engine.get_snapshot()
        assert state.orbit.phase.value == "dwell" and state.orbit.current_index == 1

    def test_new_set_without_orbit_is_a_labelled_set_change(self, rig):
        run(rig, 250)                                 # two tracks of history
        assert rig.engine.new_set() is not None
        state = rig.engine.get_snapshot()
        assert state.set_starts[-1] == (state.history[-1], "NEW SET")

    def test_skip_copes_with_a_small_mood_set_like_the_poll_loop_does(self, rig):
        rig.engine._mood_mask = frozenset({"t1", "t2", "t3"})
        rig.engine.update_param("mood", MoodState(descriptors=("x",)))
        plays = [rig.engine.skip() for _ in range(8)]
        assert None not in plays
        assert all(p in {"t1", "t2", "t3"} for p in plays[1:])

    def test_failed_skip_keeps_the_pending_pick(self, rig):
        run(rig, 190)
        pick = rig.engine.get_snapshot().next_pick
        assert pick is not None
        rig.playback.play_ok = False
        assert rig.engine.skip() is None
        assert rig.engine.get_snapshot().next_pick == pick
        rig.playback.play_ok = True
        run(rig, 30)
        assert set(rig.playback.plays) == {pick}
        assert rig.engine.get_snapshot().history[-1] == pick

    def test_requests_on_a_stopped_engine_return_at_once(self, rig):
        rig.engine.request_stop()
        assert rig.engine.skip() is None
        assert rig.engine._requests == []


class TestRelinkedTrackAtStartup:
    """Spotify is playing another release ("Y") of the library's t7."""

    def _rig(self, monkeypatch, tmp_path):
        from albart.effects import ingest
        rig = fresh_engine(monkeypatch, tmp_path)
        rig.playback.sp = object()
        rig.aliases = {}
        rig.playback.add_alias = lambda reported, library: rig.aliases.update({reported: library})
        monkeypatch.setattr(ingest, "find_library_twin",
                            lambda tid, sp, db, item=None: "t7" if tid == "Y" else None)
        rig.playback.play_track("Y")
        rig.playback.plays.clear()
        return rig

    def test_start_navigates_from_the_library_track_at_once(self, monkeypatch, tmp_path):
        rig = self._rig(monkeypatch, tmp_path)
        rig.engine._publish(rig.engine._seed(rig.engine.get_snapshot(), None, autoplay=False))
        state = rig.engine.get_snapshot()
        assert state.history == ("t7",) and rig.aliases == {"Y": "t7"}
        assert state.ingesting_tracks == frozenset()
        # An immediate skip is a neighbour of t7, not a random track.
        started = rig.engine.skip()
        assert started is not None and abs(int(started[1:]) - 7) <= 5

    def test_alias_found_by_the_ingest_worker_fixes_the_position(self, monkeypatch, tmp_path):
        from albart.effects.ingest import IngestResult
        from concurrent.futures import Future
        rig = self._rig(monkeypatch, tmp_path)
        state = rig.engine.get_snapshot().model_copy(update={
            "history": ("t3", "Y"), "played": frozenset({"t3", "Y"}),
            "ingesting_tracks": frozenset({"Y"}),
        })
        done = Future()
        done.set_result(IngestResult(True, alias_of="t7"))
        rig.engine._ingestion_futures["Y"] = done
        state = rig.engine._check_ingestion_completions(state)
        assert state.history == ("t3", "t7") and state.played == frozenset({"t3", "t7"})
        assert rig.aliases == {"Y": "t7"} and state.ingesting_tracks == frozenset()


    def test_live_capture_ingests_from_the_polled_track_object(self, rig):
        """No per-track Spotify lookup: those are rate-limited for hours."""
        import concurrent.futures
        seen = {}
        rig.playback.sp = object()
        rig.playback.get_track_item = lambda tid: {"id": tid, "name": "From the poll"}

        def ingest(track_id, sp, item=None):
            seen[track_id] = item
            return False

        class Inline:
            def submit(self, fn, *args):
                future = concurrent.futures.Future()
                future.set_result(fn(*args))
                return future

        rig.engine._ingest_worker = ingest
        rig.engine._ingestion_executor = Inline()
        rig.engine._start_ingestion(rig.engine.get_snapshot(), "unknown-track")
        assert seen == {"unknown-track": {"id": "unknown-track", "name": "From the poll"}}


class TestLibraryCatchup:
    def test_runs_on_its_own_thread_and_updates_the_library_size(self, rig, monkeypatch):
        import threading
        from albart.effects.ingest import IngestResult
        from albart.pipeline import spotify as history
        monkeypatch.setattr(history, "fetch_history_tracks", lambda sp, should_stop=None: {
            "t1": {"id": "t1"}, "brand-new": {"id": "brand-new", "name": "N"},
            "other-release": {"id": "other-release"}})
        items = {}
        rig.db.get_known_track_ids = lambda: set(rig.db.tracks)
        threads = []

        def ingest(track_id, sp, item=None):
            threads.append(threading.current_thread().name)
            items[track_id] = item
            if track_id == "brand-new":
                rig.db.tracks["brand-new"] = 99.0
                return IngestResult(True)
            return IngestResult(True, alias_of="t2")

        rig.engine._ingest_worker = ingest
        assert rig.engine.start_library_catchup(object())
        rig.engine._catchup_thread.join(timeout=5)
        status = rig.engine.get_catchup_status()
        assert status == {"state": "finished", "new": 2, "done": 2, "added": 1,
                          "already_had": 1, "failed": 0}
        assert set(threads) == {"LibraryCatchup"}
        assert items["brand-new"] == {"id": "brand-new", "name": "N"}   # no per-track lookup
        run(rig, 5)                                    # the poll loop applies the new size
        assert rig.engine.get_snapshot().total_tracks == 31
