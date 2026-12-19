"""Server endpoint tests against an engine built on fake effects."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import albart.engine as engine_module
import albart.server.app as app_module
from albart.engine import Engine
from tests.fakes import FakeBroadcast, FakeClock, FakeDB, FakePlayback, FakeUDP


@pytest.fixture
def rig(monkeypatch, tmp_path):
    clock = FakeClock()
    fake_time = SimpleNamespace(monotonic=clock.monotonic)
    monkeypatch.setattr(engine_module, "time", fake_time)
    monkeypatch.setattr(app_module, "time", fake_time)
    monkeypatch.setattr(engine_module, "OVERRIDE_PATH", tmp_path / "dj_override.txt")
    db, playback = FakeDB(), FakePlayback(clock)
    engine = Engine(db, playback, FakeBroadcast(), FakeUDP())
    playback.play_track("t0")
    engine._publish(engine._seed(engine.get_snapshot(), "t0"))
    playback.plays.clear()
    alive = SimpleNamespace(is_alive=lambda: True)
    monkeypatch.setattr(app_module, "_engine", engine)
    monkeypatch.setattr(app_module, "_engine_thread", alive)
    client = TestClient(app_module.app)
    return SimpleNamespace(engine=engine, db=db, playback=playback, clock=clock, client=client)


def run(rig, seconds):
    for _ in range(int(seconds / 5)):
        rig.clock.advance(5)
        rig.engine.tick()


def test_status_reports_whether_spotify_is_actually_playing(rig):
    run(rig, 10)
    body = rig.client.get("/api/status").json()
    assert body["playing"] and body["engine_alive"] and body["spotify_playing"]

    rig.client.post("/api/pause")
    run(rig, 10)
    body = rig.client.get("/api/status").json()
    assert body["engine_alive"] and not body["spotify_playing"]
    frozen = body["progress_ms"]
    rig.clock.advance(30)
    assert rig.client.get("/api/status").json()["progress_ms"] == frozen


def test_play_on_paused_dj_reactivates_it(rig):
    rig.client.post("/api/pause")
    body = rig.client.post("/api/play/t12").json()
    assert body["status"] == "playing"
    assert rig.engine.get_snapshot().dj_active
    run(rig, 400)
    assert len(rig.playback.plays) >= 2


def test_play_reports_spotify_failure(rig):
    rig.playback.play_ok = False
    assert "error" in rig.client.post("/api/play/t12").json()


def test_play_unknown_track_is_rejected(rig):
    assert "error" in rig.client.post("/api/play/nope").json()


def test_queue_on_paused_dj_says_so(rig):
    rig.client.post("/api/pause")
    assert "error" in rig.client.post("/api/queue/t12").json()


def test_resume_after_device_sleep_starts_music(rig):
    rig.client.post("/api/pause")
    run(rig, 10)
    rig.playback.drop_session()
    run(rig, 30)
    rig.playback.play_ok = False          # Spotify refuses the resume itself
    body = rig.client.post("/api/resume").json()
    assert "warning" in body
    rig.playback.play_ok = True           # device comes back
    run(rig, 20)
    assert len(rig.playback.plays) == 1


def test_dj_active_toggle_parses_string_false(rig):
    rig.client.put("/api/dj_active", json={"dj_active": "false"})
    assert not rig.engine.get_snapshot().dj_active


def test_clear_orbit_drops_pending_orbit_pick(rig):
    from albart.core.state import OrbitAnchorState, OrbitState
    orbit = OrbitState(anchors=(
        OrbitAnchorState(description="A", track_id="t10"),
        OrbitAnchorState(description="B", track_id="t25"),
    ), dwell_start_mono=rig.clock.now)
    rig.engine.update_param("orbit", orbit)
    run(rig, 10)                           # orbit picks eagerly
    assert rig.engine.get_snapshot().next_pick is not None
    rig.client.delete("/api/orbit")
    run(rig, 5)
    state = rig.engine.get_snapshot()
    assert state.orbit is None and state.pending_hop_type is None and not state.orbit_picked


def test_cors_allows_local_ui_only(rig):
    ok = rig.client.get("/api/status", headers={"Origin": "http://localhost:5173"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = rig.client.get("/api/status", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in bad.headers


def test_foreign_page_cannot_drive_the_dj(rig):
    """CORS alone would still execute a body-less POST from another site."""
    bad = rig.client.post("/api/pause", headers={"Origin": "https://evil.example"})
    assert bad.status_code == 403
    assert rig.engine.get_snapshot().dj_active
    ok = rig.client.post("/api/pause", headers={"Origin": "http://127.0.0.1:5173"})
    assert ok.status_code == 200
    assert not rig.engine.get_snapshot().dj_active
    assert rig.client.post("/api/resume").status_code == 200   # no Origin: curl, MapView


def test_resume_from_spotify_control_gives_no_false_warning(rig):
    """Music is playing; Spotify would reject a resume, which is fine."""
    run(rig, 5)
    rig.client.put("/api/dj_active", json={"dj_active": False})
    rig.playback.play_ok = False
    body = rig.client.post("/api/resume").json()
    assert "warning" not in body
    assert rig.engine.get_snapshot().dj_active


def test_clear_orbit_keeps_a_track_the_user_queued(rig):
    rig.client.post("/api/queue/t12")
    run(rig, 5)
    assert rig.engine.get_snapshot().next_pick == "t12"
    rig.client.delete("/api/orbit")
    run(rig, 5)
    assert rig.engine.get_snapshot().next_pick == "t12"


def test_set_length_and_transition_are_settable_and_reported(rig):
    body = rig.client.get("/api/status").json()
    assert body["set_minutes"] == 20 and body["transition"] == 1.0      # the defaults
    assert rig.client.put("/api/set_length", json={"set_minutes": 45}).json() == {"set_minutes": 45}
    assert rig.client.put("/api/transition", json={"transition": 2.5}).json() == {"transition": 2.5}
    run(rig, 5)
    body = rig.client.get("/api/status").json()
    assert body["set_minutes"] == 45 and body["transition"] == 2.5
    state = rig.engine.get_snapshot()
    assert state.hop_interval_seconds == 45 * 60 and state.transit_steps_per_unit == 2.5


def test_set_length_and_transition_are_kept_within_their_ranges(rig):
    assert rig.client.put("/api/set_length", json={"set_minutes": 0}).json() == {"set_minutes": 1}
    assert rig.client.put("/api/set_length", json={"set_minutes": 500}).json() == {"set_minutes": 60}
    assert rig.client.put("/api/transition", json={"transition": -1}).json() == {"transition": 0}
    assert rig.client.put("/api/transition", json={"transition": 9}).json() == {"transition": 3}
