"""ALBart Control Center — FastAPI thin adapter over the Engine.

Every read goes through ``engine.get_snapshot()`` (immutable state).
Every mutation goes through ``engine.update_param()`` or ``engine.enqueue_action()``.
No direct field access, no race conditions by design.

Usage:
    python -m albart.dj_server          # start via the existing entry point
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import atexit
import threading
import time
from typing import Optional

# Configure logging before anything else — uvicorn's reload mode
# overrides the root logger, so we set our loggers explicitly.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
# Ensure our loggers aren't suppressed by uvicorn
for _name in ("albart", "albart.engine", "albart.server", "albart.effects"):
    logging.getLogger(_name).setLevel(logging.INFO)

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from albart.core.mood import clear_mood, parse_mood_descriptors, update_mood
from albart.core.orbit_logic import (
    DWELL_SECONDS_MAX,
    DWELL_SECONDS_MIN,
    TRANSIT_STEPS_PER_UNIT_MAX,
    find_track,
    get_progress,
    normalize_search,
)
from albart.core.state import (
    DJState,
    MoodState,
    OrbitAnchorState,
    OrbitPhase,
    OrbitState,
)
from albart.effects.broadcast import BroadcastClient
from albart.effects.database import DatabaseClient, DatabaseConfig
from albart.effects.spotify import SpotifyClient
from albart.effects.udp_listener import UDPListener
from albart.engine import Engine
from albart.server.models import (
    DescriptorsUpdate,
    MoodThresholdUpdate,
    MoodUpdate,
    OrbitAnchorInfo,
    OrbitDescriptorsUpdate,
    OrbitProgress,
    OrbitRequest,
    ProcessStatus,
    SeekRequest,
    SetDistanceUpdate,
    SetLengthUpdate,
    TransitionUpdate,
    TemperatureUpdate,
    StartRequest,
    StatusResponse,
    SystemStatus,
    TrackInfo,
    VolumeUpdate,
)
from albart.utils import DATA_DIR, load_config

logger = logging.getLogger("albart.server")


def _load_projector():
    """Load parametric UMAP projector if model exists."""
    config = load_config()
    model_path = config.get("umap_25d", {}).get("model_path", "data/umap_25d_model/model.pt")
    full_path = DATA_DIR.parent / model_path
    if full_path.exists():
        from albart.effects.umap_projector import UmapProjector
        return UmapProjector.load(full_path)
    return None


def _get_norm_target() -> float:
    config = load_config()
    return float(config.get("pipeline", {}).get("norm_target", 0.12))

app = FastAPI(title="ALBart DJ", version="2.0")
# The API has no authentication, so only pages served from this machine may
# call it.  With a wildcard, any web page open in a browser here could drive
# the DJ, start processes and spend Anthropic credit.
LOCAL_ORIGIN = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"
_LOCAL_ORIGIN_RE = re.compile(LOCAL_ORIGIN)


@app.middleware("http")
async def _reject_foreign_origins(request: Request, call_next):
    """Refuse requests sent by pages from other sites.

    CORS headers only stop a foreign page from *reading* a response; a
    body-less POST (pause, stop, skip) would still be executed.  Browsers
    always send ``Origin`` on cross-site requests, so check it here.
    Non-browser clients (curl, MapView) send none and are unaffected.
    """
    origin = request.headers.get("origin")
    if origin and not _LOCAL_ORIGIN_RE.match(origin):
        logger.warning("Rejected %s %s from origin %s", request.method, request.url.path, origin)
        return JSONResponse({"error": "Origin not allowed"}, status_code=403)
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=LOCAL_ORIGIN,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global engine state ──────────────────────────────────────────────

_engine: Optional[Engine] = None
_engine_thread: Optional[threading.Thread] = None
_engine_lock = threading.Lock()

_mapview_proc: Optional[subprocess.Popen] = None
_listener_proc: Optional[subprocess.Popen] = None


# ── Helpers ──────────────────────────────────────────────────────────

def _track_info(db: DatabaseClient, tid: str, set_starts: tuple = ()) -> TrackInfo:
    track = db.get_track(tid)
    # Look up set label: set_starts is ((track_id, label), ...)
    label = None
    for start_tid, start_label in set_starts:
        if start_tid == tid:
            label = start_label
            break
    title, artist = (track.title, track.artist) if track else (None, None)
    if track is None and _engine is not None:
        # Not in the library (yet): the engine knows what Spotify called it.
        title, artist = _engine.get_track_display(tid)
    return TrackInfo(
        track_id=tid,
        title=title or "?",
        artist=artist or "?",
        set_start=label,
    )


def _run_engine(engine: Engine, seed: Optional[str], autoplay: bool = True) -> None:
    try:
        engine.run(seed_track_id=seed, autoplay=autoplay)
    except Exception:
        logger.exception("Engine loop ended with an error")


def _prepare_library(db: DatabaseClient) -> None:
    """Make sure every track has its recording key (duplicate detection).
    Additive and idempotent; a failure only weakens duplicate detection."""
    try:
        from albart.core.recording import recording_key
        db.ensure_recording_schema()
        filled = db.fill_recording_keys(recording_key)
        if filled:
            logger.info("Recording keys computed for %d tracks", filled)
    except Exception:
        logger.exception("Could not prepare duplicate detection")


def _start_library_catchup(engine: Engine) -> None:
    """Catch the library up with what was played while the DJ was off.

    Needs a one-time authorization to read the listening history; without
    it this is skipped (playback is unaffected).
    """
    try:
        from albart.pipeline.spotify import get_cached_client
        history_sp = get_cached_client()
        if history_sp is None:
            logger.info(
                "Library catch-up skipped: not authorized to read the listening "
                "history. Run once: python3 tools/spotify_login.py --library")
            return
        engine.start_library_catchup(history_sp)
    except Exception:
        logger.exception("Library catch-up could not be started")


def _engine_alive() -> bool:
    return (
        _engine is not None
        and _engine_thread is not None
        and _engine_thread.is_alive()
    )


# One model ID for every Claude call in the server.
CLAUDE_MODEL = "claude-sonnet-4-6"


def _claude_client():
    """Anthropic client with a bounded wait (the default is 10 minutes
    per attempt), so a stuck request cannot hang a UI action for long."""
    import anthropic
    return anthropic.Anthropic(timeout=60.0, max_retries=1)


# ── Status ───────────────────────────────────────────────────────────

@app.get("/api/status")
def get_status() -> StatusResponse:
    if _engine is None:
        return StatusResponse(
            playing=False, temperature=0.5, set_distance=5.0,
            mood_descriptors=[], mood_threshold=0.35, mood_in_count=0,
            played_count=0, total_tracks=_get_db().get_total_tracks(), history=[],
        )

    state = _engine.get_snapshot()
    db = _engine.db

    current = None
    if state.history:
        current = _track_info(db, state.history[-1], state.set_starts)

    history = [_track_info(db, tid, state.set_starts) for tid in reversed(state.history)]

    # Progress from cached snapshot — only advances while actually playing
    progress_ms = state.playback.progress_ms
    if state.playback.is_playing:
        elapsed = time.monotonic() - state.playback.snapshot_time
        progress_ms = min(
            progress_ms + int(elapsed * 1000),
            state.playback.duration_ms,
        )

    # Orbit
    orbit_anchors: list[OrbitAnchorInfo] = []
    orbit_progress = None
    if state.orbit is not None:
        for i, a in enumerate(state.orbit.anchors):
            track = db.get_track(a.track_id)
            orbit_anchors.append(OrbitAnchorInfo(
                description=a.description,
                track_id=a.track_id,
                title=track.title if track else "?",
                artist=track.artist if track else "?",
                art_url=f"/api/art/{a.track_id}",
                active=(i == state.orbit.current_index),
            ))
        # Transit progress from 25D distance (organic, shows space structure)
        seg_progress = 0.0
        orbit = state.orbit
        if orbit.phase.value == "transit" and orbit.last_played_tid:
            last_emb = db.get_embedding_25d(orbit.last_played_tid)
            target_emb = db.get_embedding_25d(orbit.anchors[orbit.current_index].track_id)
            if last_emb is not None and target_emb is not None and orbit.transit_initial_dist > 1e-8:
                import numpy as np
                dist_remaining = float(np.linalg.norm(
                    target_emb.astype(np.float64) - last_emb.astype(np.float64)
                ))
                seg_progress = max(0.0, min(1.0,
                    1.0 - dist_remaining / orbit.transit_initial_dist
                ))
        prog = get_progress(state.orbit, time.monotonic(), segment_progress=seg_progress,
                            dwell_seconds=state.hop_interval_seconds)
        orbit_progress = OrbitProgress(**prog)

    return StatusResponse(
        playing=_engine_alive(),
        engine_alive=_engine_alive(),
        spotify_playing=(
            state.playback.is_playing and state.playback.current_track_id is not None
        ),
        current_track=current,
        progress_ms=progress_ms,
        duration_ms=state.playback.duration_ms,
        temperature=state.temperature,
        set_distance=state.hop_multiplier,
        set_minutes=state.hop_interval_seconds / 60.0,
        transition=state.transit_steps_per_unit,
        mode=state.mode,
        dj_active=state.dj_active,
        mood_text=state.mood.mood_text,
        mood_descriptors=list(state.mood.descriptors),
        mood_threshold=state.mood.threshold,
        mood_in_count=_engine.get_mood_in_count(),
        played_count=len(state.played),
        total_tracks=state.total_tracks,
        library_catchup=_engine.get_catchup_status(),
        history=history,
        volume=state.playback.volume,
        orbit_active=state.orbit is not None,
        orbit_anchors=orbit_anchors,
        orbit_progress=orbit_progress,
    )


# ── Session control ──────────────────────────────────────────────────

@app.post("/api/start")
def start_session(req: StartRequest) -> dict:
    global _engine, _engine_thread

    with _engine_lock:
        # Build the replacement first: if Spotify or the database cannot be
        # reached, the session that is running keeps running.
        try:
            db = DatabaseClient(config=DatabaseConfig())
            spotify = SpotifyClient.create()
            broadcast = BroadcastClient()
            udp = UDPListener()
        except Exception as e:
            logger.exception("Could not start a new session")
            return {"error": f"Could not start a session: {e}"}

        if _engine is not None:
            _engine.request_stop()
            if _engine_thread is not None:
                _engine_thread.join(timeout=15)
        _prepare_library(db)

        _engine = Engine(
            db=db,
            playback=spotify,
            broadcast=broadcast,
            udp_listener=udp,
            mode=req.mode,
            temperature=max(0.0, min(1.0, req.temperature)),
            hop_multiplier=req.set_distance,
            hop_interval_minutes=_clamp_set_minutes(req.set_minutes),
            transit_steps_per_unit=_clamp_transition(req.transition),
            projector=_load_projector(),
            norm_target=_get_norm_target(),
        )

        # Handle mood
        if req.mood:
            from albart.core.commands import ComputeMoodMaskCommand
            result = update_mood(
                _engine.get_snapshot(),
                mood_text=req.mood,
                descriptors=[],
            )
            _engine.update_param("mood", result.state.mood)

        # Resolve seed
        seed = None
        if req.seed:
            track = db.get_track(req.seed)
            if track:
                seed = req.seed
            else:
                results = db.search_tracks(req.seed, limit=1)
                if results:
                    seed = results[0].track_id
                else:
                    # Fuzzy match (handles "Artist — Title" descriptions)
                    all_tracks = db.get_all_tracks(navigable_only=True)
                    seed = find_track(req.seed, all_tracks, set())

        _engine_thread = threading.Thread(
            target=_run_engine, args=(_engine, seed), daemon=True,
        )
        _engine_thread.start()
        _start_library_catchup(_engine)

    return {"status": "started", "seed": seed}


@app.post("/api/pause")
def pause_session() -> dict:
    """Pause playback and stop the DJ from picking new tracks."""
    if _engine is None:
        return {"error": "No active session"}
    was_playing = _engine.get_snapshot().playback.is_playing
    _engine.update_param("dj_active", False)
    # Spotify rejects a pause when already paused; that is not a failure.
    if not _engine.playback.pause() and was_playing:
        logger.warning("DJ paused, but Spotify did not accept the pause")
        return {"status": "paused", "warning": "Spotify did not pause — it will stop after this track"}
    logger.info("DJ paused")
    return {"status": "paused"}


@app.post("/api/resume")
def resume_session() -> dict:
    """Resume playback and re-activate the DJ."""
    if _engine is None:
        return {"error": "No active session"}
    # Spotify rejects a resume while already playing (e.g. coming back from
    # "Spotify Control"); that is not a failure.
    was_playing = _engine.get_snapshot().playback.is_playing
    resumed = _engine.playback.resume() or was_playing
    # activate() also arms recovery: if nothing is playing (the device
    # slept during the pause), the engine starts a track itself.
    _engine.activate(resumed=resumed)
    if not resumed:
        logger.warning("DJ resumed, but Spotify did not resume — the DJ will start a track")
        return {"status": "resumed", "warning": "Spotify did not resume; the DJ will start the next track when a device is available"}
    logger.info("DJ resumed")
    return {"status": "resumed"}


@app.post("/api/stop")
def stop_session() -> dict:
    """Fully shut down the DJ engine (use Ctrl+C from console instead)."""
    global _engine, _engine_thread
    if _engine is not None:
        _engine.request_stop()
        _engine.playback.pause()
    _engine = None
    _engine_thread = None
    return {"status": "stopped"}


# ── Parameter updates ────────────────────────────────────────────────

@app.put("/api/temperature")
def set_temperature(req: TemperatureUpdate) -> dict:
    if _engine is None:
        return {"error": "No active session"}
    val = max(0.0, min(1.0, req.temperature))
    _engine.update_param("temperature", val)
    return {"temperature": val}


@app.put("/api/mood_threshold")
def set_mood_threshold(req: MoodThresholdUpdate) -> dict:
    if _engine is None:
        return {"error": "No active session"}
    val = max(0.0, min(0.6, req.threshold))
    state = _engine.get_snapshot()
    result = update_mood(state, threshold=val)
    _engine.update_param("mood", result.state.mood)
    # Execute mood mask recomputation
    for cmd in result.commands:
        _engine._execute_mood_mask(cmd)
    return {"threshold": val}


@app.put("/api/set_distance")
def set_set_distance(req: SetDistanceUpdate) -> dict:
    if _engine is None:
        return {"error": "No active session"}
    val = max(1.0, min(20.0, req.set_distance))
    _engine.update_param("hop_multiplier", val)
    return {"set_distance": val}


def _clamp_set_minutes(minutes: float) -> float:
    return max(DWELL_SECONDS_MIN, min(DWELL_SECONDS_MAX, minutes * 60.0)) / 60.0


def _clamp_transition(per_unit: float) -> float:
    return max(0.0, min(TRANSIT_STEPS_PER_UNIT_MAX, per_unit))


@app.put("/api/set_length")
def set_set_length(req: SetLengthUpdate) -> dict:
    """How long a set lasts: the orbit's dwell at an anchor, and without an
    orbit the time between long hops.  Applies to the set in progress."""
    if _engine is None:
        return {"error": "No active session"}
    val = _clamp_set_minutes(req.set_minutes)
    _engine.update_param("hop_interval_seconds", val * 60.0)
    return {"set_minutes": val}


@app.put("/api/transition")
def set_transition(req: TransitionUpdate) -> dict:
    """How gradual an orbit transit is, in tracks per unit of distance
    (0 = abrupt, a single track).  Applies from the next transit."""
    if _engine is None:
        return {"error": "No active session"}
    val = _clamp_transition(req.transition)
    _engine.update_param("transit_steps_per_unit", val)
    return {"transition": val}


@app.put("/api/mode")
def set_mode(req: dict) -> dict:
    """Switch DJ input mode: 'exact' or 'roomear'."""
    if _engine is None:
        return {"error": "No active session"}
    mode = req.get("mode", "exact")
    if mode not in ("exact", "roomear"):
        return {"error": f"Invalid mode: {mode}"}
    _engine.update_param("mode", mode)
    logger.info("Mode switched to: %s", mode)
    return {"mode": mode}


@app.get("/api/mode")
def get_mode() -> dict:
    """Get current DJ input mode and live embedding status."""
    if _engine is None:
        return {"mode": "exact", "live_emb": False, "dj_active": True}
    emb, top1 = _engine._udp.get_latest()
    state = _engine.get_snapshot()
    return {
        "mode": state.mode,
        "dj_active": state.dj_active,
        "live_emb": emb is not None,
        "live_top1": top1,
    }


@app.put("/api/dj_active")
def set_dj_active(req: dict) -> dict:
    """Toggle DJ Control (active) vs Spotify Control (passive)."""
    if _engine is None:
        return {"error": "No active session"}
    value = req.get("dj_active", True)
    if isinstance(value, str):
        value = value.strip().lower() not in ("false", "0", "no", "off", "")
    active = bool(value)
    if active:
        _engine.activate()
    else:
        _engine.update_param("dj_active", False)
    label = "DJ Control" if active else "Spotify Control"
    logger.info("Switched to %s", label)
    return {"dj_active": active}


# ── Mood ─────────────────────────────────────────────────────────────

@app.post("/api/interpret")
def interpret_mood(req: MoodUpdate) -> dict:
    """Map mood text to cluster include/exclude using Claude.

    If clusters.json exists, Claude selects from the actual cluster labels.
    The returned descriptors are the selected labels (prefixed with NOT:
    for exclusions), which the user can review and edit before applying.
    """
    import anthropic
    import json

    clusters_path = DATA_DIR / "clusters.json"

    try:
        client = _claude_client()

        if clusters_path.exists():
            data = json.loads(clusters_path.read_text())
            labels = data["labels"]

            labels_text = "\n".join(f"{i}: {label}" for i, label in enumerate(labels))

            response = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=1024,
                system="You are a JSON API. Return only valid JSON, no commentary.",
                messages=[{
                    "role": "user",
                    "content": (
                        f"Music mood: \"{req.mood}\"\n\n"
                        f"Clusters:\n{labels_text}\n\n"
                        "Which clusters to include and exclude? "
                        "Be selective — only include clusters that clearly fit. "
                        "Exclude clusters that clearly conflict. "
                        "Leave ambiguous clusters out of both lists.\n\n"
                        '{"include": [...], "exclude": [...]}'
                    ),
                }],
            )

            text = response.content[0].text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            result = json.loads(text)

            # Convert to descriptor lines for the UI (user can review/edit)
            lines = []
            for i in result.get("include", []):
                if i < len(labels):
                    lines.append(labels[i])
            for i in result.get("exclude", []):
                if i < len(labels):
                    lines.append(f"NOT: {labels[i]}")

            return {"descriptors": lines, "mood": req.mood}

        else:
            # Fallback: legacy CLAP-style descriptor generation
            response = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=1024,
                messages=[{
                    "role": "user",
                    "content": (
                        "I'm setting up a music DJ that should play tracks matching "
                        "a specific mood. Given this description:\n\n"
                        f'"{req.mood}"\n\n'
                        "Generate exactly 20 short music genre/mood descriptors "
                        "(2-5 words each) that define what kind of music should play. "
                        "Include both positive descriptors (what TO play) and avoid "
                        "descriptors prefixed with 'NOT:' for what to avoid.\n\n"
                        "Return ONLY the list, one per line, no numbering."
                    ),
                }],
            )
            lines = [
                ln.strip() for ln in response.content[0].text.strip().split("\n")
                if ln.strip()
            ]
            return {"descriptors": lines, "mood": req.mood}

    except Exception as e:
        logger.exception("Mood interpretation failed")
        return {"error": str(e)}


@app.put("/api/mood")
def apply_mood(req: DescriptorsUpdate) -> dict:
    """Apply mood filter from edited descriptors."""
    if _engine is None:
        return {"error": "No active session — start the DJ first"}
    try:
        lines = [ln.strip() for ln in req.descriptors if ln.strip()]
        state = _engine.get_snapshot()
        result = update_mood(state, descriptors=lines, mood_text="(edited)")
        _engine.update_param("mood", result.state.mood)
        for cmd in result.commands:
            _engine._execute_mood_mask(cmd)
        return {"status": "mood applied", "descriptors": lines}
    except Exception as e:
        return {"error": str(e)}


# ── Playback control ─────────────────────────────────────────────────

@app.put("/api/seek")
def seek_track(req: SeekRequest) -> dict:
    if _engine is None:
        return {"error": "No active session"}
    _engine.playback.seek(req.position_ms)
    return {"position_ms": req.position_ms}


@app.post("/api/new_set")
def new_set() -> dict:
    """Force a long hop — pick and play immediately."""
    if _engine is None:
        return {"error": "No active session"}
    next_tid = _engine.new_set()
    if next_tid:
        track = _engine.db.get_track(next_tid)
        name = f"{track.title} — {track.artist}" if track else next_tid
        return {"status": "new set", "now_playing": name}
    return {"error": "Could not find a track for the long hop"}


@app.post("/api/skip")
def skip_track() -> dict:
    """Skip to the next track immediately."""
    if _engine is None:
        return {"error": "No active session"}
    next_tid = _engine.skip()
    if next_tid:
        track = _engine.db.get_track(next_tid)
        name = f"{track.title} — {track.artist}" if track else next_tid
        return {"status": "skipped", "now_playing": name}
    return {"error": "Could not find next track"}


@app.post("/api/play/{track_id}")
def play_now(track_id: str) -> dict:
    if _engine is None:
        return {"error": "No active session"}
    if _engine.db.get_embedding_25d(track_id) is None:
        return {"error": "Track is not on the DJ's map yet (no 25D embedding)"}
    if not _engine.play(track_id):
        return {"error": "Spotify could not start the track (no active device?)"}
    track = _engine.db.get_track(track_id)
    name = f"{track.title} — {track.artist}" if track else track_id
    return {"status": "playing", "track": name}


@app.post("/api/queue/{track_id}")
def queue_next(track_id: str) -> dict:
    if _engine is None:
        return {"error": "No active session"}
    if _engine.db.get_embedding_25d(track_id) is None:
        return {"error": "Track is not on the DJ's map yet (no 25D embedding)"}
    if not _engine.get_snapshot().dj_active:
        return {"error": "The DJ is paused — press Resume first, or use Now"}

    def _queue(state: DJState) -> DJState:
        return state.model_copy(update={
            "next_pick": track_id,
            "pending_hop_type": None,
            "last_hop_time": time.monotonic(),
        })

    _engine.enqueue_action(_queue)
    track = _engine.db.get_track(track_id)
    name = f"{track.title} — {track.artist}" if track else track_id
    return {"status": "queued", "track": name}


# ── Search ───────────────────────────────────────────────────────────

_shared_db: Optional[DatabaseClient] = None

def _get_db() -> DatabaseClient:
    """Get a DatabaseClient — from the engine if running, otherwise standalone."""
    global _shared_db
    if _engine is not None:
        return _engine.db
    if _shared_db is None:
        _shared_db = DatabaseClient(config=DatabaseConfig())
    return _shared_db

@app.get("/api/search")
def search_tracks(q: str, limit: int = 10) -> list[TrackInfo]:
    results = _get_db().search_tracks(q, limit=limit)
    return [TrackInfo(track_id=r.track_id, title=r.title, artist=r.artist) for r in results]


# ── Volume ───────────────────────────────────────────────────────────

@app.put("/api/volume")
def set_volume(req: VolumeUpdate) -> dict:
    if _engine is None:
        return {"error": "No active session"}
    _engine.playback.set_volume(req.volume)
    return {"volume": req.volume}


# ── Album art ────────────────────────────────────────────────────────

@app.get("/api/art/{track_id}")
def get_art(track_id: str):
    art_path = DATA_DIR / "art_original" / f"{track_id}.jpg"
    if art_path.exists():
        return FileResponse(art_path, media_type="image/jpeg")
    return {"error": "Art not found"}


# ── Orbit ────────────────────────────────────────────────────────────

@app.post("/api/orbit/interpret")
def interpret_orbit(req: OrbitRequest) -> dict:
    """Send journey description to Claude for anchor suggestions."""
    import anthropic
    from collections import defaultdict

    if _engine is None:
        return {"error": "No active session — start the DJ first"}

    import random

    db = _engine.db
    all_tracks = db.get_all_tracks(navigable_only=True)

    # Sample up to 5000 tracks to keep the LLM context manageable
    # as the library grows. A random 5000 is always enough to find
    # good anchors for any journey description.
    MAX_TRACKS_FOR_LLM = 5000
    if len(all_tracks) > MAX_TRACKS_FOR_LLM:
        all_tracks = random.sample(all_tracks, MAX_TRACKS_FOR_LLM)

    by_artist: dict[str, list[str]] = defaultdict(list)
    for t in all_tracks:
        by_artist[t.get("artist", "Unknown")].append(t.get("title", "?"))

    lib_lines = []
    for artist in sorted(by_artist.keys()):
        lib_lines.append(f"{artist}: {', '.join(by_artist[artist])}")
    library_text = "\n".join(lib_lines)

    try:
        client = _claude_client()
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1024,
            system="You are a JSON API. Return only valid JSON, no commentary.",
            messages=[{
                "role": "user",
                "content": (
                    "I have an AI DJ that navigates my music library through "
                    "audio embedding space. It dwells near anchor tracks for "
                    "~15 minutes (playing genre neighbors), then transits "
                    "between anchors through bridging tracks. It cycles.\n\n"
                    f'Journey: "{req.description}"\n\n'
                    "Pick 4-8 anchor tracks from my library. Rules:\n"
                    "- Choose tracks unmistakably representative of their "
                    "genre/era\n"
                    "- Space anchors across distinct musical territories\n"
                    "- Order so the sequence tells a story (it's a cycle)\n"
                    "- Copy artist and title exactly from the library\n\n"
                    "My library:\n\n"
                    f"{library_text}\n\n"
                    '{"tracks": ["Artist \u2014 Title", ...]}'
                ),
            }],
        )
        import json
        import re
        raw = response.content[0].text.strip()
        fence_match = re.search(r'```(?:json)?\s*\n?(.*?)```', raw, re.DOTALL)
        if fence_match:
            raw = fence_match.group(1).strip()
        json_match = re.search(r'\{.*\}', raw, re.DOTALL)
        if json_match:
            raw = json_match.group(0)
        try:
            data = json.loads(raw)
            lines = [t.strip() for t in data.get("tracks", []) if t.strip()]
        except json.JSONDecodeError:
            lines = []
            for ln in response.content[0].text.strip().split("\n"):
                ln = ln.strip().rstrip(".")
                ln = re.sub(r'^\d+[.)]\s*', '', ln)
                if ("\u2014" in ln or " -- " in ln or " - " in ln) and len(ln) > 5:
                    lines.append(ln)

        if not lines:
            return {"error": "No tracks found in response"}

        # Ask Claude about same-artist runs
        allow_same_artist = False
        anchors_text = ", ".join(lines[:5])
        try:
            artist_resp = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=4,
                system="Answer only Yes or No.",
                messages=[{
                    "role": "user",
                    "content": (
                        f'A DJ orbit will dwell near these anchor tracks:\n'
                        f'{anchors_text}\n\n'
                        f'Journey: "{req.description}"\n\n'
                        "Should the DJ allow playing multiple tracks by the "
                        "same artist in a row when dwelling near an anchor? "
                        "Say Yes if the journey focuses on specific artists "
                        "or deep dives, No if it emphasizes variety."
                    ),
                }],
            )
            allow_same_artist = artist_resp.content[0].text.strip().lower().startswith("yes")
            logger.info("Orbit allow_same_artist: %s", allow_same_artist)
        except Exception:
            pass

        return {
            "descriptions": lines,
            "journey": req.description,
            "allow_same_artist": allow_same_artist,
        }
    except Exception as e:
        logger.exception("Orbit interpretation failed")
        return {"error": str(e)}


@app.put("/api/orbit/apply")
def apply_orbit(req: OrbitDescriptorsUpdate) -> dict:
    """Build orbit from anchor descriptions and activate."""
    if _engine is None:
        return {"error": "No active session — start the DJ first"}

    try:
        db = _engine.db
        descriptions = [d.strip() for d in req.descriptions if d.strip()]
        if not descriptions:
            return {"error": "No anchor descriptions provided"}

        # Match descriptions to tracks using pure logic
        all_tracks = db.get_all_tracks(navigable_only=True)
        used_ids: set[str] = set()
        anchors: list[OrbitAnchorState] = []

        for desc in descriptions:
            tid = find_track(desc, all_tracks, used_ids)
            if tid is None:
                logger.warning("No match for anchor '%s'", desc)
                continue
            used_ids.add(tid)
            anchors.append(OrbitAnchorState(description=desc, track_id=tid))

        if not anchors:
            return {"error": "No anchor tracks matched in the library"}

        orbit = OrbitState(
            anchors=tuple(anchors),
            current_index=0,
            phase=OrbitPhase.DWELL,
            dwell_start_mono=time.monotonic(),
            allow_same_artist=req.allow_same_artist,
        )

        def _apply_orbit(state: DJState) -> DJState:
            return state.model_copy(update={
                "orbit": orbit,
                "pending_hop_type": "ORBIT DWELL",
                "orbit_picked": True,
                "orbit_before_pick": None,
            })

        _engine.enqueue_action(_apply_orbit)

        return {
            "status": "orbit activated",
            "anchors": [a.description for a in anchors],
        }
    except Exception as e:
        logger.error("Orbit apply error: %s", e)
        return {"error": str(e)}


@app.delete("/api/orbit")
def clear_orbit() -> dict:
    if _engine is None:
        return {"error": "No active session"}

    def _clear(state: DJState) -> DJState:
        # Drop the orbit's pending pick and labels with it, so the next
        # ordinary track is not labelled as an orbit step.
        # A track the user queued with "Next" is not the orbit's and stays.
        keep = not state.orbit_picked
        return state.model_copy(update={
            "orbit": None,
            "next_pick": state.next_pick if keep else None,
            "monitored_track": state.monitored_track if keep else None,
            "pending_hop_type": state.pending_hop_type if keep else None,
            "orbit_picked": False,
            "orbit_before_pick": None,
            "last_hop_time": time.monotonic(),
        })

    _engine.enqueue_action(_clear)
    return {"status": "orbit cleared"}


# ── Subprocess management ────────────────────────────────────────────

@app.get("/api/system")
def get_system_status() -> SystemStatus:
    return SystemStatus(
        mapview=ProcessStatus(
            running=_mapview_proc is not None and _mapview_proc.poll() is None,
            pid=_mapview_proc.pid if _mapview_proc and _mapview_proc.poll() is None else None,
        ),
        listener=ProcessStatus(
            running=_listener_proc is not None and _listener_proc.poll() is None,
            pid=_listener_proc.pid if _listener_proc and _listener_proc.poll() is None else None,
        ),
    )


_proc_lock = threading.Lock()


def _stop_proc(proc: Optional[subprocess.Popen]) -> None:
    """Terminate a child process, killing it if it does not exit."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        logger.warning("Process %d ignored terminate — killing it", proc.pid)
        proc.kill()
        proc.wait(timeout=5)


def _stop_children() -> None:
    """Stop MapView and the listener.  Without this they outlive the
    server: an orphaned MapView keeps its window and UDP port and can
    still send map clicks to the next DJ session."""
    global _mapview_proc, _listener_proc
    with _proc_lock:
        for proc in (_mapview_proc, _listener_proc):
            try:
                _stop_proc(proc)
            except Exception as e:
                logger.warning("Could not stop child process: %s", e)
        _mapview_proc = None
        _listener_proc = None


atexit.register(_stop_children)


@app.post("/api/mapview/start")
def start_mapview() -> dict:
    global _mapview_proc
    with _proc_lock:
        if _mapview_proc and _mapview_proc.poll() is None:
            return {"status": "already running", "pid": _mapview_proc.pid}
        _mapview_proc = subprocess.Popen(
            [sys.executable, "-m", "albart.mapview", "--view", "neighborhood"],
        )
        return {"status": "started", "pid": _mapview_proc.pid}


@app.post("/api/mapview/stop")
def stop_mapview() -> dict:
    global _mapview_proc
    with _proc_lock:
        _stop_proc(_mapview_proc)
        _mapview_proc = None
    return {"status": "stopped"}


@app.post("/api/listener/start")
def start_listener() -> dict:
    global _listener_proc
    with _proc_lock:
        if _listener_proc and _listener_proc.poll() is None:
            return {"status": "already running", "pid": _listener_proc.pid}
        _listener_proc = subprocess.Popen(
            [sys.executable, "-m", "albart.listener"],
        )
        return {"status": "started", "pid": _listener_proc.pid}


@app.post("/api/listener/stop")
def stop_listener() -> dict:
    global _listener_proc
    with _proc_lock:
        _stop_proc(_listener_proc)
        _listener_proc = None
    return {"status": "stopped"}


@app.on_event("shutdown")
def _on_shutdown():
    _stop_children()


# ── Auto-start ───────────────────────────────────────────────────────

def auto_start() -> None:
    """Auto-start a DJ session from whatever Spotify is playing."""
    global _engine, _engine_thread
    try:
        db = DatabaseClient(config=DatabaseConfig())
        spotify = SpotifyClient.create()
        broadcast = BroadcastClient()
        udp = UDPListener()

        _prepare_library(db)
        _engine = Engine(
            db=db, playback=spotify, broadcast=broadcast,
            udp_listener=udp, mode="exact", temperature=0.5,
            projector=_load_projector(),
            norm_target=_get_norm_target(),
        )
        # The server coming up is not a request for music: continue from
        # what is playing, but never start a track by itself.
        _engine_thread = threading.Thread(
            target=_run_engine, args=(_engine, None, False), daemon=True,
        )
        _engine_thread.start()
        logger.info("Auto-started DJ session")
        _start_library_catchup(_engine)
    except Exception as e:
        logger.warning("Auto-start failed: %s", e)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="ALBart DJ Server")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--reload", action="store_true",
                        help="Auto-reload on code changes (dev mode)")
    args = parser.parse_args()

    logger.info("Starting ALBart DJ Server on %s:%d", args.host, args.port)

    # Prevent macOS idle sleep
    _caffeinate = None
    if sys.platform == "darwin":
        try:
            _caffeinate = subprocess.Popen(
                ["caffeinate", "-i", "-w", str(os.getpid())],
            )
        except Exception:
            pass

    if args.reload:
        # In reload mode, uvicorn manages the process — auto_start runs
        # after each reload via the startup event below.
        uvicorn.run(
            "albart.server.app:app",
            host=args.host,
            port=args.port,
            log_level="warning",
            reload=True,
            reload_dirs=["albart"],
        )
    else:
        auto_start()
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


@app.on_event("startup")
def _on_startup():
    """Auto-start DJ session when running with --reload."""
    # Only auto-start if no engine is running (first load or after reload)
    if _engine is None:
        auto_start()
