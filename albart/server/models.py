"""Pydantic request/response models for the DJ server API."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


# ── Request models ───────────────────────────────────────────────────

class StartRequest(BaseModel):
    seed: Optional[str] = None
    temperature: float = 0.5
    set_distance: float = 5.0
    mood: Optional[str] = None
    set_minutes: float = 20.0      # set length: orbit dwell / time between long hops
    transition: float = 1.0        # orbit transit: tracks per unit of distance (0 = abrupt)
    mode: str = "exact"


class TemperatureUpdate(BaseModel):
    temperature: float


class SetDistanceUpdate(BaseModel):
    set_distance: float


class SetLengthUpdate(BaseModel):
    set_minutes: float


class TransitionUpdate(BaseModel):
    transition: float


class MoodThresholdUpdate(BaseModel):
    threshold: float


class VolumeUpdate(BaseModel):
    volume: int


class MoodUpdate(BaseModel):
    mood: str


class DescriptorsUpdate(BaseModel):
    descriptors: list[str]


class SeekRequest(BaseModel):
    position_ms: int


class OrbitRequest(BaseModel):
    description: str


class OrbitDescriptorsUpdate(BaseModel):
    descriptions: list[str]
    allow_same_artist: bool = False


# ── Response models ──────────────────────────────────────────────────

class TrackInfo(BaseModel):
    track_id: str
    title: str
    artist: str
    set_start: Optional[str] = None  # "NEW SET", "DWELL", "TRANSIT", or None


class DeviceInfo(BaseModel):
    id: str
    name: str
    type: str
    is_active: bool
    volume: int


class OrbitAnchorInfo(BaseModel):
    description: str
    track_id: str
    title: str
    artist: str
    art_url: str
    active: bool = False


class OrbitProgress(BaseModel):
    phase: str
    current_index: int
    prev_index: int
    segment_progress: float
    completed_segments: list[int] = []
    dwell_elapsed: float = 0
    dwell_duration: float = 0
    transit_remaining: int = 0
    transit_total: int = 0


class StatusResponse(BaseModel):
    playing: bool                  # a DJ session exists and its engine is running
    engine_alive: bool = False     # same as ``playing``; explicit name for the UI
    spotify_playing: bool = False  # Spotify is actually playing right now
    # Progress of the startup library catch-up (None if it has not run):
    # {state, new, done, added, already_had, failed}
    library_catchup: Optional[dict] = None
    current_track: Optional[TrackInfo] = None
    progress_ms: int = 0
    duration_ms: int = 0
    temperature: float
    set_distance: float
    set_minutes: float = 20.0
    transition: float = 1.0
    mode: str = "exact"
    dj_active: bool = True
    mood_text: Optional[str] = None
    mood_descriptors: list[str]
    mood_threshold: float
    mood_in_count: int
    played_count: int
    total_tracks: int
    history: list[TrackInfo]
    volume: int = -1
    orbit_active: bool = False
    orbit_anchors: list[OrbitAnchorInfo] = []
    orbit_progress: Optional[OrbitProgress] = None


class ProcessStatus(BaseModel):
    running: bool
    pid: Optional[int] = None


class SystemStatus(BaseModel):
    mapview: ProcessStatus
    listener: ProcessStatus
