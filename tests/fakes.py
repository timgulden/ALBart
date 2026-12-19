"""In-memory stand-ins for the engine's effects (no database, no Spotify)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from albart.core.state import PlaybackSnapshot


class FakeDB:
    """Tracks laid out on a line in 25D: track ``tN`` sits at x = N."""

    def __init__(self, n_tracks: int = 30):
        self.tracks = {f"t{i}": float(i) for i in range(n_tracks)}
        self.fail = False          # raise on every call (database down)
        self.neighbor_calls = 0

    def _check(self):
        if self.fail:
            raise RuntimeError("database unavailable")

    def _emb(self, x: float) -> np.ndarray:
        v = np.zeros(25, dtype=np.float32)
        v[0] = x
        return v

    def get_total_tracks(self) -> int:
        self._check()
        return len(self.tracks)

    def get_embedding_25d(self, track_id):
        self._check()
        if track_id not in self.tracks:
            return None
        return self._emb(self.tracks[track_id])

    def get_embedding_512(self, track_id):
        self._check()
        return np.zeros(512, dtype=np.float32) if track_id in self.tracks else None

    def get_track(self, track_id):
        self._check()
        if track_id not in self.tracks:
            return None
        return SimpleNamespace(track_id=track_id, title=track_id.upper(), artist=f"artist-{track_id}")

    def get_artists_for_tracks(self, track_ids):
        self._check()
        return {t: f"artist-{t}" for t in track_ids if t in self.tracks}

    def find_neighbors_25d(self, target, k, exclude_ids=frozenset(), mood_ids=None):
        self._check()
        self.neighbor_calls += 1
        x = float(target[0])
        out = [
            (tid, abs(pos - x))
            for tid, pos in self.tracks.items()
            if tid not in exclude_ids and (mood_ids is None or tid in mood_ids)
        ]
        out.sort(key=lambda c: c[1])
        return out[:k]

    def random_track_id(self):
        self._check()
        return next(iter(self.tracks), None)

    def compute_transit_target(self, origin_tid, anchor_tid, fraction):
        self._check()
        if origin_tid not in self.tracks or anchor_tid not in self.tracks:
            return None
        a, b = self.tracks[origin_tid], self.tracks[anchor_tid]
        return self._emb(a + (b - a) * fraction)

    def compute_long_hop_target(self, prev_tid, cur_tid, multiplier, rng):
        self._check()
        if cur_tid not in self.tracks:
            return None
        return self._emb(self.tracks[cur_tid] + multiplier)

    def compute_initial_transit_distance(self, from_tid, to_tid):
        self._check()
        if from_tid not in self.tracks or to_tid not in self.tracks:
            return 1.0
        return abs(self.tracks[from_tid] - self.tracks[to_tid]) or 1.0


class FakeClock:
    """Manually advanced stand-in for ``time.monotonic``."""

    def __init__(self, start: float = 1000.0):
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakePlayback:
    """Scriptable playback that behaves like Spotify: a started track plays
    until it ends, then sits stopped at 0:00."""

    def __init__(self, clock: FakeClock):
        self.clock = clock
        self.started_at = 0.0
        self.plays: list[str] = []
        self.play_ok = True
        self.poll_ok = True
        self.current: str | None = None
        self.is_playing = False
        self.progress_ms = 0
        self.duration_ms = 200_000
        self.on_poll = None        # optional hook called inside poll_playback
        # Spotify's queue: a queued track starts by itself when the current
        # one ends.  ``plays`` lists every track that started, either way.
        self.queue: list[str] = []
        self.queued: list[str] = []          # everything ever queued
        self.queue_ok = True
        self.advance_ok = True               # False: the device ignores its queue
        self.context: str | None = None      # the last track started directly

    def _advance(self) -> None:
        if self.is_playing:
            self.progress_ms = int((self.clock.now - self.started_at) * 1000)
            if self.progress_ms >= self.duration_ms:
                if self.queue and self.advance_ok:
                    # Spotify moves on to the queued track by itself.
                    self.started_at += self.duration_ms / 1000.0
                    self.current = self.queue.pop(0)
                    self.plays.append(self.current)
                    self.progress_ms = int((self.clock.now - self.started_at) * 1000)
                    return
                # Finished with nothing queued: stopped at 0:00 — on the
                # last track that was started directly, as Spotify does.
                self.is_playing = False
                self.progress_ms = 0
                self.current = self.context or self.current

    def poll_playback(self) -> PlaybackSnapshot:
        if self.on_poll:
            self.on_poll()
        now = self.clock.now
        if not self.poll_ok:
            return PlaybackSnapshot(snapshot_time=now, ok=False)
        if self.current is None:
            return PlaybackSnapshot(snapshot_time=now)
        self._advance()
        return PlaybackSnapshot(
            progress_ms=self.progress_ms,
            duration_ms=self.duration_ms,
            snapshot_time=now,
            is_playing=self.is_playing,
            current_track_id=self.current,
        )

    def play_track(self, track_id: str) -> bool:
        if not self.play_ok:
            return False
        self.plays.append(track_id)
        self.current = track_id
        self.context = track_id
        self.is_playing = True
        self.progress_ms = 0
        self.started_at = self.clock.now
        return True

    def queue_track(self, track_id: str) -> bool:
        if not self.queue_ok or self.current is None:
            return False
        self.queue.append(track_id)
        self.queued.append(track_id)
        return True

    def clear_queued(self) -> None:
        """Spotify's "next": moves on to the queued track, if there is one."""
        if self.queue:
            self.current = self.queue.pop(0)
            self.plays.append(self.current)
            self.is_playing = True
            self.progress_ms = 0
            self.started_at = self.clock.now

    def drop_session(self) -> None:
        """The device went away: Spotify reports no playback at all."""
        self.current = None
        self.is_playing = False

    def resume(self) -> bool:
        if not self.play_ok or self.current is None:
            return False
        self.started_at = self.clock.now - self.progress_ms / 1000.0
        self.is_playing = True
        return True

    def pause(self) -> bool:
        self._advance()
        self.is_playing = False
        return True

    def seek(self, position_ms: int) -> bool:
        return True

    def set_volume(self, volume: int) -> bool:
        return True


class FakeBroadcast:
    def __init__(self):
        self.sent: list[str] = []

    def broadcast_track(self, track_id, db):
        self.sent.append(track_id)

    def broadcast_raw(self, emb, track_id, **kwargs):
        self.sent.append(track_id)


class FakeUDP:
    def start(self):
        pass

    def get_latest(self):
        return None, None
