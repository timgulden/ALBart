"""Spotify playback effects — isolated side-effect wrapper around spotipy.

Implements the PlaybackClient and MetadataClient protocols defined in
``albart.effects.playback``.  The engine and server interact with Spotify
exclusively through these interfaces.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import spotipy
from spotipy.oauth2 import SpotifyOAuth

from albart.core.state import PlaybackSnapshot

logger = logging.getLogger(__name__)


def _same_recording(a: dict, b: dict) -> bool:
    """True if two Spotify track objects are the same recording."""
    isrc_a = (a.get("external_ids") or {}).get("isrc")
    isrc_b = (b.get("external_ids") or {}).get("isrc")
    if isrc_a and isrc_b:
        return isrc_a == isrc_b

    def first_artist(t: dict) -> str:
        artists = t.get("artists") or [{}]
        return (artists[0].get("name") or "").casefold()

    name_a = (a.get("name") or "").casefold()
    artist_a = first_artist(a)
    if not name_a or not artist_a:
        return False  # too little metadata to call two tracks the same
    return (
        name_a == (b.get("name") or "").casefold()
        and artist_a == first_artist(b)
        and abs((a.get("duration_ms") or 0) - (b.get("duration_ms") or 0)) <= 2000
    )


@dataclass(frozen=True)
class SpotifyClient:
    """Frozen wrapper around spotipy.Spotify.

    The underlying ``sp`` object is mutable (token refresh), but we
    treat this dataclass as a configuration holder — create once, use
    everywhere.
    """
    sp: spotipy.Spotify = field(repr=False)
    # Track-relinking bookkeeping (see _canonical_id).  The dataclass is
    # frozen, so this is a mutable holder rather than plain attributes.
    _relink: dict = field(
        default_factory=lambda: {
            "requested": None, "aliases": {}, "checked": set(),
            "device_id": None, "device_name": None,
        },
        repr=False, compare=False,
    )

    @staticmethod
    def create(scope: str = "user-read-playback-state,user-modify-playback-state") -> SpotifyClient:
        """Create and verify a SpotifyClient from environment variables."""
        # Explicit timeouts: the token refresh otherwise has none, and a
        # stalled connection would hang the poll loop without an exception.
        sp = spotipy.Spotify(
            auth_manager=SpotifyOAuth(scope=scope, requests_timeout=5),
            retries=0,
            requests_timeout=5,
        )
        user = sp.current_user()
        logger.info("Spotify: logged in as %s", user["display_name"])
        return SpotifyClient(sp=sp)

    def poll_playback(self) -> PlaybackSnapshot:
        """Single API call to get current playback state."""
        import time
        try:
            pb = self.sp.current_playback()
            # Spotify sends explicit nulls (e.g. volume on some devices), so
            # ``.get(key, default)`` is not enough.
            volume = -1
            device = (pb or {}).get("device") or {}
            if device.get("volume_percent") is not None:
                volume = device["volume_percent"]
            if device.get("id"):
                self._relink["device_id"] = device["id"]
                self._relink["device_name"] = device.get("name")
            if pb and pb.get("item"):
                return PlaybackSnapshot(
                    progress_ms=pb.get("progress_ms") or 0,
                    duration_ms=pb["item"].get("duration_ms") or 0,
                    snapshot_time=time.monotonic(),
                    is_playing=bool(pb.get("is_playing")),
                    volume=volume,
                    current_track_id=self._canonical_id(pb["item"]),
                )
            # Nothing playing
            return PlaybackSnapshot(
                snapshot_time=time.monotonic(),
                is_playing=bool(pb.get("is_playing")) if pb else False,
                volume=volume,
            )
        except Exception as e:
            # A failed poll is "no information", not "playback stopped".
            logger.warning("Spotify poll error: %s", e)
            return PlaybackSnapshot(snapshot_time=time.monotonic(), ok=False)

    def _canonical_id(self, item: dict) -> Optional[str]:
        """Map the track ID Spotify reports back to the ID we asked for.

        Spotify may "relink" a requested track to another release of the
        same recording and then report that other ID as now playing, with
        no ``linked_from`` hint.  Left alone, the engine sees a track it
        never picked: it logs a manual change and ingests a duplicate.
        When the reported ID differs from the last one we requested, compare
        the two recordings once (ISRC, else title + artist + duration) and
        remember the alias.
        """
        reported = item.get("id")
        requested = self._relink["requested"]
        if not reported or reported == requested:
            return reported
        aliases = self._relink["aliases"]
        if reported in aliases:
            return aliases[reported]
        if not requested:
            return reported
        pair = (reported, requested)
        if pair in self._relink["checked"]:
            return reported
        try:
            if _same_recording(self.sp.track(reported), self.sp.track(requested)):
                aliases[reported] = requested
                logger.info("Spotify relinked %s → %s; treating as the same track",
                            requested, reported)
        except Exception as e:
            logger.warning("Relink check failed for %s: %s", reported, e)
            return reported  # not cached — retry on the next poll
        self._relink["checked"].add(pair)
        return aliases.get(reported, reported)

    def add_alias(self, reported_id: str, library_id: str) -> None:
        """Report ``reported_id`` as ``library_id`` from now on (another
        release of a recording the library already has)."""
        if reported_id != library_id:
            self._relink["aliases"][reported_id] = library_id

    def play_track(self, track_id: str) -> bool:
        """Start playing a track on the currently active Spotify device.

        The user chooses the device from Spotify.  The one exception: if
        Spotify reports no active device (the session dropped, e.g. when a
        track ended on a receiver), retry on the device we last saw playing.
        """
        uri = f"spotify:track:{track_id}"
        try:
            self._with_device_fallback(
                lambda **kw: self.sp.start_playback(uris=[uri], **kw)
            )
            self._relink["requested"] = track_id
            return True
        except Exception as e:
            logger.warning("Playback failed for %s: %s", track_id, e)
            return False

    def _with_device_fallback(self, call) -> None:
        """Run a playback call; on NO_ACTIVE_DEVICE retry on the last device."""
        try:
            call()
        except spotipy.SpotifyException as e:
            device_id = self._relink["device_id"]
            if "NO_ACTIVE_DEVICE" not in str(e) or not device_id:
                raise
            logger.info("No active Spotify device — retrying on last device: %s",
                        self._relink["device_name"] or device_id)
            call(device_id=device_id)

    def resume(self) -> bool:
        try:
            self._with_device_fallback(lambda **kw: self.sp.start_playback(**kw))
            return True
        except Exception as e:
            logger.warning("Could not resume: %s", e)
            return False

    def pause(self) -> bool:
        try:
            self.sp.pause_playback()
            return True
        except Exception as e:
            logger.warning("Could not pause: %s", e)
            return False

    def seek(self, position_ms: int) -> bool:
        try:
            self.sp.seek_track(max(0, position_ms))
            return True
        except Exception as e:
            logger.warning("Seek failed: %s", e)
            return False

    def set_volume(self, volume: int) -> bool:
        try:
            self.sp.volume(max(0, min(100, volume)))
            return True
        except Exception as e:
            logger.warning("Volume set failed: %s", e)
            return False

    def get_track_metadata(self, track_id: str) -> Optional[tuple[str, str]]:
        """Look up (title, artist) for a Spotify track ID.

        Implements MetadataClient protocol.
        """
        try:
            item = self.sp.track(track_id)
            title = item.get("name")
            artists = item.get("artists", [])
            artist = ", ".join(a["name"] for a in artists) if artists else None
            return (title, artist)
        except Exception:
            return None

