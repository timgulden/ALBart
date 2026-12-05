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

    return (
        (a.get("name") or "").casefold() == (b.get("name") or "").casefold()
        and first_artist(a) == first_artist(b)
        and abs(a.get("duration_ms", 0) - b.get("duration_ms", 0)) <= 2000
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
        sp = spotipy.Spotify(
            auth_manager=SpotifyOAuth(scope=scope),
            retries=0,
        )
        user = sp.current_user()
        logger.info("Spotify: logged in as %s", user["display_name"])
        return SpotifyClient(sp=sp)

    def poll_playback(self) -> PlaybackSnapshot:
        """Single API call to get current playback state."""
        import time
        try:
            pb = self.sp.current_playback()
            if pb and pb.get("item"):
                volume = -1
                if pb.get("device"):
                    volume = pb["device"].get("volume_percent", -1)
                    if pb["device"].get("id"):
                        self._relink["device_id"] = pb["device"]["id"]
                        self._relink["device_name"] = pb["device"].get("name")
                return PlaybackSnapshot(
                    progress_ms=pb.get("progress_ms", 0),
                    duration_ms=pb["item"].get("duration_ms", 0),
                    snapshot_time=time.monotonic(),
                    is_playing=pb.get("is_playing", False),
                    volume=volume,
                    current_track_id=self._canonical_id(pb["item"]),
                )
            # Nothing playing
            return PlaybackSnapshot(
                snapshot_time=time.monotonic(),
                is_playing=pb.get("is_playing", False) if pb else False,
                volume=pb["device"].get("volume_percent", -1) if pb and pb.get("device") else -1,
            )
        except Exception as e:
            logger.warning("Spotify poll error: %s", e)
            import time
            return PlaybackSnapshot(snapshot_time=time.monotonic())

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
        aliases = self._relink["aliases"]
        if reported in aliases:
            return aliases[reported]
        requested = self._relink["requested"]
        if not reported or not requested or reported == requested:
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

