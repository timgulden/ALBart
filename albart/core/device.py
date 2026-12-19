"""Which player to use when none is active.

Spotify refuses a play when no device is active (after an idle period, or
before anything has played since the app was opened).  The play can still
name a device; this decides which.
"""

from __future__ import annotations

from typing import Optional


def choose_device(
    devices: list[dict],
    remembered_id: Optional[str],
    local_name: Optional[str],
) -> Optional[dict]:
    """The device to start playback on, or None if there is no clear one.

    ``devices`` are Spotify device objects (``id``, ``name``,
    ``is_restricted``).  In order: the device the music was last on; the
    Spotify app on the computer the DJ runs on (the user is sitting at it);
    the only device there is.  With several other devices and none of
    those, guessing could start music in another room: None.
    """
    usable = [d for d in devices if d.get("id") and not d.get("is_restricted")]
    for device in usable:
        if device["id"] == remembered_id:
            return device
    if local_name:
        for device in usable:
            if (device.get("name") or "").casefold() == local_name.casefold():
                return device
    if len(usable) == 1:
        return usable[0]
    return None
