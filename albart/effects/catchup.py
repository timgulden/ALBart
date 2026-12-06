"""Catch the library up with what was listened to while the DJ was off.

The DJ is often not running for weeks while Spotify is used elsewhere.
At startup this reads the listening history Spotify exposes (recent plays
and the top-track rankings), and ingests every track the library does not
have yet — in the background, one track at a time.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

logger = logging.getLogger(__name__)


def new_track_ids(history_ids: list[str], known_ids: set[str]) -> list[str]:
    """History tracks the library has no row for, in history order."""
    return [tid for tid in history_ids if tid not in known_ids]


def run_catchup(
    fetch_history: Callable[[], list[str]],
    known_ids: Callable[[], set[str]],
    ingest_one: Callable[[str], object],
    should_stop: Callable[[], bool],
    report: Callable[[dict], None],
) -> dict:
    """Fetch the history, ingest what is new, report progress as it goes.

    ``ingest_one`` returns a truthy result on success; a result with an
    ``alias_of`` attribute means the library already had the recording
    under another ID.  Never raises: a failure ends the catch-up with
    ``state == "failed"`` and playback is not involved at all.
    """
    status = {"state": "reading", "new": 0, "done": 0, "added": 0,
              "already_had": 0, "failed": 0}
    report(dict(status))
    try:
        history = fetch_history()
        todo = new_track_ids(history, known_ids())
        status.update(state="ingesting", new=len(todo))
        report(dict(status))
        logger.info("Library catch-up: %d tracks in the listening history, %d new",
                    len(history), len(todo))
        for track_id in todo:
            if should_stop():
                status["state"] = "stopped"
                break
            try:
                result = ingest_one(track_id)
            except Exception as e:
                logger.warning("Catch-up: ingest of %s failed: %s", track_id, e)
                result = None
            if getattr(result, "alias_of", None):
                status["already_had"] += 1
            elif result:
                status["added"] += 1
            else:
                status["failed"] += 1
            status["done"] += 1
            report(dict(status))
            if status["done"] % 25 == 0:
                logger.info("Library catch-up: %d of %d done", status["done"], status["new"])
        else:
            status["state"] = "finished"
    except Exception:
        logger.exception("Library catch-up failed")
        status["state"] = "failed"
    report(dict(status))
    logger.info(
        "Library catch-up %s: %d new, %d added, %d already in the library under "
        "another ID, %d could not be ingested (no preview or error)",
        status["state"], status["new"], status["added"], status["already_had"],
        status["failed"])
    return status
