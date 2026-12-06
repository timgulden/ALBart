"""Decide when two Spotify tracks are the same recording.

Spotify carries many releases of one recording under different track IDs:
the album cut, the single, the remaster, the compilation copy.  The
library should hold a recording once.  ``recording_key`` reduces a title
and artist to a key that is equal for those releases and different for
versions that really are another performance or mix.

Dropped (same recording): remaster / remastered (with or without a year),
mono / stereo, single / album / original version, radio or single edit,
"2009 mix", deluxe / expanded / anniversary edition, bonus track,
explicit / clean, "from <film>", and "feat. X" / "with X" credits (the
artist field already has them).

Kept (a different thing to hear): live, demo, acoustic, remix,
instrumental, takes, sessions, alternate versions, re-recordings such as
"Taylor's Version", movements and parts.

Artists are compared as a set, in full: the same piece by a different
performer (classical, covers) is a different recording.
"""

from __future__ import annotations

import re
import unicodedata

_YEAR = r"(?:19|20)\d\d"
_SAME_RECORDING = re.compile(
    r"""^(?:
        (?:{y}\s+)?(?:digital(?:ly)?\s+)?re-?master(?:ed)?(?:\s+version)?(?:\s+{y})?
      | {y}\s+(?:stereo\s+|mono\s+)?mix
      | (?:mono|stereo)(?:\s+(?:version|mix|single))?
      | (?:single|album|original|lp|45)\s+(?:version|mix|edit)
      | original
      | (?:radio|single)\s+edit
      | (?:super\s+)?deluxe(?:\s+(?:edition|version))?
      | (?:expanded|special|legacy|collector'?s)\s+edition
      | (?:\d+(?:st|nd|rd|th)\s+)?anniversary(?:\s+(?:edition|version))?
      | bonus(?:\s+track)?
      | explicit | clean
      | from\s+.+
      | (?:feat|ft|featuring|with)\.?\s+.+
    )$""".format(y=_YEAR),
    re.VERBOSE,
)


def _plain(text: str) -> str:
    """Lower-case, strip accents and punctuation, collapse spaces."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.casefold().replace("&", " and ")
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def _split_title(title: str) -> tuple[str, list[str]]:
    """Split a title into its base and its qualifiers.

    Qualifiers are bracketed groups and the segments after " - ":
    ``"Song (Live) - 2011 Remaster"`` → ``("Song", ["Live", "2011 Remaster"])``.
    """
    qualifiers = re.findall(r"[\(\[]([^\)\]]*)[\)\]]", title)
    rest = re.sub(r"[\(\[][^\)\]]*[\)\]]", " ", title)
    parts = re.split(r"\s+[-–—]\s+", rest)
    base = parts[0]
    qualifiers.extend(parts[1:])
    return base, [q for q in qualifiers if q.strip()]


def recording_key(title: str, artist: str) -> str:
    """A key equal for releases of the same recording.

    ``artist`` is the library's artist string (names joined by ", ").
    """
    base, qualifiers = _split_title(title or "")
    kept = sorted(
        q for q in (_plain(q) for q in qualifiers)
        if q and not _SAME_RECORDING.match(q)
    )
    base = _plain(base)
    if not base:                         # the whole title was a bracket
        base, kept = _plain(title or ""), []
    artists = sorted(a for a in (_plain(a) for a in (artist or "").split(",")) if a)
    return " / ".join([base, *kept]) + " | " + ", ".join(artists)


def choose_keeper(rows: list[tuple[str, str]]) -> str:
    """Of several library rows for one recording, the ID to keep.

    ``rows`` is ``[(track_id, title), ...]``.  The plainest title wins
    ("Karma Police" over "Karma Police - Remastered"), then the lowest ID,
    so the choice is the same every time it is made.
    """
    return min(rows, key=lambda r: (len(r[1]), r[0]))[0]
