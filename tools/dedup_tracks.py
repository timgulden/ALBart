"""Find and remove near-duplicate tracks from the database.

Compares all track pairs by 512D embedding distance. Tracks within
the threshold are considered duplicates of the same recording (remasters,
reissues, compilation variants).

Usage:
    python3 tools/dedup_tracks.py                 # report only
    python3 tools/dedup_tracks.py --apply          # delete duplicates
    python3 tools/dedup_tracks.py --threshold 0.05 # wider threshold

    # Other releases of one recording (remaster, single, compilation copy;
    # see albart/core/recording.py).  The extra rows become aliases of the
    # row that is kept, so Spotify playing them is still recognised.
    python3 tools/dedup_tracks.py --same-recording           # report only
    python3 tools/dedup_tracks.py --same-recording --apply   # merge
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from albart.core.recording import choose_keeper  # noqa: E402
from albart.effects.database import DatabaseClient, DatabaseConfig  # noqa: E402


def merge_same_recording(db: DatabaseClient, apply: bool) -> None:
    groups = db.find_same_recording_groups()
    if not groups:
        print("No recording is in the library twice.")
        return
    merged = extra = 0
    for rows in groups:
        keep = choose_keeper([(r[0], r[1]) for r in rows])
        kept = next(r for r in rows if r[0] == keep)
        print(f"keep  {kept[2]} — {kept[1]}  [{kept[3]}]  {keep}")
        for tid, title, _artist, album in rows:
            if tid == keep:
                continue
            extra += 1
            print(f"  drop  {title}  [{album}]  {tid}")
            if apply and db.merge_into_alias(tid, keep):
                merged += 1
    print(f"\n{len(groups)} recordings, {extra} extra rows")
    if apply:
        print(f"Merged {merged} rows into aliases. {db.get_total_tracks()} tracks remain.")
    else:
        print("Dry run — no changes made. Use --apply to merge.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Find and remove near-duplicate tracks")
    parser.add_argument("--threshold", type=float, default=0.01,
                        help="L2 distance threshold (default: 0.01)")
    parser.add_argument("--apply", action="store_true",
                        help="Actually delete duplicates (default: report only)")
    parser.add_argument("--same-recording", action="store_true",
                        help="Merge other releases of one recording into aliases")
    args = parser.parse_args()

    db = DatabaseClient(config=DatabaseConfig())
    if args.same_recording:
        merge_same_recording(db, args.apply)
        return
    total = db.get_total_tracks()
    print(f"Library: {total} tracks with embeddings")
    print(f"Threshold: {args.threshold}")
    print()

    dupes = db.find_duplicates(threshold=args.threshold)
    if not dupes:
        print("No duplicates found.")
        return

    # A track may appear in multiple pairs — collect unique drops
    to_drop: dict[str, tuple[str, str, str, float]] = {}  # tid -> (title, artist, kept_by, dist)
    for keep_tid, keep_title, keep_artist, drop_tid, drop_title, drop_artist, dist in dupes:
        if drop_tid not in to_drop:
            to_drop[drop_tid] = (drop_title, drop_artist, f"{keep_title} — {keep_artist}", dist)

    # Report
    print(f"{'─' * 90}")
    print(f"  {'Keep':40s}  {'Drop':40s}  {'L2':>6}")
    print(f"{'─' * 90}")
    for keep_tid, keep_title, keep_artist, drop_tid, drop_title, drop_artist, dist in dupes:
        keep_name = f"{keep_title[:18]} — {keep_artist[:18]}"
        drop_name = f"{drop_title[:18]} — {drop_artist[:18]}"
        print(f"  {keep_name:40s}  {drop_name:40s}  {dist:.4f}")

    print(f"{'─' * 90}")
    print(f"\n{len(dupes)} duplicate pairs found")
    print(f"{len(to_drop)} unique tracks to remove")
    print(f"{total - len(to_drop)} tracks would remain")

    if not args.apply:
        print("\nDry run — no changes made. Use --apply to delete duplicates.")
        return

    # Apply
    drop_ids = list(to_drop.keys())
    deleted = db.delete_tracks(drop_ids)
    remaining = db.get_total_tracks()
    print(f"\nDeleted {deleted} duplicate tracks. {remaining} tracks remain.")


if __name__ == "__main__":
    main()
