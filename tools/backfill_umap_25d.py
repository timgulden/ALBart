#!/usr/bin/env python3
"""Place embedded tracks that have no 25D map position on the map.

A track with a 512D embedding but no ``umap_25d`` is in the library but
invisible to the DJ (it navigates in 25D).  This projects each such track
with the trained parametric UMAP model.  Only fills NULLs; safe to re-run.

    python3 tools/backfill_umap_25d.py            # show what would change
    python3 tools/backfill_umap_25d.py --apply    # write
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from albart.effects.database import DatabaseClient  # noqa: E402
from albart.effects.umap_projector import UmapProjector  # noqa: E402
from albart.utils import load_config  # noqa: E402

logger = logging.getLogger("backfill_umap_25d")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="write the projections")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    model_path = ROOT / load_config().get("umap_25d", {}).get(
        "model_path", "data/umap_25d_model/model.pt")
    if not model_path.exists():
        logger.error("No UMAP model at %s", model_path)
        return 1
    projector = UmapProjector.load(model_path)

    db = DatabaseClient()
    with db._conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT track_id, artist, title, embedding_512 FROM tracks
                   WHERE embedding_512 IS NOT NULL AND umap_25d IS NULL
                   ORDER BY track_id""")
            rows = cur.fetchall()

    if not rows:
        logger.info("Nothing to do: every embedded track has a 25D position.")
        return 0
    for track_id, artist, title, emb in rows:
        logger.info("%s  %s — %s", track_id, artist, title)
        if args.apply:
            db.upsert_umap_25d(track_id, projector.project(np.asarray(emb, dtype=np.float32)))
    logger.info("%d track(s) %s.", len(rows), "placed on the map" if args.apply
                else "would be placed on the map (re-run with --apply)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
