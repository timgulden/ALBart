"""CLI entry point for the ALBart offline pipeline.

Usage:
    python -m albart.pipeline.run_pipeline [--force]

Design note: Deezer preview URLs contain signed tokens that expire within
~90 minutes of generation. The lookup and download steps are therefore merged
into a single pass — each URL is downloaded immediately after being fetched.
"""

from __future__ import annotations

import argparse
import logging

import librosa
import numpy as np
from tqdm import tqdm

from albart.pipeline import database, deezer, downloader, embedder, itunes, preprocess, spotify
from albart.utils import DATA_DIR, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def run(force: bool = False, skip_spotify: bool = False) -> None:
    config = load_config()

    # --- Setup ---
    database.init_db()
    downloader.ensure_dirs()
    preprocess.ensure_dirs()

    if skip_spotify:
        print("Skipping Spotify pull (--skip-spotify).")
    else:
        # --- Spotify pull ---
        print("Authenticating with Spotify...")
        sp = spotify.get_client()
        tracks = spotify.fetch_top_tracks(sp)
        print(f"Fetched {len(tracks)} tracks from Spotify.")

        # --- Upsert into DB (skipping already-OK tracks unless --force) ---
        # One recording, one row: another release of a track the library
        # already has is recorded as an alias, not stored again.
        from albart.core.recording import recording_key
        lib = database.get_db()
        lib.ensure_recording_schema()
        lib.fill_recording_keys(recording_key)
        twins = 0
        for track in tracks:
            existing = database.get_track(track["track_id"])
            if existing and existing["embedding_status"] == "ok" and not force:
                continue
            key = recording_key(track["title"], track["artist"])
            if existing is None:
                twin = lib.get_alias(track["track_id"]) or lib.find_recording(key, track["track_id"])
                if twin:
                    lib.add_alias(track["track_id"], twin)
                    twins += 1
                    continue
            database.upsert_track(track)
            lib.set_recording_key(track["track_id"], key)
        if twins:
            print(f"Skipped {twins} tracks that are other releases of recordings already in the library.")

    # --- Reset errored tracks that have no preview file (stale/expired URLs) ---
    db = database.get_db()
    with db._conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE tracks SET preview_url = NULL "
                "WHERE embedding_status = 'error' AND preview_path IS NULL"
            )

    # --- Lookup + download + preprocess (atomic per track) ---
    needs_work = [
        t for t in database.get_all_tracks()
        if t["preview_path"] is None
        and (force or t["embedding_status"] not in ("ok", "no_preview"))
    ]
    print(f"Looking up and downloading previews for {len(needs_work)} tracks (Deezer → iTunes)...")

    deezer_found = itunes_found = 0

    for row in tqdm(needs_work, desc="Lookup + download"):
        track_id = row["track_id"]

        # --- Look up preview URL ---
        url = deezer.lookup_preview_url(row["title"], row["artist"])
        if url:
            deezer_found += 1
        else:
            url = itunes.lookup_preview_url(row["title"], row["artist"])
            if url:
                itunes_found += 1

        if not url:
            database.update_embedding_status(track_id, "no_preview")
            continue

        # --- Download preview immediately (before URL expires) ---
        preview_rel = downloader.download_preview(track_id, url)
        if preview_rel is None:
            database.update_embedding_status(track_id, "error")
            continue

        # --- Download art ---
        art_rel = downloader.download_art(track_id, row["art_url"])
        if art_rel is None:
            database.update_embedding_status(track_id, "error")
            continue

        # --- Downsample art to 32x32 ---
        art_32_rel = preprocess.downsample_art(track_id, art_rel)

        # --- Persist URL and paths ---
        database.update_track_fields(
            track_id,
            preview_url=url,
            preview_path=str(preview_rel),
            art_path_original=str(art_rel),
            art_path_32=str(art_32_rel) if art_32_rel else None,
        )

    print(f"Found previews: Deezer={deezer_found}  iTunes={itunes_found}  "
          f"total new={deezer_found + itunes_found}")

    # --- Compute embeddings ---
    model, processor, device = embedder.load_model(allow_mps=True)

    embeddable = [
        t for t in database.get_all_tracks()
        if t["preview_path"] and (force or t["embedding_status"] == "pending")
    ]
    print(f"Computing embeddings for {len(embeddable)} tracks...")

    norm_target = float(config.get("pipeline", {}).get("norm_target", 0.12))

    new_ids = []
    new_embeddings = []

    for row in tqdm(embeddable, desc="Embedding"):
        track_id = row["track_id"]
        preview_path = DATA_DIR / row["preview_path"]

        try:
            audio, _ = librosa.load(str(preview_path), sr=48000, mono=True, dtype="float32")
            emb = embedder.embed_track(audio, model, processor, device, norm_target=norm_target)

            if emb is None:
                logger.warning("Track too short to embed: %s", track_id)
                database.update_embedding_status(track_id, "error")
                continue

            # Store first, then mark ok: a crash in between must leave the
            # track 'pending' (retried next run), never ok-without-embedding.
            embedder.save_embeddings_to_db([track_id], emb[np.newaxis, :])
            database.update_embedding_status(track_id, "ok")
            new_ids.append(track_id)
            new_embeddings.append(emb)
        except Exception as e:
            logger.error("Embedding failed for %s: %s", track_id, e)
            database.update_embedding_status(track_id, "error")

    # --- Place the new tracks on the 25D map the DJ navigates ---
    if new_ids:
        _project_new_tracks(new_ids, np.stack(new_embeddings), config)
        print(f"Stored {len(new_ids)} embeddings in PostgreSQL.")

    # --- Summary ---
    status_counts: dict[str, int] = {}
    for t in database.get_all_tracks():
        s = t["embedding_status"]
        status_counts[s] = status_counts.get(s, 0) + 1

    print("\n--- Pipeline complete ---")
    print(f"  ok:         {status_counts.get('ok', 0)}")
    print(f"  no_preview: {status_counts.get('no_preview', 0)}")
    print(f"  error:      {status_counts.get('error', 0)}")
    print(f"  pending:    {status_counts.get('pending', 0)}")


def _project_new_tracks(track_ids: list, embeddings: np.ndarray, config: dict) -> None:
    """Project newly embedded tracks to 25D with the trained UMAP model."""
    model_path = DATA_DIR.parent / config.get("umap_25d", {}).get(
        "model_path", "data/umap_25d_model/model.pt")
    if not model_path.exists():
        print("No 25D UMAP model yet — run: python3 tools/build_umap_25d_parametric.py\n"
              "(it places every embedded track on the map the DJ navigates)")
        return
    from albart.effects.umap_projector import UmapProjector
    projector = UmapProjector.load(model_path)
    db = database.get_db()
    coords = projector.project_batch(embeddings.astype(np.float32))
    for track_id, vec in zip(track_ids, coords):
        db.upsert_umap_25d(track_id, vec)
    print(f"Placed {len(track_ids)} new tracks on the 25D map.")


def main() -> None:
    parser = argparse.ArgumentParser(description="ALBart offline pipeline")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess all tracks, ignoring existing status",
    )
    parser.add_argument(
        "--skip-spotify",
        action="store_true",
        help="Skip the Spotify pull (use tracks already in DB)",
    )
    args = parser.parse_args()
    run(force=args.force, skip_spotify=args.skip_spotify)


if __name__ == "__main__":
    main()
