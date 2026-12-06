"""Ingest Spotify tracks into the ALBart database.

Accepts a playlist URL, album URL, or a text file with one track
URL/ID per line.  Downloads previews, computes CLAP embeddings and
25D UMAP projections, stores everything in PostgreSQL.  Idempotent —
tracks already in the database with embeddings are skipped.

Usage:
    python3 -m albart.pipeline.ingest_playlist "https://open.spotify.com/playlist/..."
    python3 -m albart.pipeline.ingest_playlist "https://open.spotify.com/album/..."
    python3 -m albart.pipeline.ingest_playlist tracks.txt
    python3 -m albart.pipeline.ingest_playlist --dry-run tracks.txt

Note: Spotify's API may block playlist track access for developer apps.
If so, export track URLs to a text file (one per line) and pass the file.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import spotipy
from spotipy.oauth2 import SpotifyOAuth
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

def _get_client() -> spotipy.Spotify:
    """Authenticated Spotify client using the DJ server's existing token.

    Retries disabled so rate-limit handling stays in our control
    (not spotipy's multi-hour sleep).
    """
    return spotipy.Spotify(
        auth_manager=SpotifyOAuth(
            client_id=os.environ["SPOTIPY_CLIENT_ID"],
            client_secret=os.environ["SPOTIPY_CLIENT_SECRET"],
            redirect_uri=os.environ.get(
                "SPOTIPY_REDIRECT_URI", "http://127.0.0.1:8888/callback"
            ),
            scope="user-read-playback-state,user-modify-playback-state",
        ),
        retries=0,
    )


def _parse_uri(uri: str) -> tuple[str, str]:
    """Parse a Spotify URI or URL into (type, id).

    Returns ("playlist", "abc123") or ("album", "xyz789").
    Strips query parameters (?si=...) from sharing URLs.
    """
    # Strip query params
    uri = uri.split("?")[0]

    # URL format: https://open.spotify.com/playlist/37i9dQZF1DX5g856aiKiDS
    url_match = re.search(r"open\.spotify\.com/(playlist|album)/([a-zA-Z0-9]+)", uri)
    if url_match:
        return url_match.group(1), url_match.group(2)

    # URI format: spotify:playlist:37i9dQZF1DX5g856aiKiDS
    uri_match = re.match(r"spotify:(playlist|album):([a-zA-Z0-9]+)", uri)
    if uri_match:
        return uri_match.group(1), uri_match.group(2)

    # Bare ID — assume playlist
    if re.match(r"^[a-zA-Z0-9]{22}$", uri):
        return "playlist", uri

    raise ValueError(f"Cannot parse Spotify URI: {uri}")


def _fetch_playlist_tracks(sp: spotipy.Spotify, playlist_id: str) -> list[dict]:
    """Fetch all tracks from a playlist (paginated)."""
    tracks = []
    offset = 0
    while True:
        result = sp.playlist_tracks(playlist_id, offset=offset, limit=100,
                                    market="from_token")
        items = result.get("items", [])
        if not items:
            break
        for item in items:
            track = item.get("track")
            if track and track.get("id"):
                tracks.append(track)
        offset += len(items)
        if result.get("next") is None:
            break
    return tracks


def _fetch_album_tracks(sp: spotipy.Spotify, album_id: str) -> list[dict]:
    """Fetch all tracks from an album, enriching with album metadata."""
    album = sp.album(album_id)
    album_info = {
        "name": album.get("name"),
        "images": album.get("images", []),
    }
    tracks = []
    offset = 0
    while True:
        result = sp.album_tracks(album_id, offset=offset, limit=50)
        items = result.get("items", [])
        if not items:
            break
        for item in items:
            # Album track items don't include album info — add it
            item["album"] = album_info
            if item.get("id"):
                tracks.append(item)
        offset += len(items)
        if result.get("next") is None:
            break
    return tracks


def _parse_track_id(line: str) -> str | None:
    """Extract a Spotify track ID from a URL, URI, or bare ID."""
    line = line.strip().split("?")[0]
    if not line or line.startswith("#"):
        return None
    # URL: https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC
    m = re.search(r"open\.spotify\.com/track/([a-zA-Z0-9]+)", line)
    if m:
        return m.group(1)
    # URI: spotify:track:4uLU6hMCjMI75M1A2tKUQC
    m = re.match(r"spotify:track:([a-zA-Z0-9]+)", line)
    if m:
        return m.group(1)
    # Bare ID (22 chars alphanumeric)
    if re.match(r"^[a-zA-Z0-9]{22}$", line):
        return line
    return None


def _tracks_from_file(sp: spotipy.Spotify, path: str) -> list[dict]:
    """Read track IDs/URLs from a text file and fetch metadata from Spotify.

    Uses individual sp.track() calls with throttling to avoid rate limits.
    Spotify's batch endpoints (sp.tracks) are restricted for developer apps.
    """
    track_ids = []
    with open(path) as f:
        for line in f:
            tid = _parse_track_id(line)
            if tid:
                track_ids.append(tid)

    # Deduplicate while preserving order
    seen = set()
    unique_ids = []
    for tid in track_ids:
        if tid not in seen:
            seen.add(tid)
            unique_ids.append(tid)
    track_ids = unique_ids

    if not track_ids:
        return []

    logger.info("Fetching metadata for %d tracks (individual lookups)...", len(track_ids))
    tracks = []
    failed = 0
    for tid in tqdm(track_ids, desc="Metadata"):
        try:
            t = sp.track(tid)
            if t and t.get("id"):
                tracks.append(t)
        except Exception as e:
            failed += 1
            err_str = str(e)
            if "429" in err_str or "rate" in err_str.lower():
                # Rate limited — back off progressively, then retry
                logger.warning("Rate limited at track %d/%d. Waiting 30s...",
                               len(tracks) + failed, len(track_ids))
                time.sleep(30)
                try:
                    t = sp.track(tid)
                    if t and t.get("id"):
                        tracks.append(t)
                        failed -= 1
                except Exception:
                    logger.error("Still rate limited. Saving progress and exiting.")
                    logger.error("Re-run the command to continue from where you left off.")
                    break
            else:
                logger.debug("Could not fetch %s: %s", tid, e)
        time.sleep(1.0)  # throttle: 1 request/second (very conservative)

    if failed:
        logger.warning("%d tracks could not be fetched", failed)
    return tracks


def _download_track(
    track_id: str,
    track: dict,
    db,
) -> dict | None:
    """Download preview + art for a single track. Returns normalized dict or None."""
    from albart.pipeline import downloader, preprocess
    from albart.pipeline.deezer import lookup_preview_url as deezer_lookup
    from albart.pipeline.itunes import lookup_preview_url as itunes_lookup
    from albart.pipeline.spotify import normalize_track

    normalized = normalize_track(track)
    if normalized is None:
        return None

    # Find preview URL: Spotify → Deezer → iTunes
    preview_url = track.get("preview_url")
    if not preview_url:
        preview_url = deezer_lookup(normalized["title"], normalized["artist"])
    if not preview_url:
        preview_url = itunes_lookup(normalized["title"], normalized["artist"])

    downloader.ensure_dirs()
    preprocess.ensure_dirs()

    preview_path = None
    if preview_url:
        preview_path = downloader.download_preview(track_id, preview_url)
        normalized["preview_url"] = preview_url
        if preview_path:
            normalized["preview_path"] = str(preview_path)

    if normalized.get("art_url"):
        art_path = downloader.download_art(track_id, normalized["art_url"])
        if art_path:
            normalized["art_path_original"] = str(art_path)
            art_32 = preprocess.downsample_art(track_id, art_path)
            if art_32:
                normalized["art_path_32"] = str(art_32)

    # Store metadata even without preview
    if not preview_path:
        normalized["embedding_status"] = "no_preview"
    else:
        normalized["embedding_status"] = "pending"

    db.upsert_track(
        track_id=normalized["track_id"],
        title=normalized["title"],
        artist=normalized["artist"],
        album=normalized["album"],
        preview_url=normalized.get("preview_url"),
        preview_path=normalized.get("preview_path"),
        art_url=normalized.get("art_url", ""),
        art_path_original=normalized.get("art_path_original"),
        art_path_32=normalized.get("art_path_32"),
        embedding_status=normalized["embedding_status"],
    )

    if not preview_path:
        return None
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest a Spotify playlist or album into ALBart"
    )
    parser.add_argument(
        "uri", nargs="?", default=None,
        help="Spotify playlist/album URL, URI, or path to a text file "
             "with one track URL/ID per line",
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Parallel download workers (default: 4)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be ingested without downloading",
    )
    args = parser.parse_args()

    sp = _get_client()

    if args.uri is None:
        parser.error("Provide a Spotify playlist/album URL or text file of track IDs")

    # Determine input type: file, playlist URL, album URL, or track IDs
    raw_tracks = []

    if os.path.isfile(args.uri):
        # Text file with one track URL/ID per line
        logger.info("Reading track list from %s...", args.uri)
        raw_tracks = _tracks_from_file(sp, args.uri)
        logger.info("Loaded %d tracks from file", len(raw_tracks))
    else:
        kind, spotify_id = _parse_uri(args.uri)
        logger.info("Fetching %s %s...", kind, spotify_id)
        try:
            if kind == "playlist":
                info = sp.playlist(spotify_id, fields="name,owner.display_name")
                name = info.get("name", spotify_id)
                owner = info.get("owner", {}).get("display_name", "")
                raw_tracks = _fetch_playlist_tracks(sp, spotify_id)
                if not raw_tracks:
                    logger.warning(
                        "Spotify returned no tracks for playlist '%s'. "
                        "This is a Spotify API limitation for developer apps. "
                        "Workaround: play the playlist in Spotify Control mode, "
                        "or export track URLs to a text file and pass the file path.",
                        name,
                    )
                    sys.exit(1)
                logger.info("Playlist: %s (by %s) — %d tracks", name, owner, len(raw_tracks))
            elif kind == "album":
                raw_tracks = _fetch_album_tracks(sp, spotify_id)
                album_name = raw_tracks[0]["album"]["name"] if raw_tracks else spotify_id
                logger.info("Album: %s — %d tracks", album_name, len(raw_tracks))
            else:
                logger.error("Unknown type: %s", kind)
                sys.exit(1)
        except Exception as e:
            logger.error("Failed to fetch %s %s: %s", kind, spotify_id, e)
            sys.exit(1)

    # Check which tracks are already in the database
    from albart.effects.database import DatabaseClient, DatabaseConfig
    db = DatabaseClient(DatabaseConfig())

    # One recording, one row: another release of a track the library has
    # (remaster, single, compilation copy) is recorded as an alias instead.
    from albart.core.recording import recording_key
    from albart.effects.ingest import find_library_twin
    from albart.pipeline.spotify import normalize_track
    db.ensure_recording_schema()
    db.fill_recording_keys(recording_key)

    track_map = {}  # track_id → spotify track dict
    skip_count = 0
    twin_count = 0
    seen_keys: dict[str, str] = {}
    for track in raw_tracks:
        tid = track["id"]
        existing = db.get_track_metadata(tid)
        if existing and existing.get("embedding_status") == "ok":
            skip_count += 1
            continue
        if find_library_twin(tid, None, db, item=track):
            twin_count += 1
            continue
        # ...and two releases of one recording within this import.
        normalized = normalize_track(track)
        if normalized:
            key = recording_key(normalized["title"], normalized["artist"])
            if key in seen_keys:
                twin_count += 1
                continue
            seen_keys[key] = tid
        track_map[tid] = track
    if twin_count:
        logger.info("%d tracks skipped: another release of a recording already present", twin_count)

    logger.info(
        "%d new tracks to ingest, %d already in database",
        len(track_map), skip_count,
    )

    if not track_map:
        logger.info("Nothing to do.")
        return

    if args.dry_run:
        from albart.pipeline.spotify import normalize_track
        print(f"\nWould ingest {len(track_map)} tracks:")
        for tid, track in track_map.items():
            n = normalize_track(track)
            if n:
                print(f"  {n['artist']:30s}  {n['title']}")
        return

    # Phase 1: Download previews + art (parallelized)
    logger.info("Phase 1: Downloading previews and art (%d workers)...", args.workers)
    downloaded = {}  # track_id → normalized dict (only tracks with previews)
    no_preview = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_download_track, tid, track, db): tid
            for tid, track in track_map.items()
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Download"):
            tid = futures[future]
            try:
                result = future.result()
                if result:
                    downloaded[tid] = result
                else:
                    no_preview.append(tid)
            except Exception as e:
                logger.error("Download failed for %s: %s", tid, e)
                no_preview.append(tid)

    logger.info(
        "Downloaded: %d with previews, %d without",
        len(downloaded), len(no_preview),
    )

    if not downloaded:
        logger.info("No tracks with previews to embed.")
        return

    # Phase 2: Compute CLAP embeddings (sequential — GPU bottleneck)
    logger.info("Phase 2: Computing CLAP embeddings...")
    from albart.pipeline.embedder import SAMPLE_RATE, embed_track, load_model
    from albart.utils import DATA_DIR, load_config

    config = load_config()
    norm_target = float(config.get("pipeline", {}).get("norm_target", 0.12))

    model, processor, device = load_model(allow_mps=True)
    logger.info("CLAP model loaded on %s", device)

    embeddings = {}  # track_id → (512,) float32
    for tid, info in tqdm(downloaded.items(), desc="Embedding"):
        try:
            import librosa
            audio_path = DATA_DIR / info["preview_path"]
            audio, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True,
                                    dtype="float32")

            emb = embed_track(audio, model, processor, device, norm_target=norm_target)
            if emb is None:
                logger.warning("Track too short to embed: %s", tid)
                continue
            embeddings[tid] = emb
        except Exception as e:
            logger.error("Embedding failed for %s: %s", tid, e)

    logger.info("Computed %d embeddings", len(embeddings))

    # Phase 3: Store embeddings + 25D projections
    logger.info("Phase 3: Storing embeddings and projections...")

    # Load projector
    projector = None
    umap_cfg = config.get("umap_25d", {})
    model_path = umap_cfg.get("model_path", "data/umap_25d_model/model.pt")
    full_path = DATA_DIR.parent / model_path
    if full_path.exists():
        from albart.effects.umap_projector import UmapProjector
        projector = UmapProjector.load(full_path)

    if projector is None:
        logger.warning(
            "No 25D UMAP model at %s: tracks will be stored but the DJ cannot "
            "navigate to them. Train it with tools/build_umap_25d_parametric.py, "
            "then run tools/backfill_umap_25d.py --apply.", full_path)

    stored = 0
    for tid, emb in tqdm(embeddings.items(), desc="Storing"):
        try:
            db.upsert_embedding(tid, emb)
            if projector is not None:
                umap_25d = projector.project(emb)
                db.upsert_umap_25d(tid, umap_25d)
            stored += 1
        except Exception as e:
            logger.error("Store failed for %s: %s", tid, e)

    # Summary
    total = len(track_map)
    print(f"\n{'=' * 50}")
    print(f"Ingestion complete:")
    print(f"  Total in playlist:   {len(raw_tracks)}")
    print(f"  Already in database: {skip_count}")
    print(f"  Newly ingested:      {stored}")
    print(f"  No preview:          {len(no_preview)}")
    print(f"  Failed:              {total - stored - len(no_preview)}")
    print(f"  Database total:      {db.get_total_tracks()}")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
