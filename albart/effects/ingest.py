"""On-the-fly ingestion of a single Spotify track into the database.

When the DJ encounters an unknown track (e.g. user queued something not
in the library), this module downloads the preview, computes embeddings,
and stores everything in PostgreSQL — reusing the existing pipeline code.

Designed to run in a background thread while the track plays.  Typical
wall-clock time: ~15-20 seconds for metadata + preview + CLAP + UMAP.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np

from albart.core.recording import recording_key
from albart.effects.database import DatabaseClient
from albart.pipeline import downloader, preprocess
from albart.pipeline.deezer import lookup_preview_url as deezer_lookup
from albart.pipeline.itunes import lookup_preview_url as itunes_lookup
from albart.pipeline.spotify import normalize_track

logger = logging.getLogger(__name__)


class IngestResult(NamedTuple):
    """Outcome of ``ingest_track``.  Truthy when the track is usable."""
    ok: bool
    # Set when the track turned out to be another release of a recording
    # already in the library: nothing was stored, use that ID instead.
    alias_of: Optional[str] = None

    def __bool__(self) -> bool:
        return self.ok


def find_library_twin(track_id: str, sp, db: DatabaseClient, item: dict | None = None) -> Optional[str]:
    """The library's ID for this recording, if it has it under another ID.

    Spotify carries one recording under many track IDs (relinking, the
    single, the remaster, the compilation copy); the library holds it once
    (see ``core/recording.py`` for what counts as the same).  A known
    alias costs one query; otherwise the title and artist come from
    ``item`` when the caller already has the track object, else from one
    metadata call.  A twin that is found is remembered as an alias.
    Returns None when there is no twin or on any error.
    """
    try:
        known = db.get_alias(track_id)
        if known:
            return known
        track = normalize_track(item if item is not None else sp.track(track_id))
        if track is None:
            return None
        twin = db.find_recording(recording_key(track["title"], track["artist"]), track_id)
        if twin:
            db.add_alias(track_id, twin)
    except Exception as e:
        logger.warning("Duplicate check failed for %s: %s", track_id, e)
        return None
    if twin:
        logger.info("%s — %s is already in the library as %s (this release: %s)",
                    track["artist"], track["title"], twin, track_id)
    return twin


def ingest_track(
    track_id: str,
    sp,  # spotipy.Spotify
    db: DatabaseClient,
    projector=None,  # UmapProjector | None
    clap_model=None,
    clap_processor=None,
    clap_device: str = "cpu",
    norm_target: float = 0.12,
    item: dict | None = None,
) -> IngestResult:
    """Ingest a single unknown Spotify track into the database.

    Fetches metadata, downloads preview + art, computes CLAP embedding
    and 25D UMAP projection, then stores everything in PostgreSQL.

    Returns True on success (embedding stored), False otherwise.
    Thread-safe: uses only thread-safe components (DB connection pool,
    torch.no_grad inference, file I/O to unique paths).
    """
    # Check if already in database with an embedding
    existing = db.get_track_metadata(track_id)
    if existing and existing.get("embedding_status") == "ok":
        if existing.get("umap_25d") is None and existing.get("embedding_512") is not None:
            # Embedded earlier but never placed on the map: repair it now.
            return IngestResult(_project_25d(db, projector, track_id,
                                             np.asarray(existing["embedding_512"], dtype=np.float32)))
        logger.info("Track %s already ingested — skipping", track_id)
        return IngestResult(True)

    # Step 1: Fetch metadata from Spotify
    # (the catch-up already holds the track object: no extra API call)
    if item is None:
        try:
            item = sp.track(track_id)
        except Exception as e:
            logger.error("Spotify API error for %s: %s", track_id, e)
            return IngestResult(False)

    track = normalize_track(item)
    if track is None:
        logger.error("Could not normalize track %s", track_id)
        return IngestResult(False)

    # Another release of a recording the library already has: storing it
    # again would put the same song on the map twice.
    twin = find_library_twin(track_id, sp, db, item)
    if twin:
        return IngestResult(True, alias_of=twin)

    logger.info("Ingesting: %s — %s", track["artist"], track["title"])

    # Step 2: Find preview URL (Spotify → Deezer → iTunes fallback)
    preview_url = item.get("preview_url")
    if not preview_url:
        preview_url = deezer_lookup(track["title"], track["artist"])
    if not preview_url:
        preview_url = itunes_lookup(track["title"], track["artist"])

    # Step 3: Download preview + art
    downloader.ensure_dirs()
    preprocess.ensure_dirs()

    preview_path = None
    if preview_url:
        preview_path = downloader.download_preview(track_id, preview_url)
        track["preview_url"] = preview_url
        if preview_path:
            track["preview_path"] = str(preview_path)

    art_path = None
    if track.get("art_url"):
        art_path = downloader.download_art(track_id, track["art_url"])
        if art_path:
            track["art_path_original"] = str(art_path)
            art_32 = preprocess.downsample_art(track_id, art_path)
            if art_32:
                track["art_path_32"] = str(art_32)

    # Step 4: Upsert metadata (even if we can't embed — at least store the track)
    if not preview_path:
        track["embedding_status"] = "no_preview"
        _upsert_track(db, track)
        logger.warning("No preview available for %s — stored metadata only", track_id)
        return IngestResult(False)

    track["embedding_status"] = "pending"
    _upsert_track(db, track)

    # Step 5: Compute CLAP embedding
    if clap_model is None:
        logger.error("No CLAP model provided — cannot embed %s", track_id)
        return IngestResult(False)

    try:
        import librosa
        from albart.pipeline.embedder import SAMPLE_RATE, embed_track
        from albart.utils import DATA_DIR

        audio_path = DATA_DIR / preview_path
        audio, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True,
                                dtype="float32")

        emb_512 = embed_track(audio, clap_model, clap_processor, clap_device,
                              norm_target=norm_target)
        if emb_512 is None:
            logger.warning("Track too short to embed: %s", track_id)
            _update_status(db, track_id, "error")
            return IngestResult(False)

    except Exception as e:
        logger.error("Embedding failed for %s: %s", track_id, e)
        _update_status(db, track_id, "error")
        return IngestResult(False)

    # Step 6: Store 512D embedding
    db.upsert_embedding(track_id, emb_512)

    # Step 7: Project to 25D via parametric UMAP.  Without it the track is
    # stored but the DJ cannot navigate from it, so that is not a success.
    return IngestResult(_project_25d(db, projector, track_id, emb_512))


def _project_25d(db: DatabaseClient, projector, track_id: str, emb_512: np.ndarray) -> bool:
    """Place an embedded track on the 25D map.  False if it could not be."""
    if projector is None:
        logger.warning("No UMAP projector: %s has 512D only and is not navigable", track_id)
        return False
    try:
        db.upsert_umap_25d(track_id, projector.project(emb_512))
    except Exception as e:
        logger.warning("25D projection failed for %s: %s (512D still stored)", track_id, e)
        return False
    logger.info("Ingestion complete: %s (512D + 25D)", track_id)
    return True


def _upsert_track(db: DatabaseClient, track: dict) -> None:
    """Upsert track metadata via the database client."""
    db.upsert_track(
        track_id=track["track_id"],
        title=track["title"],
        artist=track["artist"],
        album=track["album"],
        preview_url=track.get("preview_url"),
        preview_path=track.get("preview_path"),
        art_url=track.get("art_url", ""),
        art_path_original=track.get("art_path_original"),
        art_path_32=track.get("art_path_32"),
        embedding_status=track.get("embedding_status", "pending"),
    )
    db.set_recording_key(track["track_id"], recording_key(track["title"], track["artist"]))


def _update_status(db: DatabaseClient, track_id: str, status: str) -> None:
    """Update just the embedding_status field."""
    with db._conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE tracks SET embedding_status = %s WHERE track_id = %s",
                (status, track_id),
            )
