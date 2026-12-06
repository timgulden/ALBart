#!/usr/bin/env python3
"""ALBart Database Setup — builds everything from scratch.

Builds a new ALBart library in PostgreSQL from your Spotify top tracks:

  0. Create the schema (PostgreSQL + pgvector must be running).
  1. Pull top tracks from Spotify, download previews + art, compute CLAP
     embeddings and store them.
  2. Fit the 25D UMAP map the DJ navigates and train the projection model
     used for tracks added later.
  3. Build genre clusters for the mood filter (labelled by Claude when
     ANTHROPIC_API_KEY is set).

Prerequisites:
  - PostgreSQL with pgvector >= 0.8 (local on 5432, or docker-compose with
    ALBART_DB_PORT=5433)
  - SPOTIPY_CLIENT_ID and SPOTIPY_CLIENT_SECRET in the environment
  - pip install -r requirements.txt

Usage:
    python setup_database.py
    python setup_database.py --skip-clusters
    python setup_database.py --force      # re-embed and REFIT the map: every
                                          # track gets a new 25D position
"""

import argparse
import os
import subprocess
import sys
import time


def run_step(name: str, cmd: list[str], required: bool = True) -> bool:
    """Run a pipeline step, printing status."""
    print(f"\n{'='*60}")
    print(f"  Step: {name}")
    print(f"{'='*60}\n")

    t0 = time.monotonic()
    result = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
    elapsed = time.monotonic() - t0

    if result.returncode == 0:
        print(f"\n  ✓ {name} completed ({elapsed:.1f}s)")
        return True
    else:
        label = "FAILED" if required else "skipped (optional)"
        print(f"\n  ✗ {name} {label} (exit code {result.returncode})")
        if required:
            print("    Stopping setup. Fix the issue and re-run.")
            sys.exit(1)
        return False


def main():
    parser = argparse.ArgumentParser(
        description="ALBart Database Setup — build everything from scratch"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Rebuild everything even if outputs exist",
    )
    parser.add_argument(
        "--skip-clusters", action="store_true",
        help="Skip genre clusters (used by the mood filter)",
    )
    # Accepted for compatibility; those steps no longer exist.
    parser.add_argument("--skip-voronoi", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--skip-text-labels", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    force = ["--force"] if args.force else []

    # Check Spotify credentials
    if not os.environ.get("SPOTIPY_CLIENT_ID"):
        print("ERROR: SPOTIPY_CLIENT_ID not set.")
        print("Get credentials from https://developer.spotify.com/dashboard")
        print("Then: export SPOTIPY_CLIENT_ID='...'")
        print("      export SPOTIPY_CLIENT_SECRET='...'")
        sys.exit(1)

    print("ALBart Database Setup")
    print("=" * 60)

    # Step 0: Ensure PostgreSQL schema exists
    run_step(
        "PostgreSQL schema setup",
        [sys.executable, "-c",
         "from albart.effects.database import DatabaseClient; DatabaseClient().create_schema()"],
    )

    # Step 1: Main pipeline (required)
    run_step(
        "Pipeline: Spotify pull → download → embed → PostgreSQL",
        [sys.executable, "-m", "albart.pipeline.run_pipeline"] + force,
    )

    # Step 2: 25D UMAP + projection model (required: the DJ navigates in 25D)
    run_step(
        "25D UMAP map + projection model (DJ navigation)",
        [sys.executable, "tools/build_umap_25d_parametric.py"] + force,
    )
    # Tracks embedded after the model was trained (a re-run on an existing
    # library) get their 25D position from the model.
    run_step(
        "Place remaining tracks on the 25D map",
        [sys.executable, "tools/backfill_umap_25d.py", "--apply"],
    )

    # Step 3: Genre clusters for the mood filter (labels need ANTHROPIC_API_KEY)
    if not args.skip_clusters:
        label = [] if os.environ.get("ANTHROPIC_API_KEY") else ["--no-label"]
        if label:
            print("\n  ANTHROPIC_API_KEY not set: clusters will be built without labels")
        run_step(
            "Genre clusters (mood filter)",
            [sys.executable, "tools/build_clusters.py"] + force + label,
            required=False,
        )
    else:
        print("\n  Skipping genre clusters (--skip-clusters)")

    # The 2D/5D UMAP, Voronoi and text-label builders (tools/build_umap.py,
    # build_umap_5d.py, build_voronoi.py, build_text_labels.py) still read
    # the FAISS/.npy files of the pre-PostgreSQL pipeline and cannot run on
    # a fresh install.  They only feed the legacy `--view umap` map display.

    print(f"\n{'='*60}")
    print("  Setup complete!")
    print(f"{'='*60}")
    print("\nTo run ALBart:")
    print("  ./start                         # DJ control center (backend + web UI)")
    print("  python3 -m albart.dj            # DJ without the web UI")
    print("  python3 -m albart.listener      # audio recognition + LED display")

if __name__ == "__main__":
    main()
