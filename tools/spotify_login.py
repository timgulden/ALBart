"""Re-authorize ALBart with Spotify.

Opens the Spotify consent page in the browser, waits for the redirect on the
local callback port, and writes a fresh token to ``.cache`` in the repo root.
Run this when the DJ server logs "Refresh token expired".

Usage:
    python3 tools/spotify_login.py              # playback control (the DJ)
    python3 tools/spotify_login.py --library    # reading the listening history
                                                # (library catch-up, pipeline)

The two are separate tokens: authorizing one never disturbs the other.
"""

import os
import sys
from pathlib import Path

import spotipy
from spotipy.oauth2 import SpotifyOAuth

ROOT = Path(__file__).resolve().parent.parent
SCOPE = "user-read-playback-state,user-modify-playback-state"


def load_env(path: Path) -> None:
    """Load KEY=VALUE lines from .env without overriding the real environment."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def main() -> int:
    os.chdir(ROOT)  # spotipy writes .cache to the working directory
    load_env(ROOT / ".env")

    if "--library" in sys.argv[1:]:
        sys.path.insert(0, str(ROOT))
        from albart.pipeline.spotify import CACHE_PATH, SCOPE as LIBRARY_SCOPE
        auth = SpotifyOAuth(scope=LIBRARY_SCOPE, cache_path=CACHE_PATH, open_browser=True)
        print(f"Opening Spotify login for the listening history (redirect: {auth.redirect_uri}) ...")
        if not auth.get_access_token(as_dict=False, check_cache=False):
            print("Login failed: no token returned.")
            return 1
        sp = spotipy.Spotify(auth_manager=auth)
        page = sp.current_user_top_tracks(limit=1, time_range="long_term")
        print(f"Authorized. Token saved to {CACHE_PATH}")
        print(f"  Spotify reports {page.get('total', '?')} long-term top tracks.")
        print("  The library catch-up runs the next time the DJ server starts.")
        return 0

    auth = SpotifyOAuth(scope=SCOPE, open_browser=True)
    print(f"Opening Spotify login (redirect: {auth.redirect_uri}) ...")
    access_token = auth.get_access_token(as_dict=False, check_cache=False)
    if not access_token:
        print("Login failed: no token returned.")
        return 1

    sp = spotipy.Spotify(auth=access_token)
    devices = sp.devices().get("devices", [])
    print("Logged in. Token saved to .cache")
    if devices:
        for d in devices:
            active = " (active)" if d["is_active"] else ""
            print(f"  device: {d['name']} [{d['type']}]{active}")
    else:
        print("  No Spotify devices visible — open Spotify on the party device.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
