# ALBart — Claude Code Guide

## Project Overview

ALBart started as an ambient audio visualization system — listening to the room and displaying matching album art on a 32x32 LED matrix. It has evolved into a full AI DJ that navigates through high-dimensional audio embedding space, with orbit navigation, mood filtering, and a web control center.

The DJ is used unattended at parties and for all-day listening. **The quality bar is that music never stops on its own.** A wrong track is a minor fault; silence is a major one.

Programs:

- **Control Center** (`./start`, or `python3 -m albart.dj_server`): web API + React UI for the DJ. This is the normal way to run the DJ.
- **DJ CLI** (`python3 -m albart.dj`): the same engine without the web UI
- **Listener** (`python3 -m albart.listener`): ambient audio recognition driving an LED display
- **MapView** (`python3 -m albart.mapview`): real-time visualization of position in embedding space
- **Offline pipeline** (`python3 -m albart.pipeline.run_pipeline`): builds the track database from Spotify

Other docs: `README.md` (user-facing usage), `albart_spec.md` (original listener spec — historical, predates the DJ), `MUSIC_MAP.md`, `PORTING.md`. Where they disagree with this file about the DJ, this file wins.

---

## Design Principles

These are the rules new code must follow. Existing code falls short in places; see **Known Deviations** — those are debts, not precedents.

### Functional Architecture (core → effects → engine)

- **Pure logic** (`albart/core/`): All decision-making is in pure functions. They take immutable state + parameters and return `LogicResult(new_state, commands)`. No I/O, no side effects, no clock reads (time is a `now` parameter), no global randomness (an `rng` is a parameter). Imports are limited to the standard library, `numpy`, `pydantic`, and other `albart.core` modules. Fully unit-testable with zero infrastructure.

- **Effects** (`albart/effects/`): All side effects (Spotify API, database queries, UDP broadcast, CLAP inference, Claude API) are isolated here. Effects never modify DJ state — they execute commands and return results. An effect that fails returns a failure value (`False`, `None`, empty list) and logs; it does not raise into the poll loop.

- **Engine** (`albart/engine.py`): The state owner. Runs the poll loop: gather inputs → call pure logic → execute commands → publish new state. Contains wiring only — if a branch in the engine is deciding *what the DJ should do*, it belongs in `core/`.

- **Server** (`albart/server/`): Thin FastAPI adapter. Reads engine state via immutable snapshots (`engine.get_snapshot()`). Requests changes through the engine's public methods. Never reaches into engine privates (`_engine._x`) and holds no DJ decisions of its own.

### Immutable State, One Writer

`DJState` is a frozen Pydantic model. Logic functions return new copies via `model_copy(update={...})`.

Two threads exist: the engine's poll loop and the FastAPI request threads. The poll loop is the only place that runs logic and publishes a new `DJState`. Request threads hand work to it:

- a single-field setting → `engine.update_param(name, value)`
- a state edit that reads state and then writes it (apply orbit, clear orbit, queue a track) → `engine.enqueue_action(...)`, applied by the poll loop at the top of its next tick
- a request for a track (skip, new set, play) → `engine.skip()` / `new_set()` / `play()`: these hand the request to the poll loop, wake it, and wait for the outcome. The loop runs it through the same pick path as the end of a track (`on_skip` / `on_new_set` / `on_override` in `core/navigation.py`). A request that starts no track changes nothing.

A request thread must never do read-state → compute → write-state itself, even under the lock: the poll loop may publish in between and one of the two updates is silently lost.

### Commands as Data

Pure logic never executes side effects. It returns command objects (`PlayTrackCommand`, `FindNeighborsCommand`, `ComputeMoodMaskCommand`, etc.) that the engine dispatches to the effects layer. Results come back into logic through an `on_*` function (`on_neighbors_found`, `on_track_played`, ...).

### One Implementation Per Concept

Before the refactor, neighbor-finding was duplicated in 4 methods with inconsistent artist penalties. Now there is one `select_from_candidates()` function parameterized by penalty strength. Parameterize, don't duplicate. This applies equally to "pick the next track and play it": the poll loop, skip and new-set should share one path.

### Liveness: Every State Has a Way Forward

Every stall so far has been the same shape: an unusual sequence of events leaves the DJ in a state from which nothing ever triggers the next track. For any change to navigation, playback or the engine, ask of each reachable state: *what will cause the next track to start, and what if that event never comes?*

Rules that follow:

- While `dj_active` is true and the DJ has history, some branch of `on_poll_tick` must eventually emit a pick or a play. Waiting is always bounded by a timeout that leads to recovery.
- A failed command (play, neighbor search, ingest) must leave the state retryable — never consume the pick or mark progress before the effect has succeeded.
- `dj_active=False` ("Spotify Control") is the one deliberate idle state. Any explicit request for a track (skip, new set, play, map click) must leave the DJ either active or visibly idle in the UI — never silently idle.
- Recovery never fights the user: a pause the user asked for is not a stall.

Test these as **scenario tests** — a sequence of `on_poll_tick` / `on_*` calls with advancing `now` (pause → new set → track ends; device drops → skip; play fails twice → succeeds).

---

## Spotify Realities

Behaviours learned the hard way. Code touching playback must hold up under all of them.

- **Relinking**: asking Spotify to play track ID X often results in it reporting a different ID Y for the same recording, with no `linked_from`. `SpotifyClient._canonical_id` maps Y back to X (ISRC, else title + artist + duration). Never compare a raw Spotify ID against a library ID without it.
- **Vanishing session**: when a track ends or a device sleeps, `current_playback()` returns nothing at all — different from a user pause, which still reports the track with `is_playing=False`.
- **No active device**: play/resume/queue calls fail with `NO_ACTIVE_DEVICE` after idle periods, and before anything has played since Spotify was opened. The client retries on a named device (`core/device.py`): the one the music was last on, else the Spotify app on this computer (its device name is the computer's name), else the only device there is. With several other devices and none of those it does not guess, and with no devices at all (Spotify not open anywhere) nothing can be started.
- **Track end**: with nothing in its queue Spotify stops at `progress_ms=0, is_playing=False`; it does not advance by itself. It stops on the last track that was started *directly*, which is not always the one that just finished.
- **The queue** (measured with `tools/queue_experiment.py` on a Connect speaker, 2026-12-07): a queued track starts by itself when the current one ends, within about a second, even when queued only 7 s before the end, and survives a pause. A direct play does *not* clear the queue, and the API cannot remove a queued track: "next" moves on to it. "Next" immediately followed by a direct play leaves the direct track playing and the queue empty (the queued track is reported for a few hundred ms). "Next" with an empty queue on a stopped player does nothing. A queued track is relinked like any other. Other devices (desktop app, TV) are untested.
- **Handover**: the DJ hands its pick to the queue about 20 s before the end (`QueueTrackCommand`, `DJState.queued_pick`) and Spotify changes track; the poll that reports the queued track records the play. Queued late on purpose, so skip / new set / mood changes earlier in the track need nothing taken back. Any direct play while a pick is queued clears it first (`PlayTrackCommand.flush_queue`). If queueing fails the pick is started directly ~2 s before the end, as before; if Spotify does not advance to a queued track, recovery starts it after 10 s and queue-ahead is off for the rest of the session (`queue_ahead`).
- **Accepted is not playing** (seen on a very slow network, 2026-12-19): Spotify accepts a play, reports the track playing with advancing progress for 10–15 s, then reports no session — the player never loaded it. A start counts only once the track is seen playing 20 s on (`CONFIRM_SECONDS`, `DJState.unconfirmed_play`); if playback stops before that, recovery sends the same track again (up to `MAX_START_ATTEMPTS`) instead of picking another, so the history and the orbit do not run ahead of what was heard.
- **Network**: polls fail intermittently (connection resets, timeouts). A failed poll is "no information", not "playback stopped".
- **Auth**: refresh tokens expire. `python3 tools/spotify_login.py` re-authorizes. The redirect URI must use `127.0.0.1`, not `localhost`.
- **Polling is 5 s**: anything that must happen "at the end of the track" is decided from an extrapolated progress estimate.

---

## Architecture Decisions

### Database: PostgreSQL + pgvector

All track metadata, 512D CLAP embeddings, and UMAP projections are stored in PostgreSQL with pgvector HNSW indexes.

- `DatabaseClient` (`effects/database.py`) owns all database access, for the DJ, the pipeline, and the listener/mapview runtime
- Connection pooling via `ThreadedConnectionPool`; it is used from both the engine thread and request threads
- Vector search via `<->` operator (L2 distance) with HNSW indexes
- Normally a local PostgreSQL (db, user and password all `albart`, port 5432); `docker-compose.yml` is the alternative

SQLite, `.npy` and FAISS are gone from the running system. They survive only as the source for `effects/migrate.py`; do not add new readers.

### Embedding Space Usage

- **512D CLAP**: captures audio texture (timbre, energy, production). Used for mood masks and text queries.
- **25D UMAP**: parametric projection of 512D CLAP. The navigation space: normal hops, long hops, orbit dwell and transit. Trained via `tools/build_umap_25d_parametric.py`; new tracks are projected on ingest (`effects/umap_projector.py`).
- **5D UMAP** (legacy): kept in the database for map display compatibility, not used for navigation.

### Orbit Navigation

The orbit is a two-phase state machine cycling through anchor tracks:
- **Dwell phase** (the set length: 20 minutes by default, 1–60 in the UI; `DJState.hop_interval_seconds`, which without an orbit is the time between long hops): play music near the current anchor using 25D neighbor hops.
- **Transit phase**: step through 25D space toward the next anchor. Its length is distance × the transition setting (`transit_steps_per_unit`, 0 = abrupt to 3 = gradual, default 1), never fewer than 1 track or more than 10; the last step targets the anchor itself.

Anchors are proposed by Claude as "Artist — Title" descriptions and resolved to library tracks by `find_track` (substring scoring — it can mis-resolve short titles and remixes, and silently picks something else when the track is not in the library). The state machine is pure (`core/orbit_logic.py`).

### Ingestion: capturing what gets played

The library is meant to hold everything the user listens to. Three ways in, all through the one `ingest_track` in `effects/ingest.py` (preview → CLAP → 25D → insert):

- **Live capture**: when Spotify plays a track that is not in the library, it is ingested on a worker thread while it plays.
- **Startup catch-up** (`effects/catchup.py`): the DJ is often off for weeks while Spotify is used elsewhere. When a session starts, a background thread reads the listening history (last 50 plays plus the short/medium/long-term top-track rankings, read to the end — they are ordered by affinity, not date) and ingests every track with no row. It needs its own token: `python3 tools/spotify_login.py --library` (stored in `.cache-pipeline`, never the DJ's `.cache`); without it the catch-up logs one line and is skipped.
- **Manual import**: `python3 -m albart.pipeline.ingest_playlist <playlist/album URL or file of track URLs>`.

Rules: ingestion never runs on the poll loop (the audio model takes seconds to load); one ingest at a time (`Engine._ingest_lock`); **one recording, one row** — a track that is another release of something the library has (relinking, remaster, single, compilation copy; `core/recording.py` defines "same", and keeps live/demo/remix/acoustic versions distinct) becomes a row in `track_aliases`, found before anything is downloaded, never a second track; the catch-up uses the track objects the history pull already returned and makes no per-track Spotify lookups (those are rate-limited within minutes); a track that could not be ingested keeps its row (`no_preview` / `error`) so it is not retried on every start.

### Claude API

Used for mood interpretation, orbit anchor selection and map labels. The model ID is defined once and referenced everywhere. Claude calls are slow and can fail: they run on request threads, never in the poll loop, and every caller handles failure with a usable fallback.

### Credentials

Secrets come from environment variables only — never from config files, never logged, never committed. `./start` loads them from the untracked `.env`.
- `SPOTIPY_CLIENT_ID`, `SPOTIPY_CLIENT_SECRET`, `SPOTIPY_REDIRECT_URI`, `ANTHROPIC_API_KEY`

### Display Backend (Listener/MapView)

`DisplayBackend.show_frame(rgb_array)` is the only way to update the display. Backend selected at startup from config. The DJ does not use it.

### Pipeline Idempotency

- The pipeline never deletes rows without `--force`
- `embedding_status` is the canonical record of what's been processed
- File paths stored in the database are relative to `data/`

### Logging

Use the `logging` module throughout. No bare `print` except in CLI entry points (where `tqdm` is preferred). Every automatic recovery, fallback or swallowed error logs one line saying what happened — the log is how stalls get diagnosed afterwards.

---

## Known Deviations

Places where the code does not yet meet the principles above. Fix them when working nearby; do not copy them.

- `engine.py` (~1100 lines) still contains some decision logic that belongs in `core/`.
- `server/app.py` (~900 lines) is not thin: it makes Claude API calls inline and reaches into engine internals (`_engine.playback`, `_engine.db`, `_engine._execute_mood_mask`, `_engine._udp`).
- `engine.update_param` writes the field directly as well as queueing it (so snapshots show it at once); it is safe only because it is a single-field write that the queue re-applies.
- Ingestion and the Spotify client are tested only against fakes.
- `tools/test_transit.py` imports the deleted `albart/orbit.py`.

---

## Repository Structure

```
ALBart/
  start                       # Launch backend + UI (uses .venv if present, loads .env, checks PostgreSQL)
  launcher/                   # macOS ALBart.app: AppleScript template + install.sh that builds it
  albart/
    core/                     # Pure logic — NO I/O imports allowed
      state.py                # Frozen Pydantic: DJState, OrbitState, MoodState, etc.
      commands.py             # Command types + LogicResult
      navigation.py           # Main decision functions (on_poll_tick, etc.)
      orbit_logic.py          # Pure orbit state machine
      mood.py                 # Mood descriptor logic
      sampling.py             # Unified weighted track selection
      recording.py            # When two Spotify tracks are the same recording
      device.py               # Which player to use when none is active
      neighbor.py             # Neighbor query builder

    effects/                  # Side effects — all I/O lives here
      database.py             # PostgreSQL + pgvector client
      playback.py             # Playback interface the engine depends on
      spotify.py              # Spotify playback control (relinking, device fallback, queue)
      ingest.py               # Ingestion of one track (live capture, catch-up)
      catchup.py              # Startup catch-up from the listening history
      umap_projector.py       # Parametric 512D → 25D projection
      broadcast.py            # UDP broadcast to map display
      udp_listener.py         # Live audio embedding receiver
      migrate.py              # One-off SQLite → PostgreSQL migration

    server/                   # FastAPI adapter
      app.py                  # API endpoints
      models.py               # Request/response Pydantic models

    engine.py                 # DJ engine: poll loop, command dispatch, state owner

    dj.py                     # CLI entry: python3 -m albart.dj
    dj_server.py              # CLI entry: python3 -m albart.dj_server
    listener.py               # CLI entry: python3 -m albart.listener
    mapview.py                # CLI entry: python3 -m albart.mapview
    artdisplay.py             # Alias for the listener entry point
    text_embedder.py          # Lazy-loading CLAP text embedding
    utils.py                  # Shared helpers: get_device(), load_config()

    pipeline/                 # Offline data pipeline
      run_pipeline.py         # CLI: python3 -m albart.pipeline.run_pipeline
      ingest_playlist.py      # CLI: add a playlist to the library
      spotify.py, downloader.py, embedder.py, database.py, preprocess.py
      deezer.py, itunes.py    # Preview fallbacks

    runtime/                  # Listener/MapView runtime (audio, lookup, displays)
    roomear/                  # Room-audio embedding service

  ui/                         # React frontend (Vite + TypeScript)
    src/App.tsx               # The whole DJ web UI (API at http://127.0.0.1:8765)

  tests/                      # Unit tests (pure logic, zero infrastructure)
  tools/                      # Offline analysis and diagnostic scripts
    spotify_login.py          # Re-authorize Spotify (--library: listening history)
  docker-compose.yml          # PostgreSQL + pgvector (alternative to local install)
  setup_database.py           # One-command database build
  config.yaml                 # Listener/MapView/pipeline settings (no secrets)
  requirements.txt
  data/                       # gitignored — generated data + art files
```

---

## Key Dependencies

| Package | Purpose |
|---|---|
| `psycopg2-binary` + `pgvector` | PostgreSQL + vector search |
| `spotipy` | Spotify API client |
| `torch` + `transformers` | CLAP model inference (`laion/clap-htsat-unfused`) |
| `fastapi` + `uvicorn` | DJ web server |
| `anthropic` | Claude API (mood, orbit, Voronoi labels) |
| `pydantic` | Immutable state models + API schemas |
| `numpy` | Audio buffers, embedding math |
| `sounddevice` | Mic capture (listener mode) |
| `pygame` + `PyOpenGL` | Display rendering (listener/mapview) |
| `umap-learn` | Dimensionality reduction |

CLAP model: `laion/clap-htsat-unfused`, embedding dim 512, input 48kHz mono.

---

## Development

### Running

```bash
# Everything (backend on :8765, UI on :5173). Needs PostgreSQL running and .env present.
./start

# macOS: build ALBart.app (runs ./start in Terminal, opens the UI) and add it to the Dock
launcher/install.sh --dock

# Or separately
python3 -m albart.dj_server            # add --reload only when nobody is listening
cd ui && npm run dev

# Tests
python3 -m pytest tests/ -v
```

### Working While the DJ Is Live

The DJ is often playing while code is being changed.

- Python edits do not affect the running server (`./start` runs without `--reload`); they load on the next restart. The Vite dev server **does** hot-reload `ui/` edits into the live UI.
- Restarting the server loses the orbit position, played history and the remembered Spotify device. Do not restart during a session without asking.
- Verify against the live system through read-only endpoints (`/api/status`). Anything that changes what is playing (skip, play, mood, orbit) needs the user's go-ahead.
- Spotify-side behaviour cannot be unit-tested. Say so explicitly when a fix has only been tested with fakes.

### Testing

The pure core is covered by unit tests that run in well under a second with zero infrastructure — no database, no Spotify, no network. `python3 -m pytest tests/` must pass before any commit.

- A bug fix comes with a test that fails without it.
- Navigation and playback changes come with scenario tests (see **Liveness**).
- If logic is hard to test because it lives in the engine or server, that is the signal to move it into `core/`.

### Adding Features

1. If it's a decision (which track, when to pick, how to filter): add it to `core/` as a pure function.
2. If it needs I/O (API call, database query, file read): add it to `effects/`.
3. Wire them together in `engine.py` via the command pattern.
4. Expose to the UI via `server/app.py` endpoints.
5. Walk the liveness questions for every new state or waiting condition.
