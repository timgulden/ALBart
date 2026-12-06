# ALBart audit — findings ledger (working draft)

Branch `audit`, worktree `.worktrees/audit`. Judged against `CLAUDE.md` on this branch.
Status: FIXED (commit) / OPEN (left for a decision) / TODO (planned fix this pass).

Root cause shared by many findings: **`Engine.run()` catches only `KeyboardInterrupt`** (`engine.py:355-412`) and `_run_engine` (`server/app.py:129-133`) logs and returns, so any exception inside a tick ends the DJ thread for good while the UI still looks alive.

## Core logic (`albart/core/`)

| ID | Sev | Finding | Where | Status |
|---|---|---|---|---|
| C1 | high | Track ends → one poll "stopped at 0" → session vanishes: classed as user pause (`idle_was_playing` taken from one previous snapshot) → permanent silence. `test_no_recovery_when_vanished_from_pause` enshrines it. | navigation.py:131-140 | TODO |
| C2 | high | No pending pick when track ends (pick window yielded nothing): Spotify sits at stopped-at-0, `remaining` = full duration, `current` not None → never picks. | navigation.py:209-212 | TODO |
| C3 | high | Play emitted at track end clears `next_pick`+`monitored_track` before success; engine restores only `next_pick`; then stopped-at-0 → never replays. | navigation.py:192-196, 143-148, 469-473; engine.py:513-516 | TODO |
| C4 | high | `on_neighbors_found([])` outside orbit wipes `played` and emits nothing; next query returns the current track at distance 0 → same track re-picked forever. In orbit: only logs, retries empty forever. | navigation.py:372-383, 414-415; sampling.py:60 | TODO |
| C5 | med | Play threshold `remaining <= 2000` cannot be hit reliably with a 5 s poll (`now ≈ snapshot_time` so no real extrapolation): ~60% of transitions start after the track ended, via `track_restarted`. | navigation.py:188-211 | TODO |
| C6 | med | Orbit/long-hop progress is marked at pick initiation: a search yielding nothing burns transit steps (whole transit skipped in 15 s) or loses the NEW SET label/timer. | navigation.py:238-242, 277-299, 319-324 | OPEN |
| C7 | med | Automatic transits are always 3 steps: `start_transit(initial_distance=1.0)`; engine later patches only `transit_initial_dist`. Only `new_set()` gets real step count. | navigation.py:295; orbit_logic.py:96; engine.py:777-795 | OPEN |
| C8 | med | With a pending pick (always, in orbit) a user's manual track change or restart is overridden within one poll; `track_restarted` has no `is_playing` check. | navigation.py:162, 181-191 | OPEN |
| C9 | med | Failed polls look like a vanished session: ~20 s of failures → DJ cuts into the playing song, repeats every 15 s. Failed poll also overwrites `state.playback`. | navigation.py:129-155; state.py:30-41; spotify.py:96-99 | TODO |
| C10 | med | (a) `on_override` runs before the `dj_active` check and does not reactivate → map click / Now on a paused DJ = one track then silence; also leaves `pending_hop_type`/`orbit_picked`. (b) activating with no session never arms recovery → looks active, silent. | navigation.py:110-120, 463-478 | TODO |
| C11 | med | Idle recovery with no pending pick takes two timeouts (~40 s silence). | navigation.py:140-154, 391-399 | TODO |
| C12 | low-med | "Spotify Control" mode freezes history (returns before manual-change detection); map and later skip navigate from a stale track. | navigation.py:119-120 | OPEN |
| C13 | low | Core can raise into the loop: `OrbitState()` with no anchors → ZeroDivisionError; NaN distance → ValueError in sampling. | orbit_logic.py:73,95,149; sampling.py:75 | TODO |
| C14 | low | Debts: transit fraction computed twice (core discards, engine recomputes); penalty 0.1 hard-coded twice; unused command fields (`recent_artists`, `artist_penalty`, `allow_same_artist`, `via_queue`); never-emitted `ResumePlaybackCommand`, `IngestTrackCommand`; uncalled `check_arrival`, `on_orbit_transit_arrival`; `UpdateOrbitPositionCommand` is a no-op; consume-pick block duplicated; `LogicResult` not frozen. | various | OPEN |
| C15 | low | Nits: `duration_ms==0` overloaded (unknown vs ended); `find_track` empty title/artist scores 50 for any query; `parse_mood_descriptors(["NOT:"])` → empty descriptor; `clear_mood` hard-codes 0.35; manual-change guard ignores going back to previous track. | orbit_logic.py:230-232; mood.py:31 | OPEN |

## Spotify + ingestion effects

| ID | Sev | Finding | Where | Status |
|---|---|---|---|---|
| S1 | high | = C9 (failed poll reported as empty snapshot). | spotify.py:96-99 | TODO |
| S2 | high | Null `volume_percent`/`progress_ms` → every poll fails validation. | spotify.py:78-94 | FIXED ce782bb |
| S3 | med | Podcasts/ads/local files (`item` None or id None) look like a vanished session → DJ plays over them after 15 s. Device not remembered in that branch (device part FIXED ce782bb). | spotify.py:75-95 | OPEN |
| S4 | high | First unknown track loads CLAP synchronously on the poll thread (`_get_clap_model` before executor submit); blocks the loop, and a load failure kills it. | engine.py:843-864, 914-926, 450 | TODO |
| S5 | med | Failed ingestion (no preview/art, bad audio, DB error, no projector) is resubmitted every 5 s for the whole track: Spotify `sp.track`, Deezer, iTunes each time. | engine.py:890-926; ingest.py | TODO |
| S6 | med | Transient failure of the relink check returns the raw ID → false "Manual change" + duplicate ingest. | spotify.py:127-129 | OPEN |
| S7 | med | After restart a playing relinked track is ingested as a duplicate (aliases are memory-only; ingest has no ISRC/title dedupe). | spotify.py:116-118; engine.py:427-450; ingest.py:47 | OPEN |
| S8 | low-med | Stored alias overrode an explicit request for the aliased ID. | spotify.py:114-117 | FIXED ce782bb |
| S9 | high/rare | Token refresh had no timeout (FIXED ce782bb). Still open: `open_browser=True` default means a missing/half-written `.cache` starts an interactive login inside a poll; cache path depends on cwd. | spotify.py:62-65 | part FIXED / OPEN |
| S10 | med | Roomear mode: unvalidated UDP payload reaches `projector.project` in the loop; live embedding never expires; `pickle.loads` on datagrams; bind failure prevents DJ start. | udp_listener.py:45-68; engine.py:589-597 | TODO |
| S11 | low-med | `requested` set only after `start_playback` returns; timeout-after-success leaves it stale and caches the pair as "different". `_relink` dict has no lock. | spotify.py:142-146 | OPEN |
| S12 | low | Device fallback matches only literal `NO_ACTIVE_DEVICE`; pause/seek/volume have none. | spotify.py:155-161 | OPEN (needs real Spotify) |
| S13 | low | `_same_recording({}, {})` was True (FIXED ce782bb). Differing ISRCs for the same recording get no title fallback. | spotify.py:22-37 | part FIXED / OPEN |
| S14 | low | Downloads written straight to final path, trusted on `exists()`; truncated file poisons later ingests. `get_track_metadata` swallows errors silently. | downloader.py:33-63; spotify.py:206 | TODO |
| S15 | low | spotipy logs bearer token at DEBUG (safe at INFO today; pin level). `spotify_login.py` does not parse `export KEY=` lines. Engine logs "Resumed" regardless of result. | — | OPEN |

## Database + pipeline

| ID | Sev | Finding | Where | Status |
|---|---|---|---|---|
| D1 | high | Any DB exception (restart, dropped connection after sleep, pool exhausted) raises through `DatabaseClient` and kills the engine thread. `conn.rollback()` on a dead connection masks the original error. | database.py:138-152; engine.py:355-411 | TODO |
| D2 | high | HNSW is post-filtered: with `ef_search=100`, excluding the 150 nearest (played) or a mood set away from the target returns **0 rows** regardless of LIMIT. Verified by EXPLAIN ANALYZE. Fix: `SET hnsw.iterative_scan = strict_order` (verified returns full result) or exact scan (~1 ms on 5K rows). | database.py:122, 351-394 | TODO |
| D3 | high | Offline pipeline uses scope `user-top-read` with the same `.cache`: running it while the DJ plays overwrites the DJ's token → interactive auth inside `poll_playback`. | pipeline/spotify.py:13-27 | TODO |
| D4 | med | 2 rows `ok` with `embedding_512` but NULL `umap_25d` (`4GpfNpkzSwYfATmZJhVuJB` Dinosaur Jr. "The Lung", `0nsoIRqjLZzfAg5uJfDPsa` The Bats "Miss These Things") and 9 `no_preview` rows are treated as playable/anchorable: `get_all_tracks`, play/queue/override gates check 512D not 25D → target None → no pick, debug log only. | database.py:268-301; app.py:530,549; engine.py:600-602, 964 | TODO |
| D5 | med | = S5 plus: `ingest_track` returns True for ok-without-25D and never repairs; projection failure still marks `ok`. | ingest.py:47-50, 93-98, 130-141 | TODO |
| D6 | med | `run_pipeline` marks `ok` before embeddings are stored (crash → ok rows with no embedding, never retried) and never writes `umap_25d`. | run_pipeline.py:145-152 | OPEN |
| D7 | med | `ingest_playlist` writes embedding and 25D in two transactions; missing projector → `ok` with no 25D, skipped forever. | ingest_playlist.py:430-447 | OPEN |
| D8 | med | `setup_database.py` cannot complete on a fresh machine (steps read FAISS/.npy files no longer produced; never builds 25D). | setup_database.py:99-109 | OPEN |
| D9 | low-med | `docker-compose.yml` publishes 5433 but `DatabaseConfig` hard-codes 5432 with no env override. | docker-compose.yml:10; database.py:34-40 | OPEN |
| D10 | low | Every `_conn()` does `register_vector` + `SET` + commit (3 round trips); `/api/status` does one query per history item per second; `_seed` holds a connection across the Spotify call; `getconn` raises at maxconn. | database.py:144-147; engine.py:457-474 | OPEN |
| D11 | low | = S14; also `OSError`/DB error in the lookup loop aborts the whole pipeline run. | downloader.py; run_pipeline.py:73-111 | OPEN |
| D12 | low | Overwrites without `--force`: NULLs `preview_url` for all `error` rows each run; re-upserts non-ok rows with NULL paths; `migrate.py` bulk-upserts stale SQLite rows over a live table. | run_pipeline.py:48-61; migrate.py:133 | OPEN |
| D13 | low | Mood mask is a snapshot (tracks ingested later never in-mood); set from request threads via `_engine._execute_mood_mask`. | engine; app.py:333,484 | OPEN |
| D14 | low | `update_track_fields` interpolates column names; `search_tracks` has LIMIT without ORDER BY and no LIKE escaping → arbitrary seed. | pipeline/database.py:94-106; database.py:712-721 | OPEN |
| D15 | low | 29 rows have 25D but no 5D/2D (map only). Redirect default `http://localhost:8888/callback` in pipeline/spotify.py:22, ingest_playlist.py:50, config.yaml:5. | — | TODO (redirect) |

Checked OK: pool return/rollback has no leak; queries parameterised; unfiltered HNSW recall 100%; 0 duplicate title+artist groups; `embedding_status` consistent with `embedding_512`; upserts COALESCE vectors.

## MapView / listener runtime

MapView is a subprocess (`Popen` from `/api/mapview/start`); DJ → map by pickled UDP to 127.0.0.1:57001 every tick; click → `data/dj_override.txt` → `engine._check_override` → `on_override`.

| ID | Sev | Finding | Where | Status |
|---|---|---|---|---|
| M1 | high | = C10a (map click on paused DJ). | navigation.py:463-478 | TODO |
| M2 | high | No guard on overrides: clicking again (no feedback for 0–5 s, positions lag ~9.5 s) restarts the track or replaces it; clicking the now-playing cover restarts it. Click uses previous frame's hover, includes near-invisible covers. Explains the two "Click → DJ override" lines 3 s apart. | neighborhood_display.py:679-680, 1012-1023; engine.py:957-969 | TODO (core no-op for same track) / OPEN (map debounce) |
| M3 | high | Per-tick map broadcast does unguarded DB calls in the poll loop → a DB blip in a display feature kills playback. | engine.py:527-551; broadcast.py:33 | TODO |
| M4 | high | MapView/Listener subprocesses never reaped on server exit (no shutdown hook; `start` kills only DJ and UI): orphan keeps window, port 57001 and still controls the DJ; new start dies on EADDRINUSE after API says "started". No lock on start; stop has no kill fallback. | app.py:803-840; start:15-22 | TODO |
| M5 | med | Stale/lost override file: not cleared at startup (stale click plays on next session), non-atomic write, silent `except: pass`. | engine.py:56, 957-969 | TODO |
| M6 | med | Any exception in the MapView loop kills the display (malformed datagram, DB blip in `_try_load_new_track`, GL/PIL error). | run_map.py:156-188 | TODO |
| M7 | med | = S10. | udp_listener.py | TODO |
| M8 | low | `--view umap` cannot run (`MapDisplay.update` lacks title/artist kwargs) and is the last `.npy` reader. | run_map.py:178; map_display.py | OPEN |
| M9 | low | `mapview --input roomear` binds 57002, colliding with the DJ. | run_map.py:130-151 | OPEN |
| M10 | low-med | Listener crashes on empty neighbour result (`track_ids[0]`); `AliasTable.sample()` never called. | runtime/loop.py:137-170, 232 | OPEN |
| M11 | low | `np.argpartition(L2, K)` with K == N raises for tiny libraries. | neighborhood_display.py:391, 445, 481 | OPEN |
| M12 | low | Stale config/dead code: FAISS comments, unread `umap:` section and `pipeline.art_source_size`, ignored `neighborhood.zoom`, `recompute_threshold` documented in 512D but compared in 25D; unused `_sphere_tex`; RoomEar queue never drained. | config.yaml; neighborhood_display.py | OPEN |
| M13 | med? | MapView keeps every cover as RGBA (≈360 KB each → ~1.8 GB at 5K tracks) and never evicts GL textures. Not measured. | neighborhood_display.py:146-282 | OPEN |
| M14 | low-med | UDP protocol is unauthenticated pickle (local only), no version/source. | — | OPEN |
| M15 | low | Tracks added/removed after MapView start are not reflected. | neighborhood_display.py:494-570 | OPEN |

## React UI (`ui/src/App.tsx`)

| ID | Sev | Finding | Where | Status |
|---|---|---|---|---|
| U1 | high | Dead engine: "Now Playing" stays, no controls, no Start box, no error; only a server restart recovers. | App.tsx:439-518; app.py:129-133,195 | TODO |
| U2 | high | UI cannot know whether Spotify is playing (no `is_playing` in status; progress extrapolated unconditionally). `/api/resume` ignores `resume()` result and sets `dj_active=True`. | models.py:96-115; app.py:157-161, 294-296 | TODO |
| U3 | high | Now/Next on a paused DJ: one track then silence / silent no-op. | App.tsx:402-412; app.py:526-563 | TODO |
| U4 | high | Backend unreachable or status 500: UI freezes on last state silently; most buttons throw unhandled rejections; no fetch timeout. | App.tsx:102-140 | TODO |
| U5 | med | HTTP 200 `{"error":...}` ignored by most controls; Start never inspects response and each click builds another engine. | App.tsx:157-208 etc. | TODO |
| U6 | med | "Apply Orbit" reverts within a second and never shows Active (flag cleared by the next poll before the orbit is applied); re-clicking rebuilds the orbit at anchor 0. | App.tsx:133-135, 377, 692-698 | TODO |
| U7 | med | After reload, an active mood/orbit cannot be seen or cleared (editors never hydrated from status). | App.tsx:67-94, 665-787 | TODO |
| U8 | med | Temperature / Set Distance sliders never read the server value. | App.tsx:68-69, 192-208 | TODO |
| U9 | med | Two orbit Clear buttons: the top one clears only the editor and hides the real one. No confirmations. | App.tsx:655-703 | OPEN |
| U10 | med | "DJ Control / Spotify Control" toggle reads as a label but idles the DJ in one click; Pause/Resume conflated with it. | App.tsx:332-339, 611-631 | OPEN (design) |
| U11 | med | No double-click guards on Skip / New Set / Apply / Now / Start. | App.tsx:188-190 etc. | TODO |
| U12 | med | Volume slider fires one Spotify call per drag step, unordered. | App.tsx:303-312 | TODO |
| U13 | low | Seek can jump to a stale position (seekPos not initialised on press). | App.tsx:274-298 | TODO |
| U14 | low-med | `/api/status` does one DB query per history item, polled every second; history list grows all day. | app.py:154 | TODO |
| U15 | low | Unused locals probably break `npm run build`; page title "ui"; missing art returns 200 JSON. | — | OPEN |

## Server (`albart/server/app.py`, `dj.py`, `start`)

| ID | Sev | Finding | Where | Status |
|---|---|---|---|---|
| V1 | high | Seeded start (`POST /api/start {"seed"}`; the UI sends this whenever a seed is typed or an orbit is applied) records the seed in history but never plays it: `Engine._seed` treats any known seed as "continue". No session → UI shows it playing, silence forever. | app.py:255-275; engine.py:431-441; dj.py:101-119 | OPEN (fix interrupts current track) |
| V2 | high | `/api/resume` ignores a failed `resume()` and sets `dj_active=True` → active-looking, silent forever (idle recovery needs `idle_was_playing`). | app.py:289-297 | TODO |
| V3 | high | `update_param` / `request_stop` are lost when they land mid-tick: loop copies `_state` (engine.py:366), does I/O, overwrites at 408. Lost resume → track ends in silence; lost stop → unreachable engine keeps DJing, or two engines after start; also loses the skip/new-set `dj_active=True` reactivation. | engine.py:128-141, 365-409 | TODO |
| V4 | high | Dead engine thread is not restarted and invisible (= root cause + U1); skip/new_set still "work" on the corpse: one track then silence. | app.py:129-133 | TODO |
| V5 | high | `/api/play` and `/api/queue` do not reactivate a paused DJ; `/api/play` ignores `play_track` result; track never enters history while inactive. | app.py:526-563 | TODO |
| V6 | med | `/api/start` stops the running engine before the replacement is built; a failure in `SpotifyClient.create()` (one network blip) kills the working DJ. Old thread never joined; new client forgets the device. | app.py:223-243 | OPEN |
| V7 | med | `playing` = engine thread alive; progress extrapolated while paused; `current_track` = `history[-1]`. | app.py:157-161, 195; models.py:96 | TODO |
| V8 | med | `/api/pause` flips `dj_active` before pausing and ignores failure; `PUT /api/dj_active` after a pause → "DJ Control" on a paused player; `bool("false")` is True. | app.py:283-284, 374-383 | OPEN |
| V9 | high if reached | Mood mask with zero tracks is accepted ("mood applied") and stalls picking; state and mask updated separately; `set_mood_threshold` has no try. | app.py:323-334, 473-487; engine.py:720-775 | TODO |
| V10 | med | `apply_orbit` accepts anchors with no 25D embedding (15 min of no candidates), hides mis-resolution (echoes descriptions, drops unmatched silently). | app.py:733-769; orbit_logic.py:219-236 | TODO (25D filter) / OPEN |
| V11 | med | Claude calls: default 10 min timeout × retries, failures unlogged, fragile reply parsing in `interpret_mood`, model ID hard-coded in 4 places (+ tools/build_clusters.py:90, tools/build_voronoi.py:162). | app.py:402-470, 637-718 | TODO |
| V12 | med (security) | `allow_origins=["*"]` on an unauthenticated control API: any web page open on this Mac can drive the DJ, spawn processes, spend Anthropic credit. Bind is 127.0.0.1 (good). | app.py:94-99 | TODO |
| V13 | low-med | = M4; also `./start` prints "running" without checking; `auto_start()` runs before uvicorn knows the port is free. | app.py:803-842; start | TODO (reaping) |
| V14 | low-med | Errors as HTTP 200; `/api/art` returns 200 JSON for a missing image; handlers re-read `_engine` after the None check. | app.py | OPEN |
| V15 | low | Extractions: `engine.play/pause/resume/stop`; `engine.set_mood` owning mask+state (`StartRequest.mood` / `dj.py --mood` set only text and filter nothing); `effects/claude.py`; pure `build_orbit` (apply/clear lambdas leave `next_pick`, `pending_hop_type`, `orbit_picked` stale → after clear the next track is labelled ORBIT and a NEW SET fires immediately); one `build_engine()` for start/auto_start/dj.py. | — | OPEN |

Checked OK: no path traversal in `/api/art`; no secrets logged; Claude calls never in the poll loop or under a lock; inputs clamped.

## Engine (`albart/engine.py`)

"Confirmed (fakes)" = reproduced by running the real `Engine.run()` with fake DB, playback and clock.

| ID | Sev | Finding | Where | Status |
|---|---|---|---|---|
| E1 | high | Any exception in a tick permanently kills the poll loop (root cause above). Raisers: every DB call, queued action closures, CLAP load, `_udp.start()`, `_seed`. Confirmed (fakes). | engine.py:355-412 | TODO |
| E2 | high | = C3 (failed play at track end stalls forever). Confirmed (fakes). | engine.py:513-516 | TODO |
| E3 | high | Current track unknown and not ingestable (user played a non-library track, ingest failed/slow): `get_embedding_25d(last)` is None → `return state` at debug level every tick → no next track ever. Same at :648, :705. Confirmed (fakes). | engine.py:600-602 | TODO |
| E4 | high | = C4 (exhaustion → one song on repeat; 3-track mood mask played t1,t2,t2,t2…). Confirmed (fakes). | — | TODO |
| E5 | high | Orbit + empty candidates: engine transit path returns without calling logic; orbit burns a step every 5 s, UI shows it moving, silence at track end. Confirmed (fakes, 400 ticks, zero plays). | engine.py:679-680; navigation.py:319-324, 380-383 | TODO (relax) / OPEN (step accounting = C6) |
| E6 | high/med | = V3 (`update_param`/`request_stop` overwritten by the tick's publish). Confirmed (fakes, deterministic interleave). | engine.py:365-409, 978 | TODO |
| E7 | med-high | `skip()`/`new_set()` racing a tick: paused-DJ skip mid-tick → `dj_active` reverts and track missing from history → one track then silence (re-opens 363e154). Orbit with eager pick: skip's track cut after ≤5 s by the old pick. Double-click → two picks, two plays. Confirmed (fakes). | engine.py:148-325 | OPEN (route through action queue — approved rule, larger change) |
| E8 | med | = C7 (poll-initiated transits always 3 steps). Confirmed (fakes). | — | OPEN |
| E9 | med | = V1 (explicit seed never played). Also `auto_start` passes seed=None when Spotify is paused → `_seed` starts a random track: restarting the server while music is paused starts music. | engine.py:431-475; app.py:861-862 | OPEN |
| E10 | med | The three pick-and-play copies differ: artist penalty off in skip/new_set (artists fetched for candidates only); mood mask applied unconditionally there; anchors not excluded in new_set orbit branch; skip in transit with no pick = plain neighbour; `new_set` in orbit uses fixed fraction 0.1, consumes no step, can skip an anchor; no played-reset on empty; play failure reported as "Could not find next track". | engine.py:200-325, 605-680 | OPEN (same refactor as E7) |
| E11 | med | = S4 + S5. | engine.py:864, 907-926 | TODO |
| E12 | low | Map shows the previous track for one tick after each change (stale `BroadcastToMapCommand(old)` after the play). | navigation.py:151,199; engine.py:528-536 | TODO |
| E13 | low | `_check_orbit_arrival` can never fire (2 DB calls per play); unused imports/commands; `_seed` uses `db._conn()` raw SQL and holds a connection across `play_track`; `_check_override` silent except, deletes file before it can be honoured, validates on 512D; `get_mood_in_count` unlocked; `_rng` shared across threads; `run()` never stops UDP listener/executor; module docstring "ONLY writer" is false. | engine.py | OPEN |

Suspicions (need real Spotify): stale poll right after a play makes orbit's eager pick record `monitored_track=old` → next tick cuts the new track after 5–10 s (fix: do not pick while `current != history[-1]`); pausing from the Spotify app in the first 3 s of a track with a pick pending triggers `track_restarted` → DJ plays over the pause.
