"""Find out how Spotify's queue behaves, as groundwork for a queue-ahead DJ.

Today the DJ starts the next track itself just before the current one ends,
which needs a poll every few seconds.  A DJ that cannot poll that often (a
serverless one) would instead hand Spotify the next track through its queue
and let Spotify advance.  This script measures what that would be like.

It PLAYS MUSIC on the active Spotify device and jumps near the end of
tracks; run it with the DJ in Spotify Control (or stopped).  About 3 minutes.

    set -a; source .env; set +a; python3 tools/queue_experiment.py

Questions it answers:
  1. Does Spotify advance to a queued track by itself, and with what gap?
  2. Which ID does it report for a queued track (relinking)?
  3. Does the queue endpoint show what we queued?
  4. Does a direct "play this track" keep or drop what was queued?
  5. Does "next" go to the queued track?
  6. Does a queued track survive pause and resume?
  7. What happens at the end of a track when the queue is empty?
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from albart.effects.database import DatabaseClient, DatabaseConfig  # noqa: E402
from albart.effects.spotify import SpotifyClient  # noqa: E402

T0 = time.monotonic()


def say(text: str) -> None:
    print(f"[{time.monotonic() - T0:6.1f}s] {text}", flush=True)


def uri(track_id: str) -> str:
    return f"spotify:track:{track_id}"


def now_playing(sp) -> tuple:
    """(track id, is_playing, progress_ms, duration_ms, title) or Nones."""
    try:
        pb = sp.current_playback()
    except Exception as e:                       # a failed poll is "no information"
        return ("<poll failed: %s>" % type(e).__name__, None, None, None, None)
    if not pb or not pb.get("item"):
        return (None, bool(pb and pb.get("is_playing")), None, None, None)
    item = pb["item"]
    return (item["id"], bool(pb.get("is_playing")), pb.get("progress_ms") or 0,
            item.get("duration_ms") or 0, item.get("name"))


def queued_ids(sp) -> list[str]:
    try:
        return [t["id"] for t in (sp.queue() or {}).get("queue", [])]
    except Exception as e:
        say(f"  queue read failed: {e}")
        return []


def play(sp, track_id: str, names: dict) -> None:
    sp.start_playback(uris=[uri(track_id)])
    say(f"play  {names[track_id]}  ({track_id})")
    wait_for(sp, lambda s: s[1] and s[2] is not None and s[2] > 300, 10)


def wait_for(sp, condition, seconds: float) -> tuple:
    deadline = time.monotonic() + seconds
    state = now_playing(sp)
    while not condition(state) and time.monotonic() < deadline:
        time.sleep(0.7)
        state = now_playing(sp)
    return state


def jump_to_end(sp, seconds_left: float) -> None:
    _, _, _, duration, _ = now_playing(sp)
    if duration:
        sp.seek_track(max(0, duration - int(seconds_left * 1000)))
        say(f"seek to {seconds_left:.0f} s before the end")


def watch(sp, seconds: float, names: dict) -> list[tuple]:
    """Poll once a second and log every change; returns the samples."""
    samples, last = [], None
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        tid, playing, progress, duration, title = now_playing(sp)
        samples.append((time.monotonic() - T0, tid, playing, progress))
        key = (tid, playing)
        if key != last:
            label = names.get(tid) or title or tid
            say(f"  now: {label}  id={tid} playing={playing} progress={progress}")
            last = key
        time.sleep(1.0)
    return samples


def gap_between(samples: list[tuple], first: str) -> str:
    """How long nothing of ours was audibly playing across a track change."""
    last_first = max((t for t, tid, playing, _ in samples if tid == first and playing), default=None)
    after = [(t, tid, progress) for t, tid, playing, progress in samples
             if tid not in (first, None) and playing and not str(tid).startswith("<")]
    if last_first is None or not after:
        return "no change of track seen"
    t_next, tid, progress = after[0]
    return (f"next track first seen {t_next - last_first:.1f} s after the last sample of the "
            f"old one, already {progress} ms in (so the audible gap is about "
            f"{max(0.0, (t_next - last_first) - progress / 1000):.1f} s or less)")


def pick_tracks(db: DatabaseClient, count: int) -> dict:
    """Library tracks to play: some that have other releases on record."""
    with db._conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT t.track_id, t.artist || ' — ' || t.title,
                          EXISTS (SELECT 1 FROM track_aliases a WHERE a.track_id = t.track_id)
                   FROM tracks t WHERE t.umap_25d IS NOT NULL""")
            rows = cur.fetchall()
    rng = random.Random()
    with_alias = [r for r in rows if r[2]]
    plain = [r for r in rows if not r[2]]
    chosen = rng.sample(with_alias, min(2, len(with_alias))) + rng.sample(plain, count - 2)
    rng.shuffle(chosen)
    return {tid: name + ("  [has other releases]" if alias else "") for tid, name, alias in chosen}


def main() -> None:
    client = SpotifyClient.create()
    sp = client.sp
    devices = (sp.devices() or {}).get("devices", [])
    active = [d for d in devices if d.get("is_active")]
    say("devices: " + ", ".join(f"{d['name']}{' (active)' if d.get('is_active') else ''}"
                                for d in devices) or "none")
    if not active:
        say("No active Spotify device — start something playing in Spotify and run again.")
        return

    names = pick_tracks(DatabaseClient(config=DatabaseConfig()), 7)
    a, b, c, d, e, f, g = names
    relinked = []

    def note_relink(requested: str) -> None:
        tid = now_playing(sp)[0]
        if tid and tid != requested and not str(tid).startswith("<"):
            relinked.append((requested, tid, client._canonical_id({"id": tid})))

    say("── 1+2+3. queue a track, let the current one end ──")
    play(sp, a, names)
    note_relink(a)
    sp.add_to_queue(uri(b))
    say(f"queue {names[b]}  ({b})")
    time.sleep(1.5)
    say(f"  queue endpoint shows ours first: {queued_ids(sp)[:1] == [b]}  (first 3: {queued_ids(sp)[:3]})")
    jump_to_end(sp, 12)
    samples = watch(sp, 28, names)
    say("  RESULT auto-advance: " + gap_between(samples, now_id_of(samples, a)))
    after_b = now_playing(sp)[0]
    say(f"  RESULT reported id for queued track: {after_b}  (asked for {b}; same: {after_b == b})")
    say(f"  queue after advancing still lists it: {b in queued_ids(sp)[:3]}")

    say("── 4. direct play while something is queued ──")
    sp.add_to_queue(uri(c))
    say(f"queue {names[c]}")
    time.sleep(1.5)
    play(sp, d, names)
    time.sleep(1.5)
    kept = c in queued_ids(sp)[:5]
    say(f"  RESULT after a direct play the queued track is still queued: {kept}")
    jump_to_end(sp, 10)
    samples = watch(sp, 24, names)
    say(f"  RESULT after that track ended, playing: {names.get(now_playing(sp)[0], now_playing(sp)[0])}")

    say("── 5. 'next' with a track queued ──")
    sp.add_to_queue(uri(e))
    say(f"queue {names[e]}")
    time.sleep(1.5)
    sp.next_track()
    state = wait_for(sp, lambda s: s[0] == e and s[1], 8)
    time.sleep(1.0)
    state = now_playing(sp)
    say(f"  RESULT after 'next', playing: {names.get(state[0], state[4])}  "
        f"(the queued one: {state[0] == e}; still queued behind it: {queued_ids(sp)[:3]})")

    say("── 6. pause and resume with a track queued ──")
    sp.add_to_queue(uri(f))
    say(f"queue {names[f]}")
    time.sleep(1.5)
    sp.pause_playback()
    say("pause for 12 s")
    time.sleep(12)
    say(f"  while paused, queue shows it: {f in queued_ids(sp)[:3]}")
    sp.start_playback()
    time.sleep(2)
    say(f"  RESULT after resume, queue shows it: {f in queued_ids(sp)[:3]}; "
        f"playing={now_playing(sp)[1]}")
    jump_to_end(sp, 10)
    before = now_playing(sp)[0]
    samples = watch(sp, 22, names)
    say("  RESULT auto-advance after pause/resume: " + gap_between(samples, before))
    after_f = now_playing(sp)[0]
    say(f"  RESULT reported id for queued track: {after_f}  (asked for {f}; same: {after_f == f})")

    say("── 7. end of a track with nothing queued by us ──")
    say(f"  queue now (first 3): {queued_ids(sp)[:3]}")
    jump_to_end(sp, 8)
    samples = watch(sp, 30, names)
    final = now_playing(sp)
    say(f"  RESULT at the end with our queue empty: id={final[0]} playing={final[1]} "
        f"progress={final[2]} title={final[4]}")

    say("── relinking seen ──")
    for requested, reported, canonical in relinked or []:
        say(f"  asked {requested}, Spotify reported {reported}, client maps it to {canonical}")
    if not relinked:
        say("  none of the tracks came back under another ID")
    if g:
        say("done (Spotify is left as the last test left it)")


def fast_watch(sp, seconds: float) -> list[tuple]:
    """Poll as fast as Spotify answers; returns (id, playing) changes."""
    seen, last = [], None
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        tid, playing, progress, _, title = now_playing(sp)
        if (tid, playing) != last:
            seen.append((round(time.monotonic() - T0, 1), title, tid, playing, progress))
            last = (tid, playing)
        time.sleep(0.25)
    return seen


def round_two() -> None:
    """Follow-up questions for building queue-ahead into the DJ.

      8. How late can a track be queued and still be advanced to?
      9. "next" then an immediate direct play: does that clear a queued
         track without it being heard, and leave the direct one playing?
     10. The same when the direct play is the queued track itself.
     11. "next" when Spotify sits stopped at the end with nothing queued.
     12. Which ID is reported for a queued track that Spotify relinks?
    """
    client = SpotifyClient.create()
    sp = client.sp
    names = pick_tracks(DatabaseClient(config=DatabaseConfig()), 9)
    a, b, c, d, e, f, g, h, i = names
    relinks = "4BWJoCEQX9RAJPX26kk1QP"      # came back as its 2025 remaster in round one
    names[relinks] = "Art Pepper — Holiday Flight  [relinks]"

    say("── 8. queue late: about 6 s before the end ──")
    play(sp, a, names)
    jump_to_end(sp, 14)
    time.sleep(7.0)
    left = now_playing(sp)
    sp.add_to_queue(uri(b))
    say(f"queue {names[b]} with about {(left[3] - left[2]) / 1000 - 0.3:.0f} s left")
    samples = watch(sp, 20, names)
    final = now_playing(sp)
    say(f"  RESULT late queue: now id={final[0]} playing={final[1]} (the queued one: {final[0] == b})")
    if final[0] != b:
        say(f"  queue still lists it: {b in queued_ids(sp)[:3]}")
        sp.next_track()
        time.sleep(2)

    say("── 9. queue X, then 'next' + direct play of Y ──")
    play(sp, c, names)
    sp.add_to_queue(uri(d))
    say(f"queue {names[d]} (X)")
    time.sleep(2)
    t = time.monotonic()
    sp.next_track()
    sp.start_playback(uris=[uri(e)])
    say(f"next + play {names[e]} (Y) took {time.monotonic() - t:.2f} s")
    for row in fast_watch(sp, 6):
        say(f"    {row}")
    say(f"  RESULT playing Y: {now_playing(sp)[0] == e}; X still queued: {d in queued_ids(sp)[:5]}")

    say("── 10. queue X, then 'next' + direct play of X itself ──")
    sp.add_to_queue(uri(f))
    say(f"queue {names[f]} (X)")
    time.sleep(2)
    sp.next_track()
    sp.start_playback(uris=[uri(f)])
    for row in fast_watch(sp, 6):
        say(f"    {row}")
    say(f"  RESULT playing X: {now_playing(sp)[0] == f}; X still queued: {f in queued_ids(sp)[:5]}")

    say("── 12. queue a track that relinks, let the current one end ──")
    sp.add_to_queue(uri(relinks))
    say(f"queue {names[relinks]} ({relinks})")
    time.sleep(2)
    jump_to_end(sp, 10)
    watch(sp, 20, names)
    state = now_playing(sp)
    say(f"  RESULT reported id {state[0]} title {state[4]!r} (asked {relinks}; same: {state[0] == relinks})")

    say("── 11. 'next' when stopped at the end with nothing queued ──")
    jump_to_end(sp, 6)
    watch(sp, 14, names)
    say(f"  stopped state: {now_playing(sp)}")
    try:
        sp.next_track()
        say("  'next' accepted")
    except Exception as err:
        say(f"  'next' refused: {str(err)[:160]}")
    time.sleep(2)
    say(f"  after 'next': {now_playing(sp)}")
    try:
        sp.start_playback(uris=[uri(g)])
        time.sleep(2.5)
        say(f"  RESULT direct play afterwards: {now_playing(sp)[0] == g}")
    except Exception as err:
        say(f"  direct play refused: {str(err)[:160]}")
    sp.pause_playback()
    say("done (paused)")


def now_id_of(samples: list[tuple], requested: str) -> str:
    """The ID Spotify actually reports for the first track of a watch."""
    for _, tid, playing, _ in samples:
        if tid and playing:
            return tid
    return requested


if __name__ == "__main__":
    round_two() if "--round2" in sys.argv else main()
