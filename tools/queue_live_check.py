"""Live check of queue-ahead against the running DJ.

PLAYS MUSIC and takes about four minutes: starts the DJ with a skip, jumps
near the end of tracks to watch Spotify change track by itself twice, then
skips and starts a new set while a pick is queued, and pauses at the end.
Read the server log alongside ("Queued next:", "▶  QUEUED →").

    python3 tools/queue_live_check.py
"""
import json
import time
import urllib.request

API = "http://127.0.0.1:8765/api"
T0 = time.time()


def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.load(r)


def status():
    d = call("GET", "/status")
    c = d.get("current_track") or {}
    return (c.get("track_id"), f"{c.get('artist')} — {c.get('title')}", d.get("spotify_playing"),
            d.get("progress_ms"), d.get("duration_ms"), d.get("dj_active"), len(d.get("history", [])))


def say(text):
    print(f"[{time.time() - T0:6.1f}s] {text}", flush=True)


def wait_change(track_id, seconds):
    end = time.time() + seconds
    while time.time() < end:
        s = status()
        if s[0] != track_id and s[2]:
            return s
        time.sleep(1)
    return status()


def near_end(seconds_left):
    for _ in range(10):
        s = status()
        if s[4] and s[2]:
            break
        time.sleep(1)
    call("PUT", "/seek", {"position_ms": s[4] - seconds_left * 1000})
    say(f"seek to {seconds_left} s before the end of {s[1]}")
    return s[0]


say(f"before: {status()}")
say(f"skip → {call('POST', '/skip')}")
time.sleep(6)

say("── 1. let a track end: Spotify should change track by itself ──")
tid = near_end(28)
s = wait_change(tid, 50)
say(f"now: {s[1]}  progress={s[3]}  history={s[6]}")

say("── 2. again, to see two handovers in a row ──")
time.sleep(6)
tid = near_end(28)
s = wait_change(tid, 50)
say(f"now: {s[1]}  progress={s[3]}  history={s[6]}")

say("── 3. skip while the next pick is already queued ──")
time.sleep(6)
tid = near_end(26)
time.sleep(14)                       # the pick is queued by now, ~12 s left
say(f"skip → {call('POST', '/skip')}")
time.sleep(4)
s = status()
say(f"now: {s[1]}  progress={s[3]}  history={s[6]}")
say("   letting it play 25 s to see nothing else cuts in")
time.sleep(25)
s2 = status()
say(f"still: {s2[1]}  progress={s2[3]}  same track: {s2[0] == s[0]}")

say("── 4. new set while a pick is queued ──")
tid = near_end(26)
time.sleep(14)
say(f"new set → {call('POST', '/new_set')}")
time.sleep(4)
s = status()
say(f"now: {s[1]}  progress={s[3]}  history={s[6]}")
time.sleep(20)
s2 = status()
say(f"still: {s2[1]}  same track: {s2[0] == s[0]}")

say(f"pause → {call('POST', '/pause')}")
say(f"after: {status()}")
