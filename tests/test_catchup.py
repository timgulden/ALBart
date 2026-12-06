"""Library catch-up: what gets ingested, and that nothing can go wrong loudly."""

from __future__ import annotations

from albart.effects.catchup import new_track_ids, run_catchup
from albart.effects.ingest import IngestResult
from albart.pipeline.spotify import fetch_history_tracks


def _run(history, known, ingest, stop=lambda: False):
    reports = []
    status = run_catchup(lambda: history, lambda: set(known), ingest, stop, reports.append)
    return status, reports


def test_only_tracks_without_a_row_are_new():
    assert new_track_ids(["a", "b", "c"], {"b"}) == ["a", "c"]


def test_ingests_new_tracks_and_counts_outcomes():
    outcomes = {"a": IngestResult(True), "c": IngestResult(True, alias_of="b"),
                "d": IngestResult(False)}
    ingested = []

    def ingest(tid):
        ingested.append(tid)
        return outcomes[tid]

    status, reports = _run(["a", "b", "c", "d"], {"b"}, ingest)
    assert ingested == ["a", "c", "d"]
    assert status == {"state": "finished", "new": 3, "done": 3, "added": 1,
                      "already_had": 1, "failed": 1}
    assert reports[0]["state"] == "reading" and reports[-1]["state"] == "finished"


def test_nothing_new_finishes_without_ingesting():
    status, _ = _run(["a"], {"a"}, lambda tid: 1 / 0)
    assert status["state"] == "finished" and status["new"] == 0


def test_one_failing_track_does_not_end_the_catchup():
    def ingest(tid):
        if tid == "a":
            raise RuntimeError("download failed")
        return IngestResult(True)

    status, _ = _run(["a", "b"], set(), ingest)
    assert status["failed"] == 1 and status["added"] == 1 and status["state"] == "finished"


def test_stops_when_the_engine_stops():
    seen = []
    status, _ = _run(["a", "b", "c"], set(), lambda tid: seen.append(tid) or IngestResult(True),
                     stop=lambda: len(seen) >= 1)
    assert seen == ["a"] and status["state"] == "stopped"


def test_failure_to_read_history_is_contained():
    def boom():
        raise ConnectionError("spotify down")

    reports = []
    status = run_catchup(boom, set, lambda tid: None, lambda: False, reports.append)
    assert status["state"] == "failed"


class FakeHistorySp:
    """Top tracks are ranked by affinity: new tracks sit deep in the list."""

    def __init__(self, tops, recent=(), fail_range=None):
        self.tops, self.recent, self.fail_range = tops, recent, fail_range

    def current_user_recently_played(self, limit):
        return {"items": [{"track": {"id": t}} for t in self.recent]}

    def current_user_top_tracks(self, limit, offset, time_range):
        if time_range == self.fail_range:
            raise ConnectionError("reset")
        ids = self.tops.get(time_range, [])
        page = ids[offset:offset + limit]
        more = offset + limit < len(ids)
        return {"items": [{"id": t} for t in page], "next": "more" if more else None}


def test_history_is_read_to_the_end_not_until_a_known_page():
    long_term = [f"old{i}" for i in range(120)] + ["new-deep"]
    sp = FakeHistorySp({"long_term": long_term, "short_term": ["s1"]}, recent=["r1", "s1"])
    tracks = fetch_history_tracks(sp)
    ids = list(tracks)
    assert tracks["r1"] == {"id": "r1"}   # the track objects are kept: no second lookup
    assert ids[:2] == ["r1", "s1"]            # most recent evidence first, no duplicates
    assert "new-deep" in ids and len(ids) == 123


def test_one_source_failing_keeps_the_others():
    sp = FakeHistorySp({"long_term": ["a"], "short_term": ["b"]}, fail_range="medium_term")
    assert set(fetch_history_tracks(sp)) == {"a", "b"}
