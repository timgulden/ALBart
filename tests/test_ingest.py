"""Ingestion decisions that need no network, audio or model."""

from __future__ import annotations

import numpy as np

from albart.effects import ingest
from albart.effects.ingest import IngestResult, ingest_track


class StubDB:
    def __init__(self, existing=None, twin=None):
        self.existing, self.twin = existing, twin
        self.stored_25d = {}
        self.aliases = {}
        self.keys_asked = []
        self.upserts = 0

    def get_track_metadata(self, track_id):
        return self.existing

    def get_alias(self, alias_id):
        return self.aliases.get(alias_id)

    def add_alias(self, alias_id, track_id):
        self.aliases[alias_id] = track_id

    def find_recording(self, key, exclude_id):
        self.keys_asked.append(key)
        return self.twin

    def upsert_umap_25d(self, track_id, vec):
        self.stored_25d[track_id] = vec


class StubSp:
    def __init__(self):
        self.calls = 0

    def track(self, track_id):
        self.calls += 1
        return {"id": track_id}


class StubProjector:
    def project(self, emb):
        return np.zeros(25, dtype=np.float32)


def test_another_release_of_a_library_track_is_an_alias_not_a_new_row(monkeypatch):
    monkeypatch.setattr(ingest, "normalize_track",
                        lambda item: {"track_id": item["id"], "title": "Song", "artist": "Artist"})
    monkeypatch.setattr(ingest, "_upsert_track",
                        lambda db, track: (_ for _ in ()).throw(AssertionError("must not store")))
    result = ingest_track("Y", StubSp(), StubDB(twin="X"))
    assert result == IngestResult(True, alias_of="X") and result


def test_embedded_track_missing_from_the_map_is_repaired():
    db = StubDB(existing={"embedding_status": "ok", "umap_25d": None,
                          "embedding_512": np.ones(512, dtype=np.float32)})
    assert ingest_track("T", StubSp(), db, projector=StubProjector())
    assert "T" in db.stored_25d


def test_track_that_cannot_be_placed_on_the_map_is_not_a_success():
    db = StubDB(existing={"embedding_status": "ok", "umap_25d": None,
                          "embedding_512": np.ones(512, dtype=np.float32)})
    assert not ingest_track("T", StubSp(), db, projector=None)


def test_twin_is_matched_by_recording_and_remembered(monkeypatch):
    from albart.effects.ingest import find_library_twin
    monkeypatch.setattr(ingest, "normalize_track", lambda item: {
        "track_id": item["id"], "title": "New Slang - 2021 Remaster", "artist": "The Shins"})
    db, sp = StubDB(twin="X"), StubSp()
    assert find_library_twin("Y", sp, db) == "X"
    assert db.keys_asked == ["new slang | the shins"]
    assert db.aliases == {"Y": "X"}
    # Next time it is a known alias: no Spotify call, no search.
    assert find_library_twin("Y", sp, db) == "X"
    assert sp.calls == 1 and len(db.keys_asked) == 1


def test_twin_check_uses_the_track_object_it_is_given(monkeypatch):
    from albart.effects.ingest import find_library_twin
    monkeypatch.setattr(ingest, "normalize_track",
                        lambda item: {"track_id": item["id"], "title": "T", "artist": "A"})
    sp = StubSp()
    find_library_twin("Y", sp, StubDB(), item={"id": "Y"})
    assert sp.calls == 0
