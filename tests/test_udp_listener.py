"""Tests for the live-audio packet validation (no sockets)."""

import numpy as np

from albart.effects.udp_listener import UDPListener, _valid_embedding


def test_accepts_a_512d_float_vector():
    emb = np.zeros(512, dtype=np.float32)
    assert _valid_embedding({"raw": emb}) is emb


def test_rejects_anything_else():
    assert _valid_embedding("not a dict") is None
    assert _valid_embedding({}) is None
    assert _valid_embedding({"raw": [0.0] * 512}) is None
    assert _valid_embedding({"raw": np.zeros(25, dtype=np.float32)}) is None
    assert _valid_embedding({"raw": np.zeros((2, 512), dtype=np.float32)}) is None
    assert _valid_embedding({"raw": np.full(512, np.nan, dtype=np.float32)}) is None
    assert _valid_embedding({"raw": np.zeros(512, dtype=np.int64)}) is None


def test_live_embedding_expires(monkeypatch):
    import albart.effects.udp_listener as mod
    now = [100.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: now[0])
    listener = UDPListener()
    listener._latest_emb = np.zeros(512, dtype=np.float32)
    listener._latest_time = 100.0
    assert listener.get_latest()[0] is not None
    now[0] = 100.0 + mod.STALE_AFTER_SECONDS + 1
    assert listener.get_latest() == (None, None)
