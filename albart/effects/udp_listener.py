"""UDP listener for live audio embeddings from the Listener process.

Runs a background thread that receives pickled embedding dicts.
The engine reads the latest value via ``get_latest()``.
"""

from __future__ import annotations

import logging
import pickle
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# A live embedding older than this is treated as absent.
STALE_AFTER_SECONDS = 30.0
EMBEDDING_DIM = 512


def _valid_embedding(payload) -> Optional[np.ndarray]:
    """The packet's 512D embedding, or None if the packet is malformed.

    The engine projects this array inside the poll loop, so anything that
    is not a finite 512-vector must be rejected here.
    """
    if not isinstance(payload, dict):
        return None
    raw = payload.get("raw")
    if not isinstance(raw, np.ndarray) or raw.shape != (EMBEDDING_DIM,):
        return None
    if not np.issubdtype(raw.dtype, np.floating) or not np.all(np.isfinite(raw)):
        return None
    return raw


@dataclass
class UDPListener:
    """Receives live audio embeddings via UDP.

    NOT frozen — the latest embedding is written by the listener thread
    and read by the engine thread, protected by a Lock.
    """
    port: int = 57002
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _latest_emb: Optional[np.ndarray] = field(default=None, repr=False)
    _latest_top1: Optional[str] = field(default=None, repr=False)
    _latest_time: float = field(default=0.0, repr=False)
    _thread: Optional[threading.Thread] = field(default=None, repr=False)

    def start(self) -> None:
        """Start the background listener thread."""
        if self._thread is not None:
            return

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        except AttributeError:
            pass
        sock.bind(("127.0.0.1", self.port))
        sock.settimeout(1.0)

        def _listen():
            while True:
                try:
                    data, _ = sock.recvfrom(65536)
                    payload = pickle.loads(data)
                    emb = _valid_embedding(payload)
                    if emb is None:
                        logger.debug("Dropped malformed live-audio packet")
                        continue
                    with self._lock:
                        self._latest_emb = emb
                        self._latest_top1 = payload.get("top1")
                        self._latest_time = time.monotonic()
                except socket.timeout:
                    continue
                except Exception as e:
                    logger.debug("Live-audio packet error: %s", e)
                    time.sleep(0.05)  # never spin on a persistent socket error
                    continue

        self._thread = threading.Thread(target=_listen, daemon=True, name="DJ-UDP")
        self._thread.start()
        logger.info("UDP listener started on port %d", self.port)

    def get_latest(self) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Thread-safe read of the latest embedding + top-1 track ID.

        Returns ``(None, None)`` once the sender has been silent for
        ``STALE_AFTER_SECONDS``, so a stopped listener is not mistaken for
        live audio forever.
        """
        with self._lock:
            if time.monotonic() - self._latest_time > STALE_AFTER_SECONDS:
                return None, None
            return self._latest_emb, self._latest_top1
