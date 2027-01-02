"""Several cores for one solve: the cards that can come next are worked out side by side.

Made for a program that runs one table, where a decision may take seconds. Simulations use one core in each
of many processes instead. It changes the speed, not the play."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

BLOCKS = 16  # the river cards are split into this many parts, however many cores there are, so that the sums are the same
_pool: ThreadPoolExecutor | None = None
_kept = threading.local()


def use_threads(threads: int) -> None:
    """Work on this many cards at a time in this process."""
    global _pool
    if _pool:
        _pool.shutdown()
    _pool = ThreadPoolExecutor(threads) if threads > 1 else None


def busy() -> bool:
    return _pool is not None


def each(work: Callable, items: Iterable) -> Iterable:
    """The results in order. ``work`` must spend its time in compiled code that lets go of the interpreter."""
    return (_pool.map if _pool else map)(work, items)


def scratch(size: int) -> np.ndarray:
    """Work memory of this thread, kept from call to call: asking the system for fresh memory every time took as long as the solving."""
    work = getattr(_kept, "work", None)
    if work is None or len(work) < size:
        work = _kept.work = np.empty(size, np.float32)
    return work
