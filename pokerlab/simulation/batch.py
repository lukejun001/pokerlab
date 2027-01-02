"""Splits a run into fixed-size chunks and executes them on one or more workers.

Chunk boundaries depend only on ``hands`` and ``chunk_size``, and results are
merged in chunk order, so the worker count never changes the numbers.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from pokerlab.analysis.statistics import StatsCollector
from pokerlab.history.profiles import ProfileSet
from pokerlab.simulation.configurations import SimulationConfig
from pokerlab.simulation.controller import ChunkResult, run_chunk


class StalledWorkerError(RuntimeError):
    pass


@dataclass
class BatchResult:
    config: SimulationConfig
    stats: StatsCollector
    elapsed: float
    workers: int
    chunks: int
    chunk_lineups: list[dict[int, str]]
    profiles: ProfileSet | None = None  # when config.collect_profiles
    diagnostics: dict[str, dict[str, float]] = field(default_factory=dict)  # agent id -> summed counters

    @property
    def hands(self) -> int:
        return self.stats.table.hands


_BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def worker_pool(workers: int, initializer=None, initargs=()):
    """Spawned process pool with one BLAS thread per worker: the solver's matrix products are small, and
    a thread pool in every worker oversubscribes the CPU. Workers read these variables when numpy loads."""
    threads = {var: os.environ.get(var) for var in _BLAS_THREAD_VARS}
    for var in _BLAS_THREAD_VARS:
        os.environ.setdefault(var, "1")
    try:
        return mp.get_context("spawn").Pool(workers, initializer, initargs)
    finally:
        for var, value in threads.items():
            if value is None:
                os.environ.pop(var, None)


def chunk_plan(hands: int, chunk_size: int) -> list[tuple[int, int, int]]:
    """``(chunk_index, first_hand, hand_count)`` for every chunk."""
    return [(i, start, min(chunk_size, hands - start)) for i, start in enumerate(range(0, hands, chunk_size))]


LOG_EVERY = 300.0  # seconds between two lines about the same chunk in a log file


def _job(args: tuple[SimulationConfig, int, int, int, str | None], tick=None) -> ChunkResult:
    config, index, start, count, log_dir = args
    return run_chunk(config, index, start, count, log_dir, tick)


_played = None  # in a worker process: the hands all workers have played, shared with the process that waits


def _share(counter) -> None:
    global _played
    _played = counter


def _counted_job(args: tuple[SimulationConfig, int, int, int, str | None]) -> ChunkResult:
    said = 0

    def tick(hands: int) -> None:
        nonlocal said
        with _played.get_lock():
            _played.value += hands - said
        said = hands

    result = _job(args, tick)
    tick(result.hands)
    return result


def run_batch(config: SimulationConfig, progress: bool = True, log_dir: str | Path | None = None) -> BatchResult:
    plan = chunk_plan(config.hands, config.chunk_size)
    workers = config.workers or os.cpu_count() or 1
    workers = max(1, min(workers, len(plan)))
    jobs = [(config, i, start, count, str(log_dir) if log_dir else None) for i, start, count in plan]

    total_hands = config.hands * (config.players if config.duplicate else 1)
    stats = StatsCollector(big_blind=config.big_blind)
    lineups: list[dict[int, str]] = []
    profiles = ProfileSet() if config.collect_profiles else None
    diagnostics: dict[str, dict[str, float]] = {}
    started = time.perf_counter()
    done_hands = 0
    last_report = started

    def report(hands: int, every: float) -> None:
        nonlocal last_report
        now = time.perf_counter()
        if not progress or (now - last_report <= every and done_hands < total_hands):
            return
        last_report = now
        rate = hands / max(now - started, 1e-9)
        eta = (total_hands - hands) / rate if rate else 0
        # A carriage return redraws the line in a terminal; in a log file each update is its own line.
        interactive = sys.stderr.isatty()
        print(
            f"{chr(13) if interactive else ''}  {hands:,}/{total_hands:,} hands  "
            f"{rate:,.2f} hands/s  ETA {eta:,.0f}s   ",
            end="" if interactive else "\n", file=sys.stderr, flush=True,
        )

    between = 2 if sys.stderr.isatty() else LOG_EVERY  # a chunk can take an hour where bots solve

    def tick(hands: int) -> None:
        if hands:
            report(done_hands + hands, between)

    def absorb(result: ChunkResult, counter=None) -> None:
        nonlocal done_hands
        stats.merge(result.stats)
        if profiles is not None and result.profiles is not None:
            profiles.merge(result.profiles)
        for agent_id, counters in result.diagnostics.items():
            totals = diagnostics.setdefault(agent_id, {})
            for key, value in counters.items():
                totals[key] = totals.get(key, 0.0) + value
        lineups.append(result.seat_agents)
        done_hands += result.hands
        report(counter.value if counter else done_hands, 2)

    if workers == 1:
        for job in jobs:
            absorb(_job(job, tick if progress else None))
    else:
        counter = mp.get_context("spawn").Value("q", 0)
        with worker_pool(workers, _share, (counter,)) as pool:
            results = pool.imap(_counted_job, jobs, chunksize=1)
            for _ in jobs:
                since = time.perf_counter()
                while True:
                    try:
                        result = results.next(timeout=min(between, config.chunk_timeout_s))
                        break
                    except mp.TimeoutError:
                        if time.perf_counter() - since >= config.chunk_timeout_s:
                            pool.terminate()
                            raise StalledWorkerError(
                                f"a chunk produced no result within {config.chunk_timeout_s}s; worker appears stalled"
                            ) from None
                        report(counter.value, between)
                absorb(result, counter)
    if progress:
        print(file=sys.stderr)

    return BatchResult(
        config=config,
        stats=stats,
        elapsed=time.perf_counter() - started,
        workers=workers,
        chunks=len(plan),
        chunk_lineups=lineups,
        profiles=profiles,
        diagnostics=diagnostics,
    )
