"""Groups of similar hands ("buckets") for the six-handed blueprint.

Preflop every one of the 169 classes is its own bucket. On the river a hand is
described by the share of all possible hands it beats. On the flop and turn it
is described by the distribution of that share over the cards to come, so a
flush draw and a weak pair with the same average equity land in different
buckets. Flop and turn buckets are k-means clusters of those distributions
(compared as cumulative histograms, so near misses count as near).

Buckets are numbered from weak to strong. The cluster centres for 80 buckets a street are stored in
``data/buckets.npz``, others (at most 250) in ``data/buckets_N.npz``; build them with
``python -m pokerlab.solver.abstraction --buckets N``. A strategy says how many it uses.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from numba import njit, prange

from pokerlab.solver.compiled import _score7
from pokerlab.solver.preflop import CLASSES
from pokerlab.solver.ranges import _CARD1, _CARD2, combo_classes

DATA = Path(__file__).parent / "data" / "buckets.npz"
BINS = 12  # points of the cumulative histogram; finer near the top, where big pots are decided
EDGES = 1 - np.linspace(1, 0, BINS + 1)[:-1] ** 1.5
RIVER_BUCKETS = 80


@lru_cache(maxsize=1)
def preflop_buckets() -> np.ndarray:
    index = {c: i for i, c in enumerate(CLASSES)}
    return np.array([index[c] for c in combo_classes()], dtype=np.uint8)


@njit(cache=True)
def _shares(c1, c2, board, out):
    """Share of all live hands each hand beats (ties half) on a full board; -1 if it collides.

    Without a flush a hand's value depends only on its two ranks, so those are evaluated once
    per pair of ranks; only hands that complete a flush are evaluated one by one.
    """
    counts, suits, suit_counts = np.zeros(13, np.int64), np.zeros(4, np.int64), np.zeros(4, np.int64)
    dead = np.zeros(52, np.bool_)
    for c in board:
        dead[c] = True
        counts[c >> 2] += 1
        suits[c & 3] |= 1 << (c >> 2)
        suit_counts[c & 3] += 1
    none = np.zeros(4, np.int64)
    flush = -1
    for s in range(4):
        if suit_counts[s] >= 3:
            flush = s
    values = np.empty(91 + 1326, np.int64)  # one per kind of hand
    size = np.zeros(91 + 1326, np.int64)
    kind = np.empty(len(c1), np.int64)
    kinds = 0
    for a in range(13):
        for b in range(a, 13):
            counts[a] += 1
            counts[b] += 1
            values[kinds] = _score7(counts, none, none) if counts[a] <= 4 and counts[b] <= 4 else -1
            counts[a] -= 1
            counts[b] -= 1
            kinds += 1
    live = 0
    for h in range(len(c1)):
        x, y = c1[h], c2[h]
        if dead[x] or dead[y]:
            kind[h] = -1
            continue
        live += 1
        a, b = min(x >> 2, y >> 2), max(x >> 2, y >> 2)
        kind[h] = a * 13 - a * (a - 1) // 2 + b - a
        if flush >= 0:
            mine = int(x & 3 == flush) + int(y & 3 == flush)
            if suit_counts[flush] + mine >= 5:
                for c in (x, y):
                    counts[c >> 2] += 1
                    suits[c & 3] |= 1 << (c >> 2)
                    suit_counts[c & 3] += 1
                values[kinds] = _score7(counts, suits, suit_counts)
                for c in (x, y):
                    counts[c >> 2] -= 1
                    suits[c & 3] &= ~(1 << (c >> 2))
                    suit_counts[c & 3] -= 1
                kind[h] = kinds
                kinds += 1
        size[kind[h]] += 1
    order = np.argsort(values[:kinds])
    share = np.empty(kinds, np.float32)
    below = i = 0
    while i < kinds:
        j, tied = i, 0
        while j < kinds and values[order[j]] == values[order[i]]:
            tied += size[order[j]]
            j += 1
        for t in range(i, j):
            share[order[t]] = (2 * below + tied) / (2 * live)
        below += tied
        i = j
    for h in range(len(c1)):
        out[h] = share[kind[h]] if kind[h] >= 0 else -1


@njit(cache=True)
def river_bucket(share, buckets):
    """Bucket of a river percentile; the strongest buckets hold fewer hands."""
    x = 0.4 * share + 0.6 * share ** 3
    return min(int(x * buckets), buckets - 1)


@njit(cache=True)
def _features(c1, c2, board, edges):
    """Cumulative histogram of river percentiles over every runout, ``(combos, BINS)``."""
    n = len(c1)
    seen = np.zeros(52, np.bool_)
    for c in board:
        seen[c] = True
    live = np.array([c for c in range(52) if not seen[c]])
    need = 5 - len(board)
    boards = np.empty((len(live) if need == 1 else len(live) * (len(live) - 1) // 2, 5), np.int64)
    k = 0
    for i in range(len(live)):
        if need == 1:
            boards[k, :4], boards[k, 4] = board, live[i]
            k += 1
        else:
            for j in range(i + 1, len(live)):
                boards[k, :3], boards[k, 3], boards[k, 4] = board, live[i], live[j]
                k += 1
    out, count = np.zeros((n, len(edges)), np.float32), np.zeros(n, np.float32)
    share = np.empty(n, np.float32)
    for k in range(len(boards)):
        _shares(c1, c2, boards[k], share)
        for h in range(n):
            s = share[h]
            if s < 0:
                continue
            count[h] += 1
            for e in range(len(edges)):
                if s < edges[e]:
                    break
                out[h, e] += 1
    for h in range(n):
        if count[h]:
            out[h] /= count[h]
    return out, count


@njit(cache=True)
def _nearest(x, centres):
    best, where = np.float32(1e9), 0
    for k in range(len(centres)):
        d = np.float32(0)
        for i in range(len(x)):
            d += (x[i] - centres[k, i]) ** 2
        if d < best:
            best, where = d, k
    return where


@njit(cache=True)
def _assign(c1, c2, board, edges, centres, out):
    x, count = _features(c1, c2, board, edges)
    for h in range(len(c1)):
        out[h] = _nearest(x[h], centres) if count[h] else 255


@njit(cache=True, parallel=True)
def assign_boards(c1, c2, boards, edges, centres):
    """Buckets of all 1326 combos on many flops or turns (255: the hand collides with the board)."""
    out = np.empty((len(boards), len(c1)), np.uint8)
    for k in prange(len(boards)):
        _assign(c1, c2, boards[k], edges, centres, out[k])
    return out


@njit(cache=True)
def _assign_river(c1, c2, board, buckets, out):
    share = np.empty(len(c1), np.float32)
    _shares(c1, c2, board, share)
    for h in range(len(c1)):
        out[h] = 255 if share[h] < 0 else river_bucket(share[h], buckets)


@njit(cache=True, parallel=True)
def river_boards(c1, c2, boards, buckets):
    out = np.empty((len(boards), len(c1)), np.uint8)
    for k in prange(len(boards)):
        _assign_river(c1, c2, boards[k], buckets, out[k])
    return out


@njit(cache=True, parallel=True)
def _labels(x, centres):
    label = np.empty(len(x), np.int64)
    for i in prange(len(x)):
        label[i] = _nearest(x[i], centres)
    return label


@njit(cache=True)
def _lloyd(x, label, centres):
    """One k-means step: new centres, and the mean squared distance to the old ones."""
    new, size, error = np.zeros(centres.shape), np.zeros(len(centres)), 0.0
    for i in range(len(x)):
        size[label[i]] += 1
        for j in range(x.shape[1]):
            new[label[i], j] += x[i, j]
            error += (x[i, j] - centres[label[i], j]) ** 2
    for k in range(len(centres)):
        far = np.random.randint(len(x))  # an empty cluster restarts at a random hand
        for j in range(x.shape[1]):
            new[k, j] = new[k, j] / size[k] if size[k] else x[far, j]
    return new.astype(np.float32), error / len(x)


@njit(cache=True, parallel=True)
def _board_features(c1, c2, boards, edges):
    x = np.empty((len(boards), len(c1), len(edges)), np.float32)
    count = np.empty((len(boards), len(c1)), np.float32)
    for k in prange(len(boards)):
        x[k], count[k] = _features(c1, c2, boards[k], edges)
    return x, count


def fit_centres(street_cards: int, buckets: int, boards: int, seed: int = 0, steps: int = 40) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sample = np.array([np.sort(rng.choice(52, street_cards, replace=False)) for _ in range(boards)], dtype=np.int64)
    x, count = _board_features(_CARD1, _CARD2, sample, EDGES)
    x = x[count > 0]
    order = np.argsort(x.sum(axis=1))  # start from evenly spaced strengths
    centres = x[order[np.linspace(0, len(x) - 1, buckets).astype(int)]].copy()
    for _ in range(steps):
        centres, error = _lloyd(x, _labels(x, centres), centres)
    print(f"{street_cards} cards: {len(x):,} hands, {buckets} buckets, rms distance {error ** 0.5:.3f}", flush=True)
    return centres[np.argsort(centres.sum(axis=1))]


@lru_cache(maxsize=4)
def _load(path: Path) -> dict[int, np.ndarray]:
    with np.load(path) as f:
        return {3: f["flop"], 4: f["turn"]}


def centres_path(buckets: int = RIVER_BUCKETS) -> Path:
    return DATA if buckets == RIVER_BUCKETS else DATA.with_name(f"buckets_{buckets}.npz")


def load_centres(buckets: int = RIVER_BUCKETS) -> dict[int, np.ndarray]:
    return _load(centres_path(buckets))


def bucket_sizes(buckets: int = RIVER_BUCKETS) -> tuple[int, int, int, int]:
    centres = load_centres(buckets)
    return len(CLASSES), len(centres[3]), len(centres[4]), buckets


@lru_cache(maxsize=512)
def board_buckets(board: tuple[int, ...], buckets: int = RIVER_BUCKETS) -> np.ndarray:
    """Bucket of every combo on one board (255 where it collides). Runs on one thread, unlike the batch versions."""
    if not board:
        return preflop_buckets()
    cards, out = np.array(sorted(board), dtype=np.int64), np.empty(len(_CARD1), np.uint8)
    if len(board) == 5:
        _assign_river(_CARD1, _CARD2, cards, buckets, out)
    else:
        _assign(_CARD1, _CARD2, cards, EDGES, load_centres(buckets)[len(board)], out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and store the flop and turn buckets.")
    parser.add_argument("--buckets", type=int, default=80)
    args = parser.parse_args()
    if not 2 <= args.buckets <= 250:
        parser.error("2 to 250 buckets: they are stored in one byte, and 255 marks a hand that cannot be held")
    flop = fit_centres(3, args.buckets, 400, seed=1)
    turn = fit_centres(4, args.buckets, 600, seed=2)
    np.savez_compressed(centres_path(args.buckets), flop=flop, turn=turn)


if __name__ == "__main__":
    main()
