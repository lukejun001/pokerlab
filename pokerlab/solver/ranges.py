"""Hold'em hand ranges over the 1326 two-card combos, and equity matrices.

A range is a numpy vector of 1326 weights (one per combo, ``COMBOS[i]``).
``equity_matrices`` returns, for two lists of combos on a board, the equity of
each row combo against each column combo (ties count half) and a mask of pairs
that can coexist (no shared card). On the river the equity is exact; with
cards to come it averages over runouts (all of them on the turn, a seeded
sample on the flop).
"""

from __future__ import annotations

import random
from functools import lru_cache
from itertools import combinations

import numpy as np

from pokerlab.agents.preflop import hand_class
from pokerlab.engine.cards import evaluate

COMBOS: tuple[tuple[int, int], ...] = tuple(combinations(range(52), 2))
NUM_COMBOS = len(COMBOS)  # 1326
COMBO_INDEX: dict[tuple[int, int], int] = {c: i for i, c in enumerate(COMBOS)}
_CARD1 = np.array([c[0] for c in COMBOS])
_CARD2 = np.array([c[1] for c in COMBOS])


def combo_index(cards: tuple[int, int]) -> int:
    a, b = cards
    return COMBO_INDEX[(a, b) if a < b else (b, a)]


def card_mask(cards) -> np.ndarray:
    """True for combos that do not contain any of ``cards``."""
    cards = list(cards)
    if not cards:
        return np.ones(NUM_COMBOS, dtype=bool)
    dead = np.zeros(52, dtype=bool)
    dead[cards] = True
    return ~(dead[_CARD1] | dead[_CARD2])


@lru_cache(maxsize=1)
def combo_classes() -> tuple[str, ...]:
    """The 169-class label (``AKs``, ``TT``, ``72o``) of every combo."""
    return tuple(hand_class(c) for c in COMBOS)


def expand_classes(class_weights: dict[str, float]) -> np.ndarray:
    """Range over combos from per-class weights (missing classes get 0)."""
    return np.array([class_weights.get(label, 0.0) for label in combo_classes()], dtype=float)


def conflict_free(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """``V[i, j]`` is True when combos ``rows[i]`` and ``cols[j]`` share no card."""
    r1, r2 = _CARD1[rows][:, None], _CARD2[rows][:, None]
    c1, c2 = _CARD1[cols][None, :], _CARD2[cols][None, :]
    return (r1 != c1) & (r1 != c2) & (r2 != c1) & (r2 != c2)


def _strengths(combos: np.ndarray, board: tuple[int, ...]) -> np.ndarray:
    """Evaluator value per combo on a full five-card board (-1 if a card collides)."""
    board_set = set(board)
    out = np.empty(len(combos), dtype=np.int64)
    for k, i in enumerate(combos):
        a, b = COMBOS[i]
        out[k] = -1 if a in board_set or b in board_set else evaluate((a, b, *board))
    return out


def runouts(board: tuple[int, ...], samples: int = 60, seed: int = 0) -> list[tuple[int, ...]]:
    """Remaining board cards to deal: all on the turn, a seeded sample on the flop."""
    need = 5 - len(board)
    live = [c for c in range(52) if c not in board]
    if need == 0:
        return [()]
    if need == 1:
        return [(c,) for c in live]
    everything = list(combinations(live, need))
    if len(everything) <= samples:
        return everything
    return random.Random(f"runouts-{seed}-{board}").sample(everything, samples)


def equity_matrices(rows: np.ndarray, cols: np.ndarray, board: tuple[int, ...],
                    samples: int = 60, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``(E, V)``: equity of ``rows[i]`` vs ``cols[j]`` (0..1) and the conflict-free mask."""
    valid = conflict_free(rows, cols)
    union = np.union1d(rows, cols)
    pos = {c: k for k, c in enumerate(union)}
    ri = np.array([pos[c] for c in rows])
    ci = np.array([pos[c] for c in cols])
    extras = runouts(board, samples, seed)
    twice_wins = np.zeros(valid.shape, dtype=np.int16 if len(extras) < 16000 else np.int32)
    live_r = np.empty((len(rows), len(extras)))
    live_c = np.empty((len(cols), len(extras)))
    for k, extra in enumerate(extras):
        s = _strengths(union, board + extra)
        ok = s >= 0
        rank = np.searchsorted(np.unique(s[ok]), s).astype(np.int16)
        # Hands that collide with the runout never count: -1 can beat nothing, 32000 be beaten by nothing.
        rr = np.where(ok[ri], rank[ri], -1).astype(np.int16)[:, None]
        rc = np.where(ok[ci], rank[ci], 32000).astype(np.int16)[None, :]
        twice_wins += rr > rc
        twice_wins += rr >= rc
        live_r[:, k], live_c[:, k] = ok[ri], ok[ci]
    counts = live_r @ live_c.T  # runouts in which both hands are live
    with np.errstate(invalid="ignore", divide="ignore"):
        equity = np.where(counts > 0, twice_wins / np.maximum(2 * counts, 1), 0.5)
    return equity * valid, valid
