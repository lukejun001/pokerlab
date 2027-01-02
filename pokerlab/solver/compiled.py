"""Compiled inner loops for the solvers (numba, cached on disk after the first run).

Everything here works on flat arrays; the solver classes own the data and the
meaning. Hands are the last axis of strategy arrays (so tree operations
vectorize over hands) and the first axis of terminal reach matrices (so
showdowns vectorize over terminals).
"""

from __future__ import annotations

import numpy as np
from numba import njit

DECISION_KIND, FOLD_KIND, LEAF_KIND = 0, 1, 2
TRAIN, AVERAGE, BEST = 0, 1, 2


# --- hand strength --------------------------------------------------------------

@njit(cache=True)
def _straight_high(mask):
    """Highest rank (0-12) of a straight in a 13-bit rank mask, or -1 (3 is the wheel)."""
    for high in range(12, 3, -1):
        if (mask >> (high - 4)) & 31 == 31:
            return high
    return 3 if mask & 0b1000000001111 == 0b1000000001111 else -1


@njit(cache=True)
def _top(mask, n):
    """The ``n`` highest ranks of a mask as base-13 digits."""
    out = 0
    for r in range(12, -1, -1):
        if n == 0:
            break
        if (mask >> r) & 1:
            out = out * 13 + r
            n -= 1
    return out


@njit(cache=True)
def _score7(counts, suits, suit_counts):
    """Order-preserving value of a seven-card hand from its rank counts and suit masks."""
    base = 13 ** 5
    ranks = quads = trips = pairs = 0
    for r in range(13):
        c = counts[r]
        if c:
            ranks |= 1 << r
            if c == 4:
                quads |= 1 << r
            elif c == 3:
                trips |= 1 << r
            elif c == 2:
                pairs |= 1 << r
    for s in range(4):
        if suit_counts[s] >= 5:  # a seven-card hand with a flush has no quads or full house
            high = _straight_high(suits[s])
            if high >= 0:
                return 8 * base + high
            return 5 * base + _top(suits[s], 5)
    if quads:
        q = _top(quads, 1)
        return 7 * base + q * 13 + _top(ranks & ~(1 << q), 1)
    if trips:
        t = _top(trips, 1)
        rest = (trips & ~(1 << t)) | pairs
        if rest:
            return 6 * base + t * 13 + _top(rest, 1)
    high = _straight_high(ranks)
    if high >= 0:
        return 4 * base + high
    if trips:
        t = _top(trips, 1)
        return 3 * base + t * 169 + _top(ranks & ~(1 << t), 2)
    if pairs:
        a = _top(pairs, 1)
        second = pairs & ~(1 << a)
        if second:
            b = _top(second, 1)
            return 2 * base + a * 169 + b * 13 + _top(ranks & ~(1 << a) & ~(1 << b), 1)
        return base + a * 2197 + _top(ranks & ~(1 << a), 3)
    return _top(ranks, 5)


@njit(cache=True)
def strengths(c1, c2, boards):
    """``(boards, combos)`` hand values on five-card boards; -1 when a card collides.

    Cards are ``rank * 4 + suit``. Values order hands exactly like the engine's evaluator.
    """
    out = np.empty((boards.shape[0], len(c1)), dtype=np.int64)
    counts = np.zeros(13, np.int64)
    suits = np.zeros(4, np.int64)
    suit_counts = np.zeros(4, np.int64)
    for k in range(boards.shape[0]):
        dead = np.zeros(52, np.bool_)
        counts[:] = 0
        suits[:] = 0
        suit_counts[:] = 0
        for c in boards[k]:
            dead[c] = True
            counts[c >> 2] += 1
            suits[c & 3] |= 1 << (c >> 2)
            suit_counts[c & 3] += 1
        for i in range(len(c1)):
            a, b = c1[i], c2[i]
            if dead[a] or dead[b]:
                out[k, i] = -1
                continue
            for c in (a, b):
                counts[c >> 2] += 1
                suits[c & 3] |= 1 << (c >> 2)
                suit_counts[c & 3] += 1
            out[k, i] = _score7(counts, suits, suit_counts)
            for c in (a, b):
                counts[c >> 2] -= 1
                suits[c & 3] &= ~(1 << (c >> 2))
                suit_counts[c & 3] -= 1
    return out


@njit(cache=True)
def add_wins(twice_wins, rows, cols):
    """Add 2 per win and 1 per tie for every row hand against every column hand."""
    for i in range(len(rows)):
        r = rows[i]
        for j in range(len(cols)):
            twice_wins[i, j] += np.int16(r > cols[j]) + np.int16(r >= cols[j])


# --- terminals ------------------------------------------------------------------

@njit(cache=True, fastmath=True, nogil=True)
def mass_kernel(c1p, c2p, same, c1o, c2o, w, out):
    """Opponent weight each hand can face, per terminal column (``w``: opponent hands x terminals)."""
    t_n = w.shape[1]
    total = np.zeros(t_n, w.dtype)
    cards = np.zeros((52, t_n), w.dtype)
    for j in range(w.shape[0]):
        a, b = c1o[j], c2o[j]
        for t in range(t_n):
            x = w[j, t]
            total[t] += x
            cards[a, t] += x
            cards[b, t] += x
    for i in range(len(c1p)):
        a, b, s = c1p[i], c2p[i], same[i]
        for t in range(t_n):
            out[i, t] = total[t] - cards[a, t] - cards[b, t]
        if s >= 0:
            for t in range(t_n):
                out[i, t] += w[s, t]


@njit(cache=True, fastmath=True, nogil=True)
def showdown_kernel(order_p, rank_p, c1p, c2p, order_o, rank_o, c1o, c2o, w, mass, out):
    """Opponent weight each hand beats (ties half): ``(mass + weaker - stronger) / 2``.

    ``order``/``rank`` list each player's hands from weakest to strongest on a
    common strength scale. A hand's own combo in the other range ties with it,
    so it never enters either sum.
    """
    t_n = out.shape[1]  # ``w`` and ``mass`` may have more columns than are asked for
    total = np.zeros(t_n, w.dtype)
    cards = np.zeros((52, t_n), w.dtype)
    n_p, n_o = len(order_p), len(order_o)
    half = w.dtype.type(0.5)
    j = 0
    for i in range(n_p):
        while j < n_o and rank_o[j] < rank_p[i]:
            h = order_o[j]
            a, b = c1o[h], c2o[h]
            for t in range(t_n):
                x = w[h, t]
                total[t] += x
                cards[a, t] += x
                cards[b, t] += x
            j += 1
        h = order_p[i]
        a, b = c1p[h], c2p[h]
        for t in range(t_n):
            out[h, t] = half * (mass[h, t] + total[t] - cards[a, t] - cards[b, t])
    total[:] = 0
    cards[:] = 0
    j = n_o - 1
    for i in range(n_p - 1, -1, -1):
        while j >= 0 and rank_o[j] > rank_p[i]:
            h = order_o[j]
            a, b = c1o[h], c2o[h]
            for t in range(t_n):
                x = w[h, t]
                total[t] += x
                cards[a, t] += x
                cards[b, t] += x
            j -= 1
        h = order_p[i]
        a, b = c1p[h], c2p[h]
        for t in range(t_n):
            out[h, t] -= half * (total[t] - cards[a, t] - cards[b, t])


@njit(cache=True, nogil=True)
def gather(reach, ids, out):
    """Rows ``ids`` of ``reach`` as the columns of ``out``."""
    for h in range(out.shape[0]):
        for t in range(len(ids)):
            out[h, t] = reach[ids[t], h]


@njit(cache=True, fastmath=True, nogil=True)
def settle(values, ids, cols, won, lost, equity, mass):
    """``values[ids[t]] = won[t] * equity[:, t] + lost[t] * mass[:, cols[t]]`` (no equity term if it is empty)."""
    showdown = equity.shape[1] > 0
    for h in range(values.shape[1]):
        for t in range(len(ids)):
            x = lost[t] * mass[h, cols[t]]
            if showdown:
                x += won[t] * equity[h, t]
            values[ids[t], h] = x


# --- tree sweeps ----------------------------------------------------------------

@njit(cache=True, fastmath=True, nogil=True)
def _normalize(source, start, n_act, n, sigma):
    """Positive part of ``n_act`` rows of ``source``, normalized per hand (uniform where all are zero)."""
    zero, one = source.dtype.type(0), source.dtype.type(1)
    total = np.zeros(n, source.dtype)
    for a in range(n_act):
        src, dst = source[start + a, :n], sigma[start + a, :n]
        for h in range(n):
            dst[h] = max(src[h], zero)
        for h in range(n):
            total[h] += dst[h]
    base = np.empty(n, source.dtype)
    uniform = source.dtype.type(1.0 / n_act)
    nothing = source.dtype.type(1e-30)  # sums as small as 1e-40 pass for positive, but dividing by them can fail
    for h in range(n):
        empty = total[h] <= nothing
        base[h] = uniform if empty else zero
        total[h] = one / (one if empty else total[h])
    for a in range(n_act):
        dst = sigma[start + a, :n]
        for h in range(n):
            dst[h] = dst[h] * total[h] + base[h]


@njit(cache=True, fastmath=True, nogil=True)
def forward(kind, player, child_start, n_act, children, row, p, sigma_p, sigma_o, reach_p, reach_o, start=0, stop=-1):
    """Reach of both players at every node, given each node's action rows in ``sigma``.

    ``start``/``stop`` limit the sweep to one subtree (a block of ids, by the pre-order numbering)."""
    for i in range(start, len(kind) if stop < 0 else stop):
        if kind[i] != DECISION_KIND:
            continue
        for a in range(n_act[i]):
            c = children[child_start[i] + a]
            r = row[i] + a
            if player[i] == p:
                for h in range(reach_p.shape[1]):
                    reach_p[c, h] = reach_p[i, h] * sigma_p[r, h]
                reach_o[c] = reach_o[i]
            else:
                for h in range(reach_o.shape[1]):
                    reach_o[c, h] = reach_o[i, h] * sigma_o[r, h]
                reach_p[c] = reach_p[i]


@njit(cache=True, fastmath=True, nogil=True)
def backward(kind, player, child_start, n_act, children, row, p, sigma_p, values, regrets, sums, reach_p,
             weight, discount, mode):
    """Values from the terminals up; in ``TRAIN`` mode also the regret update (old regrets times
    ``discount``, floored at zero) and the average-strategy update (this iteration times ``weight``)."""
    n = values.shape[1]
    for i in range(len(kind) - 1, -1, -1):
        if kind[i] != DECISION_KIND:
            continue
        first = children[child_start[i]]
        if player[i] != p:
            values[i] = values[first]
            for a in range(1, n_act[i]):
                c = children[child_start[i] + a]
                for h in range(n):
                    values[i, h] += values[c, h]
            continue
        if mode == BEST:
            values[i] = values[first]
            for a in range(1, n_act[i]):
                c = children[child_start[i] + a]
                for h in range(n):
                    values[i, h] = max(values[i, h], values[c, h])
            continue
        values[i] = 0
        for a in range(n_act[i]):
            c = children[child_start[i] + a]
            r = row[i] + a
            for h in range(n):
                values[i, h] += sigma_p[r, h] * values[c, h]
        if mode == TRAIN:
            for a in range(n_act[i]):
                c = children[child_start[i] + a]
                r = row[i] + a
                for h in range(n):
                    x = discount * regrets[r, h] + values[c, h] - values[i, h]
                    regrets[r, h] = x if x > 0 else regrets.dtype.type(0)
                    sums[r, h] += weight * reach_p[i, h] * sigma_p[r, h]


@njit(cache=True, nogil=True)
def match_all(kind, player, n_act, row, p, regrets, sigma):
    """Current strategy of player ``p`` at all its nodes."""
    for i in range(len(kind)):
        if kind[i] == DECISION_KIND and player[i] == p:
            _normalize(regrets, row[i], n_act[i], regrets.shape[1], sigma)


# --- learned leaf values ----------------------------------------------------------

@njit(cache=True, fastmath=True)
def leaf_network(equity, by_hand, by_leaf, w_equity, w2, b2, w3, b3, out):
    """Two softsign layers for every hand and leaf. The first layer's input splits into the hand's
    equity at the leaf, terms fixed per hand and terms fixed per leaf, so it is a sum of three."""
    n = len(b2)
    one = np.float32(1)
    first, second = np.empty(n, np.float32), np.empty(n, np.float32)
    for h in range(equity.shape[0]):
        for l in range(equity.shape[1]):
            e = np.float32(equity[h, l] - 0.5)
            for i in range(n):
                x = e * w_equity[i] + by_hand[h, i] + by_leaf[l, i]
                first[i] = x / (one + abs(x))
                second[i] = b2[i]
            for i in range(n):
                a = first[i]
                for j in range(n):
                    second[j] += a * w2[i, j]
            total = b3
            for j in range(n):
                total += second[j] / (one + abs(second[j])) * w3[j]
            out[h, l] = total


# --- river subtrees under turn leaves -----------------------------------------------

@njit(cache=True, fastmath=True, nogil=True)
def _river_card(kind, player, child_start, n_act, children, row, folder, pots, bets_p, roots, term, n_show, p, mode,
                weight, discount, live_p, live_o, rank_p, rank_o, c1p, c2p, c1o, c2o, same, reach_p, reach_o,
                regrets_p, regrets_o, sums_p, sums_o, work, out):
    """One river card: some subtrees at once, hands listed weakest to strongest (``live_*`` map to turn hands)."""
    n_p, n_o, nodes = len(live_p), len(live_o), len(kind)
    dtype = regrets_p.dtype
    t_n = len(term)
    # Carve the arrays out of one reused buffer (fresh pages every time cost more than the math).
    sizes = np.array([regrets_p.shape[0] * n_p, regrets_o.shape[0] * n_o, nodes * n_p, nodes * n_o, nodes * n_p,
                      n_o * t_n, n_p * t_n, n_p * n_show])
    at = np.zeros(len(sizes) + 1, np.int64)
    at[1:] = np.cumsum(sizes)
    sigma_p = work[at[0]:at[1]].reshape((regrets_p.shape[0], n_p))
    sigma_o = work[at[1]:at[2]].reshape((regrets_o.shape[0], n_o))
    rp = work[at[2]:at[3]].reshape((nodes, n_p))
    ro = work[at[3]:at[4]].reshape((nodes, n_o))
    values = work[at[4]:at[5]].reshape((nodes, n_p))
    w = work[at[5]:at[6]].reshape((n_o, t_n))
    mass = work[at[6]:at[7]].reshape((n_p, t_n))
    equity = work[at[7]:at[8]].reshape((n_p, n_show))
    for i in range(nodes):
        if kind[i] != DECISION_KIND:
            continue
        mine = player[i] == p
        if mode == TRAIN:
            if mine:
                _normalize(regrets_p, row[i], n_act[i], n_p, sigma_p)
            else:
                _normalize(regrets_o, row[i], n_act[i], n_o, sigma_o)
        elif mine:
            _normalize(sums_p, row[i], n_act[i], n_p, sigma_p)
        else:
            _normalize(sums_o, row[i], n_act[i], n_o, sigma_o)
    for l in range(len(roots)):
        for h in range(n_o):
            ro[roots[l], h] = reach_o[l, live_o[h]]
        for h in range(n_p):
            rp[roots[l], h] = reach_p[l, live_p[h]]
    forward(kind, player, child_start, n_act, children, row, p, sigma_p, sigma_o, rp, ro)

    # ``term`` lists showdowns first (``n_show`` of them), then folds.
    for h in range(n_o):
        for t in range(t_n):
            w[h, t] = ro[term[t], h]
    mass_kernel(c1p, c2p, same, c1o, c2o, w, mass)
    showdown_kernel(np.arange(n_p), rank_p, c1p, c2p, np.arange(n_o), rank_o, c1o, c2o, w, mass, equity)
    win, lose = np.empty(t_n, dtype), np.empty(t_n, dtype)
    for t in range(t_n):
        i = term[t]
        if t < n_show:
            win[t], lose[t] = pots[i], -bets_p[i]
        else:
            win[t], lose[t] = 0, (-bets_p[i] if folder[i] == p else pots[i] - bets_p[i])
    for h in range(n_p):
        for t in range(n_show):
            values[term[t], h] = win[t] * equity[h, t] + lose[t] * mass[h, t]
        for t in range(n_show, t_n):
            values[term[t], h] = lose[t] * mass[h, t]
    backward(kind, player, child_start, n_act, children, row, p, sigma_p, values, regrets_p, sums_p, rp,
             dtype.type(weight), dtype.type(discount), mode)
    for l in range(len(roots)):
        for h in range(n_p):
            out[l, live_p[h]] += values[roots[l], h]


@njit(cache=True, nogil=True)
def river_pass(kind, player, child_start, n_act, children, row, folder, pots, bets_p, roots, term, trees, nodes, terms, n_show,
               rows, p, mode, weight, discount, count_p, count_o, live_p, live_o, rank_p, rank_o, c1p, c2p, c1o, c2o, same,
               reach_p, reach_o, regrets_p, regrets_o, sums_p, sums_o, work):
    """Turn-leaf values for ``p`` summed over river cards, ``(leaves, turn hands)``.

    Group by group of subtrees: ``trees``, ``nodes`` and ``terms`` say where each group begins (and the last one ends), ``rows`` the
    same for either player's action rows, and node ids and rows count from there (``lookahead.RiverTrees``)."""
    out = np.zeros((len(roots), reach_p.shape[1]), np.float64)
    for k in range(len(count_p)):
        a, b = count_p[k], count_o[k]
        for g in range(len(n_show)):
            t, n, e = slice(trees[g], trees[g + 1]), slice(nodes[g], nodes[g + 1]), slice(terms[g], terms[g + 1])
            mine, theirs = slice(rows[p, g], rows[p, g + 1]), slice(rows[1 - p, g], rows[1 - p, g + 1])
            _river_card(kind[n], player[n], child_start[n], n_act[n], children, row[n], folder[n], pots[n], bets_p[n], roots[t],
                        term[e], n_show[g], p, mode, weight, discount, live_p[k, :a], live_o[k, :b], rank_p[k, :a], rank_o[k, :b],
                        c1p[k, :a], c2p[k, :a], c1o[k, :b], c2o[k, :b], same[k, :a], reach_p[t], reach_o[t], regrets_p[k, mine],
                        regrets_o[k, theirs], sums_p[k, mine], sums_o[k, theirs], work, out[t])
    return out
