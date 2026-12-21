"""Exact best responses, expected values and exploitability on a ``GameTree``.

For a strategy profile ``sigma``, ``best_response_value(tree, sigma, p)`` is the
most player ``p`` can win against the other player's part of ``sigma``.
Exploitability is the average of the two best-response values: zero exactly at
a Nash equilibrium of a two-player zero-sum game, and otherwise the amount (per
game, in the game's units) a perfect opponent would win on average.
"""

from __future__ import annotations

import sys

from pokerlab.solver.cfr import Strategy
from pokerlab.solver.tree import CHANCE, TERMINAL, GameTree


def _probs(tree: GameTree, sigma: Strategy, node: int) -> tuple[float, ...]:
    info = tree.infosets[tree.infoset[node]]
    probs = sigma.get(info.key)
    if probs is None:
        n = len(info.actions)
        return (1.0 / n,) * n
    return probs


def expected_value(tree: GameTree, sigma: Strategy) -> float:
    """Player 0's expected payoff when both play ``sigma``."""

    def value(node: int) -> float:
        kind = tree.kind[node]
        if kind == TERMINAL:
            return tree.utility[node]
        children = tree.children[node]
        weights = tree.chance_probs[node] if kind == CHANCE else _probs(tree, sigma, node)
        return sum(w * value(c) for c, w in zip(children, weights) if w > 0)

    return _with_recursion(lambda: value(tree.root))


def best_response_value(tree: GameTree, sigma: Strategy, player: int) -> float:
    """Value to ``player`` of a best response to the opponent's strategy in ``sigma``."""
    n = len(tree)
    reach = [0.0] * n  # probability that chance and the opponent reach each node

    def collect(node: int, r: float) -> None:
        reach[node] = r
        kind = tree.kind[node]
        if kind == TERMINAL:
            return
        children = tree.children[node]
        if kind == CHANCE:
            weights = tree.chance_probs[node]
        elif tree.player[node] == player:
            weights = (1.0,) * len(children)
        else:
            weights = _probs(tree, sigma, node)
        for c, w in zip(children, weights):
            collect(c, r * w)

    memo: dict[int, float] = {}
    choice: dict[int, int] = {}  # infoset -> best action

    def value(node: int) -> float:
        if node in memo:
            return memo[node]
        kind = tree.kind[node]
        if kind == TERMINAL:
            u = tree.utility[node]
            result = u if player == 0 else -u
        elif kind == CHANCE:
            result = sum(p * value(c) for c, p in zip(tree.children[node], tree.chance_probs[node]))
        elif tree.player[node] != player:
            result = sum(s * value(c) for c, s in zip(tree.children[node], _probs(tree, sigma, node)) if s > 0)
        else:
            i = tree.infoset[node]
            if i not in choice:
                info = tree.infosets[i]
                scores = [0.0] * len(info.actions)
                for m in info.nodes:
                    if reach[m] > 0:
                        for a, c in enumerate(tree.children[m]):
                            scores[a] += reach[m] * value(c)
                choice[i] = max(range(len(scores)), key=scores.__getitem__)
            result = value(tree.children[node][choice[i]])
        memo[node] = result
        return result

    def run() -> float:
        collect(tree.root, 1.0)
        return value(tree.root)

    return _with_recursion(run)


def exploitability(tree: GameTree, sigma: Strategy) -> float:
    """Average best-response value over both seats (0 at equilibrium)."""
    return (best_response_value(tree, sigma, 0) + best_response_value(tree, sigma, 1)) / 2


def _with_recursion(fn):
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, 10_000))
    try:
        return fn()
    finally:
        sys.setrecursionlimit(limit)
