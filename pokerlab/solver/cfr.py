"""Counterfactual regret minimization over an explicit ``GameTree``.

Variants (alternating updates throughout):

* ``cfr``    — vanilla CFR (Zinkevich et al. 2007), uniform averaging
* ``cfr+``   — regrets floored at zero, linearly weighted average (Tammelin 2014)

The average strategy converges to a Nash equilibrium; ``exploitability`` in
``best_response`` measures how far it is.
"""

from __future__ import annotations

from collections.abc import Hashable

from pokerlab.solver.tree import CHANCE, TERMINAL, GameTree

Strategy = dict[Hashable, tuple[float, ...]]  # infoset key -> action probabilities

VARIANTS = ("cfr", "cfr+")


def regret_matching(regrets: list[float]) -> list[float]:
    positive = [r if r > 0 else 0.0 for r in regrets]
    total = sum(positive)
    if total <= 0:
        return [1.0 / len(regrets)] * len(regrets)
    return [r / total for r in positive]


class CFRSolver:
    def __init__(self, tree: GameTree, variant: str = "cfr+") -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.tree = tree
        self.variant = variant
        self.regrets = [[0.0] * len(info.actions) for info in tree.infosets]
        self.strategy_sum = [[0.0] * len(info.actions) for info in tree.infosets]
        self.iterations = 0

    def iterate(self, n: int = 1) -> None:
        for _ in range(n):
            self.iterations += 1
            for player in (0, 1):
                # Strategies stay fixed for the whole traversal; regrets change during it.
                self._strategy = [regret_matching(r) for r in self.regrets]
                self._traverse(self.tree.root, player, 1.0, 1.0)
                if self.variant == "cfr+":
                    for regrets in self.regrets:
                        for a, r in enumerate(regrets):
                            if r < 0:
                                regrets[a] = 0.0

    def _traverse(self, node: int, player: int, reach_me: float, reach_others: float) -> float:
        tree = self.tree
        kind = tree.kind[node]
        if kind == TERMINAL:
            u = tree.utility[node]
            return u if player == 0 else -u
        children = tree.children[node]
        if kind == CHANCE:
            value = 0.0
            for child, p in zip(children, tree.chance_probs[node]):
                value += p * self._traverse(child, player, reach_me, reach_others * p)
            return value

        i = tree.infoset[node]
        strategy = self._strategy[i]
        if tree.player[node] != player:
            value = 0.0
            for child, s in zip(children, strategy):
                if s > 0:
                    value += s * self._traverse(child, player, reach_me, reach_others * s)
            return value

        values = [self._traverse(child, player, reach_me * s, reach_others) for child, s in zip(children, strategy)]
        value = sum(s * v for s, v in zip(strategy, values))
        avg_weight = self.iterations if self.variant == "cfr+" else 1.0
        regrets, sums = self.regrets[i], self.strategy_sum[i]
        for a, v in enumerate(values):
            regrets[a] += reach_others * (v - value)
            sums[a] += avg_weight * reach_me * strategy[a]
        return value

    def average_strategy(self) -> Strategy:
        out: Strategy = {}
        for info, sums in zip(self.tree.infosets, self.strategy_sum):
            total = sum(sums)
            n = len(sums)
            out[info.key] = tuple(s / total for s in sums) if total > 0 else (1.0 / n,) * n
        return out

    def current_strategy(self) -> Strategy:
        return {info.key: tuple(regret_matching(r)) for info, r in zip(self.tree.infosets, self.regrets)}
