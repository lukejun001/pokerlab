"""Heads-up betting on one street, solved range against range.

``build_street`` expands the betting tree of a street from any point in it
(pot, bets already in, chips behind, who acts, who has acted). Terminals are
folds or the end of the street ("leaf"), valued with an equity matrix: exact
showdown equity on the river, or equity averaged over runouts before it (a
depth-limited approximation that assumes no further betting).

``StreetSolver`` runs CFR+ with every node's strategy held as a matrix over
hands (rows = actions, columns = hands), so one traversal updates all hands
at once. The same code serves postflop (hands = combos, payoffs from
``solver.postflop.ComboPayoffs``) and preflop (hands = 169 classes,
``MatrixPayoffs``).

Payoffs: with ``P0`` the pot before the street and ``b`` each player's chips
put in on this street, a player who wins the pot gets ``P0 + b0 + b1`` minus
his own ``b``; a folder gets ``-b``. The two payoffs always sum to ``P0``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FOLD, LEAF, DECISION = "fold", "leaf", "decision"


@dataclass(frozen=True)
class Sizing:
    """Bet sizes for one street.

    Postflop sizes are pot fractions: a bet of ``f`` is ``f * pot``; a raise
    of ``f`` makes it ``call + f * (pot after calling)``. Preflop
    (``preflop=True``) sizes are multipliers of the current bet: an open of
    2.5 raises to 2.5 big blinds, a 3-bet of 3.0 to three times the open.
    """

    bets: tuple[float, ...] = (0.33, 0.75)
    raises: tuple[float, ...] = (1.0,)
    max_raises: int = 3  # bets + raises on the street before only all-in remains
    all_in: bool = True
    all_in_threshold: float = 0.8  # sizes above this share of the stack become all-in
    preflop: bool = False
    preflop_raises: tuple[tuple[float, ...], ...] = ((2.5,), (3.0,), (2.2,))  # open, 3-bet, 4-bet...
    limp_raises: tuple[float, ...] = (3.5,)  # big blind's raise over a limp, in big blinds
    allow_limp: bool = True  # preflop: may the small blind just complete?


@dataclass
class Node:
    kind: str
    player: int = -1  # acting player at decisions; folder at FOLD
    bets: tuple[float, float] = (0.0, 0.0)  # chips each has put in on this street
    actions: list[str] = field(default_factory=list)
    amounts: list[float] = field(default_factory=list)  # raise-to (or call/check target) per action
    children: list[int] = field(default_factory=list)
    all_in: bool = False  # leaf reached by an all-in call


@dataclass
class StreetTree:
    nodes: list[Node]
    pot: float  # P0, the pot before this street
    big_blind: float

    def __len__(self) -> int:
        return len(self.nodes)

    def child(self, node: int, action: str) -> int:
        n = self.nodes[node]
        return n.children[n.actions.index(action)]


def build_street(pot: float, bets: tuple[float, float], behind: tuple[float, float], to_act: int,
                 sizing: Sizing, big_blind: float, acted: tuple[bool, bool] = (False, False),
                 raises: int = 0, last_raise: float | None = None) -> StreetTree:
    """Betting tree from the given point to the end of the street.

    ``behind`` is each player's chips not yet committed; player 0 acts first
    on the street (out of position postflop, small blind preflop).
    """
    nodes: list[Node] = []
    stacks = (bets[0] + behind[0], bets[1] + behind[1])  # most each can have in on this street

    def add(node: Node) -> int:
        nodes.append(node)
        return len(nodes) - 1

    def expand(b: tuple[float, float], p: int, acted: tuple[bool, bool], raises: int, last_raise: float) -> int:
        o = 1 - p
        node_id = add(Node(DECISION, p, b))
        node = nodes[node_id]
        to_call = b[o] - b[p]
        opponent_all_in = b[o] >= stacks[o] - 1e-9
        options: list[tuple[str, float]] = []
        if to_call > 1e-9:
            options.append(("fold", b[p]))
            limp = sizing.preflop and raises == 0
            if sizing.allow_limp or not limp:
                options.append(("call", min(b[o], stacks[p])))
        else:
            options.append(("check", b[p]))
        can_raise = stacks[p] > b[o] + 1e-9 and not opponent_all_in
        if can_raise:
            targets: list[float] = []
            pot_now = pot + b[0] + b[1]
            min_to = b[o] + max(last_raise, big_blind)
            if raises < sizing.max_raises:
                if sizing.preflop and raises == 0 and to_call <= 1e-9:  # raising a limp
                    targets = [m * big_blind for m in sizing.limp_raises]
                elif sizing.preflop and sizing.preflop_raises:
                    level = min(raises, len(sizing.preflop_raises) - 1)
                    unit = big_blind if raises == 0 else b[o]
                    targets = [m * unit for m in sizing.preflop_raises[level]]
                elif to_call > 1e-9 or b[o] > 0:
                    targets = [b[o] + f * (pot_now + to_call) for f in sizing.raises]
                else:
                    targets = [f * pot_now for f in sizing.bets]
            sized = []
            for t in targets:
                t = max(t, min_to)
                if t >= sizing.all_in_threshold * stacks[p] or t >= stacks[p]:
                    continue
                t = float(round(t))
                if t not in sized and t > b[o]:
                    sized.append(t)
            for t in sorted(sized):
                options.append((f"raise:{t:g}" if b[o] > 0 or sizing.preflop else f"bet:{t:g}", t))
            if sizing.all_in or (targets and not sized):  # all sizes collapsed into all-in
                options.append(("allin", stacks[p]))
        for label, amount in options:
            node.actions.append(label)
            node.amounts.append(amount)
            new_acted = (True, acted[1]) if p == 0 else (acted[0], True)
            if label == "fold":
                child = add(Node(FOLD, p, b))
            elif label in ("check", "call"):
                nb = list(b)
                nb[p] = amount
                if label == "call" and amount < b[o]:  # short all-in call: the excess goes back
                    nb[o] = amount
                nb = (nb[0], nb[1])
                closes = new_acted[0] and new_acted[1] and abs(nb[0] - nb[1]) < 1e-9
                if closes:
                    all_in = nb[0] >= stacks[0] - 1e-9 or nb[1] >= stacks[1] - 1e-9
                    child = add(Node(LEAF, -1, nb, all_in=all_in))
                else:
                    child = expand(nb, o, new_acted, raises, last_raise)
            else:
                nb = list(b)
                nb[p] = amount
                increment = amount - b[o]
                child = expand((nb[0], nb[1]), o, new_acted, raises + 1, max(last_raise, increment))
            node.children.append(child)
        return node_id

    start = last_raise if last_raise is not None else 0.0
    expand((float(bets[0]), float(bets[1])), to_act, acted, raises, start)
    return StreetTree(nodes, pot, big_blind)


class MatrixPayoffs:
    """Payoffs from explicit matrices.

    ``equity[i, j]`` is player 0's hand ``i`` equity against player 1's hand
    ``j`` (0 for impossible pairs) and ``valid[i, j]`` weights how many ways
    the pair can occur (1/0 for combos, combo-pair counts for classes).
    """

    def __init__(self, equity: np.ndarray, valid: np.ndarray, leaf_equity: np.ndarray | None = None) -> None:
        self.ev = (equity, (valid - equity).T)
        self.valid = (valid, valid.T)
        # Optional equity for leaves that are not all-in (e.g. adjusted for realization).
        leaf = equity if leaf_equity is None else leaf_equity
        self.leaf_ev = (leaf, (valid - leaf).T)

    def mass(self, p: int, reach_o: np.ndarray) -> np.ndarray:
        """Opponent weight each of player p's hands can face."""
        return self.valid[p] @ reach_o

    def equity(self, p: int, reach_o: np.ndarray, all_in: bool = True) -> np.ndarray:
        """Opponent weight each of player p's hands beats (ties half)."""
        return (self.ev if all_in else self.leaf_ev)[p] @ reach_o


class StreetSolver:
    """CFR+ over a ``StreetTree`` with hands as matrix columns.

    ``payoffs`` provides ``mass`` and ``equity`` (``MatrixPayoffs``, or
    ``ComboPayoffs`` from ``solver.postflop`` for card-exact combo ranges).
    """

    def __init__(self, tree: StreetTree, ranges: tuple[np.ndarray, np.ndarray], payoffs) -> None:
        self.tree = tree
        self.ranges = (np.asarray(ranges[0], float), np.asarray(ranges[1], float))
        self.payoffs = payoffs
        n = (len(self.ranges[0]), len(self.ranges[1]))
        self.regrets: dict[int, np.ndarray] = {}
        self.strategy_sum: dict[int, np.ndarray] = {}
        for i, node in enumerate(tree.nodes):
            if node.kind == DECISION:
                shape = (len(node.actions), n[node.player])
                self.regrets[i] = np.zeros(shape)
                self.strategy_sum[i] = np.zeros(shape)
        self.locks: dict[int, tuple[float, np.ndarray]] = {}  # node -> (weight, strategy)
        self.iterations = 0

    # --- strategies ----------------------------------------------------------

    @staticmethod
    def _regret_matching(regrets: np.ndarray) -> np.ndarray:
        positive = np.maximum(regrets, 0.0)  # CFR+ keeps regrets non-negative, but locks/tests may not
        total = positive.sum(axis=0, keepdims=True)
        empty = total <= 0
        positive /= np.where(empty, 1.0, total)
        if empty.any():
            positive += empty * (1.0 / regrets.shape[0])
        return positive

    def _locked(self, node: int, strategy: np.ndarray) -> np.ndarray:
        lock = self.locks.get(node)
        if lock is None:
            return strategy
        weight, fixed = lock
        return (1 - weight) * strategy + weight * fixed

    def average_strategy(self, node: int) -> np.ndarray:
        sums = self.strategy_sum[node]
        total = sums.sum(axis=0, keepdims=True)
        uniform = np.full_like(sums, 1.0 / sums.shape[0])
        avg = np.where(total > 0, sums / np.where(total > 0, total, 1.0), uniform)
        return self._locked(node, avg)

    # --- payoffs ---------------------------------------------------------------

    def _terminal(self, node: Node, p: int, reach_o: np.ndarray) -> np.ndarray:
        b = node.bets
        mass = self.payoffs.mass(p, reach_o)
        if node.kind == FOLD:
            if node.player == p:
                return -b[p] * mass
            return (self.tree.pot + b[0] + b[1] - b[p]) * mass
        if not hasattr(self, "_node_ids"):
            self._node_ids = {id(n): i for i, n in enumerate(self.tree.nodes)}
        key = self._leaf_key(self._node_ids[id(node)])
        return (self.tree.pot + b[0] + b[1]) * self._leaf_equity(key, p, reach_o) - b[p] * mass

    def _leaf_key(self, node_id: int):
        """Which equity a leaf uses: all-in, the default leaf equity, or a payoff-specific
        group (``payoffs.leaf_key``, e.g. a realization factor per preflop line)."""
        if self.tree.nodes[node_id].all_in:
            return ("all-in",)
        key = getattr(self.payoffs, "leaf_key", None)
        return ("leaf", key(node_id) if key else None)

    def _leaf_equity(self, key, p: int, reach_o: np.ndarray) -> np.ndarray:
        if key[0] == "all-in":
            return self.payoffs.equity(p, reach_o, True)
        if key[1] is None:
            return self.payoffs.equity(p, reach_o, False)
        return self.payoffs.leaf_equity(key[1], p, reach_o)

    # --- CFR+ ------------------------------------------------------------------

    def iterate(self, n: int = 1) -> None:
        for _ in range(n):
            self.iterations += 1
            for p in (0, 1):
                self._current = {i: self._locked(i, self._regret_matching(r)) if self.tree.nodes[i].player != p
                                 else self._regret_matching(r) for i, r in self.regrets.items()}
                self._traverse(p)

    def _traverse(self, p: int) -> None:
        """One CFR+ pass for player ``p``, level by level instead of recursively.

        Node ids are in pre-order (parents before children), so one forward
        sweep gives every node's reach probabilities, all terminals are then
        valued together (one matrix product instead of one per terminal), and a
        backward sweep propagates values and updates regrets. Same arithmetic
        as the recursive ``_cfr``.
        """
        nodes = self.tree.nodes
        reach_p: list = [None] * len(nodes)
        reach_o: list = [None] * len(nodes)
        reach_p[0], reach_o[0] = self.ranges[p], self.ranges[1 - p]
        terminals = []
        for i, node in enumerate(nodes):
            if node.kind != DECISION:
                terminals.append(i)
                continue
            sigma = self._current[i]
            for a, child in enumerate(node.children):
                if node.player == p:
                    reach_p[child], reach_o[child] = reach_p[i] * sigma[a], reach_o[i]
                else:
                    reach_p[child], reach_o[child] = reach_p[i], reach_o[i] * sigma[a]
        values = self._terminals(terminals, p, reach_o, reach_p)
        self._backward(p, values, reach_p)

    def _backward(self, p: int, values: dict, reach_p: list) -> None:
        nodes = self.tree.nodes
        for i in range(len(nodes) - 1, -1, -1):
            node = nodes[i]
            if node.kind != DECISION:
                continue
            children = np.stack([values[c] for c in node.children])
            if node.player != p:
                values[i] = children.sum(axis=0)
                continue
            sigma = self._current[i]
            value = (sigma * children).sum(axis=0)
            regrets = self.regrets[i]
            regrets += children - value
            np.maximum(regrets, 0.0, out=regrets)
            self.strategy_sum[i] += self.iterations * reach_p[i] * sigma
            values[i] = value

    def _terminals(self, ids: list[int], p: int, reach_o, reach_p=None) -> dict[int, np.ndarray]:
        """``_terminal`` for many nodes at once (columns of one reach matrix)."""
        nodes = self.tree.nodes
        reach = np.stack([reach_o[i] for i in ids], axis=1)
        mass = self.payoffs.mass(p, reach)
        out: dict[int, np.ndarray] = {}
        groups: dict = {}
        for k, i in enumerate(ids):
            if nodes[i].kind == LEAF:
                groups.setdefault(self._leaf_key(i), []).append(k)
        for key, cols in groups.items():
            equity = self._leaf_equity(key, p, reach[:, cols])
            for c, k in enumerate(cols):
                b = nodes[ids[k]].bets
                out[ids[k]] = (self.tree.pot + b[0] + b[1]) * equity[:, c] - b[p] * mass[:, k]
        for k, i in enumerate(ids):
            node = nodes[i]
            if node.kind == FOLD:
                b = node.bets
                won = -b[p] if node.player == p else self.tree.pot + b[0] + b[1] - b[p]
                out[i] = won * mass[:, k]
        return out

    def _cfr(self, node_id: int, p: int, reach_p: np.ndarray, reach_o: np.ndarray) -> np.ndarray:
        node = self.tree.nodes[node_id]
        if node.kind != DECISION:
            return self._terminal(node, p, reach_o)
        sigma = self._current[node_id]
        if node.player != p:
            value = np.zeros(len(reach_p))
            for a, child in enumerate(node.children):
                value += self._cfr(child, p, reach_p, reach_o * sigma[a])
            return value
        values = np.stack([self._cfr(child, p, reach_p * sigma[a], reach_o)
                           for a, child in enumerate(node.children)])
        value = (sigma * values).sum(axis=0)
        regrets = self.regrets[node_id]
        regrets += values - value
        np.maximum(regrets, 0.0, out=regrets)
        self.strategy_sum[node_id] += self.iterations * reach_p * sigma
        return value

    # --- evaluation --------------------------------------------------------------

    def _values(self, node_id: int, p: int, reach_o: np.ndarray, best: bool) -> np.ndarray:
        node = self.tree.nodes[node_id]
        if node.kind != DECISION:
            return self._terminal(node, p, reach_o)
        if node.player != p:
            sigma = self.average_strategy(node_id)
            value = np.zeros(len(self.ranges[p]))
            for a, child in enumerate(node.children):
                value += self._values(child, p, reach_o * sigma[a], best)
            return value
        values = np.stack([self._values(child, p, reach_o, best) for child in node.children])
        if best:
            return values.max(axis=0)
        return (self.average_strategy(node_id) * values).sum(axis=0)

    def pair_mass(self) -> float:
        return float(self.ranges[0] @ self.payoffs.mass(0, self.ranges[1]))

    def expected_values(self) -> tuple[float, float]:
        """Each player's average payoff (chips) under the average strategies."""
        z = self.pair_mass()
        return tuple(float(self.ranges[p] @ self._values(0, p, self.ranges[1 - p], False)) / z for p in (0, 1))

    def best_response_values(self) -> tuple[float, float]:
        z = self.pair_mass()
        return tuple(float(self.ranges[p] @ self._values(0, p, self.ranges[1 - p], True)) / z for p in (0, 1))

    def exploitability(self) -> float:
        """Chips a best response gains on average, per seat (0 at equilibrium).

        Both average strategies (with any locks mixed in) face unrestricted
        best responses.
        """
        br = self.best_response_values()
        return (br[0] + br[1] - self.tree.pot) / 2

    def exploitability_pct(self) -> float:
        root = self.tree.nodes[0]
        return 100 * self.exploitability() / (self.tree.pot + root.bets[0] + root.bets[1])
