"""Heads-up betting on one street, solved range against range.

``build_street`` expands the betting tree of a street from any point in it
(pot, bets already in, chips behind, who acts, who has acted). Terminals are
folds or the end of the street ("leaf"), valued with an equity matrix: exact
showdown equity on the river, or equity averaged over runouts before it (a
depth-limited approximation that assumes no further betting).

``StreetSolver`` runs discounted CFR with every node's strategy held as a matrix over
hands (rows = actions, columns = hands), so one traversal updates all hands
at once. The same code serves postflop (hands = combos, payoffs from
``solver.postflop.ComboPayoffs``) and preflop (hands = 169 classes,
``MatrixPayoffs``).

Payoffs: with ``P0`` the pot before the street and ``b`` each player's chips
put in on this street, a player who wins the pot gets ``P0 + b0 + b1`` minus
his own ``b``; a folder gets ``-b``. The two payoffs always sum to ``P0``, less the
``Rake`` if the table takes one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pokerlab.solver import compiled as ck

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
    all_in_most: float | None = None  # offer it only up to this many pots (after calling); a size that becomes one always counts
    preflop: bool = False
    preflop_raises: tuple[tuple[float, ...], ...] = ((2.5,), (3.0,), (2.2,))  # open, 3-bet, 4-bet...
    limp_raises: tuple[float, ...] = (3.5,)  # big blind's raise over a limp, in big blinds
    allow_limp: bool = True  # preflop: may the small blind just complete?


@dataclass(frozen=True)
class Rake:
    """What the house takes from every pot that sees a flop: a share, up to ``cap`` chips for the hand."""

    share: float = 0.0
    cap: float | None = None

    def left(self, pot, uncalled=0.0):
        """What a pot (or an array of pots) pays its winner. ``uncalled`` chips in it go back to their owner unraked."""
        taken = self.share * (pot - uncalled)
        return pot - (taken if self.cap is None else np.minimum(taken, self.cap))

    def scaled(self, by: float) -> Rake:
        """The same rake where the cap is counted in other units."""
        return self if self.cap is None else Rake(self.share, self.cap * by)


NO_RAKE = Rake()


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
    rake: Rake = NO_RAKE
    preflop: bool = False  # no flop, no drop: a pot won by a fold here pays no rake

    def won(self, node: Node) -> float:
        """What the pot pays at an end of the street."""
        if self.preflop and node.kind == FOLD:
            return float(self.pot + node.bets[0] + node.bets[1])
        return float(self.rake.left(self.pot + node.bets[0] + node.bets[1], abs(node.bets[0] - node.bets[1])))

    def __len__(self) -> int:
        return len(self.nodes)

    def child(self, node: int, action: str) -> int:
        n = self.nodes[node]
        return n.children[n.actions.index(action)]


def build_street(pot: float, bets: tuple[float, float], behind: tuple[float, float], to_act: int,
                 sizing: Sizing, big_blind: float, acted: tuple[bool, bool] = (False, False),
                 raises: int = 0, last_raise: float | None = None, rake: Rake = NO_RAKE) -> StreetTree:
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
            small = sizing.all_in_most is None or stacks[p] - b[o] <= sizing.all_in_most * (pot_now + to_call)
            if (sizing.all_in and small) or (targets and not sized):  # all sizes collapsed into all-in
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
    return StreetTree(nodes, pot, big_blind, rake, sizing.preflop)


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


class FlatTree:
    """A tree (or several, side by side) as arrays for ``solver.compiled``.

    ``row[i]`` is node ``i``'s first action row in its player's strategy matrix
    (all of a player's action rows stacked, hands as columns). ``pots`` are the chips in the middle
    at each node, ``won`` what they pay if the hand ends there.
    """

    def __init__(self, trees: list[StreetTree]) -> None:
        kinds = {DECISION: ck.DECISION_KIND, FOLD: ck.FOLD_KIND, LEAF: ck.LEAF_KIND}
        kind, player, start, n_act, children, row, folder, pots, won, bets, roots = ([] for _ in range(11))
        rows = [0, 0]
        for tree in trees:
            base = len(kind)
            roots.append(base)
            for node in tree.nodes:
                kind.append(kinds[node.kind])
                decision = node.kind == DECISION
                player.append(node.player if decision else -1)
                folder.append(node.player if node.kind == FOLD else -1)
                start.append(len(children))
                n_act.append(len(node.children))
                children.extend(base + c for c in node.children)
                row.append(rows[node.player] if decision else -1)
                if decision:
                    rows[node.player] += len(node.children)
                pots.append(tree.pot + node.bets[0] + node.bets[1])
                won.append(tree.won(node))
                bets.append(node.bets)
        ints = lambda v: np.array(v, dtype=np.int64)
        self.kind, self.player, self.start, self.n_act = ints(kind), ints(player), ints(start), ints(n_act)
        self.children, self.row, self.folder, self.roots = ints(children), ints(row), ints(folder), ints(roots)
        self.pots, self.won, self.bets = np.array(pots, float), np.array(won, float), np.array(bets, float)
        self.rows = tuple(rows)
        self.links = (self.kind, self.player, self.start, self.n_act, self.children, self.row)

    def __len__(self) -> int:
        return len(self.kind)

    def end(self, node: int) -> int:
        """One past the last id of ``node``'s subtree."""
        while self.n_act[node]:
            node = self.children[self.start[node] + self.n_act[node] - 1]
        return int(node) + 1


class StreetSolver:
    """CFR over a ``StreetTree`` with hands as matrix columns.

    ``payoffs`` provides ``mass`` and ``equity`` (``MatrixPayoffs``, or
    ``ComboPayoffs`` from ``solver.postflop`` for card-exact combo ranges).
    """

    def __init__(self, tree: StreetTree, ranges: tuple[np.ndarray, np.ndarray], payoffs) -> None:
        self.tree = tree
        self.ranges = (np.asarray(ranges[0], float), np.asarray(ranges[1], float))
        self.payoffs = payoffs
        n = (len(self.ranges[0]), len(self.ranges[1]))
        # One matrix per player holds all its action rows; the dicts are views into it by node.
        self.flat = FlatTree([tree])
        self._regrets = tuple(np.zeros((self.flat.rows[p], n[p])) for p in (0, 1))
        self._sums = tuple(np.zeros_like(r) for r in self._regrets)
        self._sigma = tuple(np.zeros_like(r) for r in self._regrets)
        self.regrets = self._views(self._regrets)
        self.strategy_sum = self._views(self._sums)
        self._current = self._views(self._sigma)
        self._terminal_ids = np.flatnonzero(self.flat.kind != ck.DECISION_KIND)
        # Buffers reused by every pass (fresh pages cost more than the arithmetic).
        self._reach = tuple(np.zeros((len(self.flat), k)) for k in n)
        self._values_buffer = tuple(np.zeros((len(self.flat), k)) for k in n)
        self._terminal_plans: dict = {}
        self.locks: dict[int, tuple[float, np.ndarray]] = {}  # node -> (weight, strategy)
        self.iterations = 0
        self.planned: int | None = None  # how long the solve will be, if the weights of its iterations may depend on that

    def _views(self, flat: tuple[np.ndarray, np.ndarray]) -> dict[int, np.ndarray]:
        return {i: flat[node.player][self.flat.row[i]:self.flat.row[i] + len(node.actions)]
                for i, node in enumerate(self.tree.nodes) if node.kind == DECISION}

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

    def average_reach(self, p: int) -> list[np.ndarray]:
        """How likely player ``p`` is to hold each hand and take its own actions on the way to every node."""
        out = [self.ranges[p]] * len(self.tree.nodes)
        for i, node in enumerate(self.tree.nodes):  # parents come before children
            sigma = self.average_strategy(i) if node.kind == DECISION and node.player == p else None
            for a, child in enumerate(node.children):
                out[child] = out[i] if sigma is None else out[i] * sigma[a]
        return out

    # --- payoffs ---------------------------------------------------------------

    def _terminal(self, node: Node, p: int, reach_o: np.ndarray) -> np.ndarray:
        b = node.bets
        mass = self.payoffs.mass(p, reach_o)
        if node.kind == FOLD:
            if node.player == p:
                return -b[p] * mass
            return (self.tree.won(node) - b[p]) * mass
        if not hasattr(self, "_node_ids"):
            self._node_ids = {id(n): i for i, n in enumerate(self.tree.nodes)}
        key = self._leaf_key(self._node_ids[id(node)])
        return self.tree.won(node) * self._leaf_equity(key, p, reach_o) - b[p] * mass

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

    # --- CFR ---------------------------------------------------------------------

    def _schedule(self) -> tuple[float, float]:
        """``(average weight, regret discount)`` of this iteration.

        Discounted CFR (Brown & Sandholm 2019) with regrets floored at zero: old
        regrets shrink by ``k^1.5 / (k^1.5 + 1)`` and iteration ``t`` enters the
        average with weight ``t^3``. After 100 iterations typical spots are about
        three times less exploitable than with plain CFR+ (weight ``t``, no discount).

        A solve of ``planned`` length weights iteration ``t`` with ``t^5`` and lets the discount's power grow from 1 to 4 on
        the way: what was learned early fades quickly, what was learned late stays. That leaves 5 to 14% less.
        """
        t, power = self.iterations, 1.5
        if self.planned:
            power = 1 + 3 * min(t / self.planned, 1.0)
        past = max(t - 1, 0) ** power
        return self.weight_of(t), past / (past + 1)

    def weight_of(self, t):
        """Weight of iteration ``t`` (or of several) in the average."""
        return (t / self.planned) ** 5 if self.planned else t ** 3.0

    def iterate(self, n: int = 1) -> None:
        for _ in range(n):
            self.iterations += 1
            for p in (0, 1):
                self._update_current(p)
                self._traverse(p)

    def _update_current(self, p: int) -> None:
        """Current strategies for ``p``'s pass: regret matching, plus locks on the opponent's nodes."""
        f = self.flat
        for q in (0, 1):
            ck.match_all(f.kind, f.player, f.n_act, f.row, q, self._regrets[q], self._sigma[q])
        for node in self.locks:
            if self.tree.nodes[node].player != p:
                self._current[node][:] = self._locked(node, self._current[node])

    def _traverse(self, p: int) -> None:
        """One CFR pass for player ``p``, compiled and level by level instead of recursive.

        Node ids are in pre-order (parents before children), so one forward
        sweep gives every node's reach probabilities, all terminals are then
        valued together, and a backward sweep propagates values and updates
        regrets. Same arithmetic as the recursive ``_cfr`` (tested).
        """
        o, f = 1 - p, self.flat
        reach_p, reach_o, values = self._reach[p], self._reach[o], self._values_buffer[p]
        reach_p[0], reach_o[0] = self.ranges[p], self.ranges[o]
        # numba looks up the types of a call that leaves out defaults the slow way: 0.15 ms each time.
        ck.forward(*f.links, p, self._sigma[p], self._sigma[o], reach_p, reach_o, 0, -1)
        self._terminals(p, reach_o, reach_p, values)
        ck.backward(*f.links, p, self._sigma[p], values, self._regrets[p], self._sums[p], reach_p,
                    *self._schedule(), ck.TRAIN)

    def _terminal_plan(self, p: int, skip=()) -> tuple:
        """Fixed bookkeeping for ``_terminals``: node ids, folds with their payoffs, leaves grouped by equity."""
        key = (p, bool(skip))
        if key not in self._terminal_plans:
            f = self.flat
            ids = np.array([i for i in self._terminal_ids if i not in skip], dtype=np.int64)
            folds = np.flatnonzero(f.kind[ids] == ck.FOLD_KIND)
            at = ids[folds]
            paid = np.where(f.folder[at] == p, 0.0, f.won[at]) - f.bets[at, p]
            groups: dict = {}
            for k, i in enumerate(ids):
                if f.kind[i] == ck.LEAF_KIND:
                    groups.setdefault(self._leaf_key(i), []).append(k)
            leaves = [(g, np.array(cols), ids[cols], f.won[ids[cols]], -f.bets[ids[cols], p])
                      for g, cols in groups.items()]
            self._terminal_plans[key] = (ids, folds, at, paid, leaves)
        return self._terminal_plans[key]

    def _terminals(self, p: int, reach_o: np.ndarray, reach_p: np.ndarray | None, values: np.ndarray,
                   skip=()) -> None:
        """``_terminal`` for every terminal (except ``skip``) at once, written into ``values``."""
        ids, folds, fold_ids, paid, leaves = self._terminal_plan(p, skip)
        if not len(ids):
            return
        reach = np.empty((reach_o.shape[1], len(ids)))
        ck.gather(reach_o, ids, reach)
        mass = self.payoffs.mass(p, reach)
        if len(folds):
            ck.settle(values, fold_ids, folds, paid, paid, np.empty((0, 0)), mass)
        for key, cols, at, pots, lost in leaves:
            part = reach if len(cols) == len(ids) else reach[:, cols]
            ck.settle(values, at, cols, pots, lost, np.ascontiguousarray(self._leaf_equity(key, p, part)), mass)

    def _cfr(self, node_id: int, p: int, reach_p: np.ndarray, reach_o: np.ndarray) -> np.ndarray:
        """Recursive reference for ``_traverse``, kept for the tests."""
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
        weight, discount = self._schedule()
        regrets = self.regrets[node_id]
        np.maximum(discount * regrets + values - value, 0.0, out=regrets)
        self.strategy_sum[node_id] += weight * reach_p * sigma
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
        shared = self.tree.pot if not self.tree.rake.share else sum(self.expected_values())  # rake leaves less than the pot
        return (br[0] + br[1] - shared) / 2

    def exploitability_pct(self) -> float:
        root = self.tree.nodes[0]
        return 100 * self.exploitability() / (self.tree.pot + root.bets[0] + root.bets[1])


class BulkSolver(StreetSolver):
    """A street solver that also evaluates in whole-tree sweeps, for leaves that are valued
    together (river subtrees, value models) and may need both players' reach."""

    _mode = ck.TRAIN

    def _values(self, node_id: int, p: int, reach_o: np.ndarray, best: bool) -> np.ndarray:
        f, o = self.flat, 1 - p
        sigma = [np.empty_like(s) for s in self._sigma]
        for i, node in enumerate(self.tree.nodes):
            if node.kind == DECISION:
                sigma[node.player][f.row[i]:f.row[i] + len(node.actions)] = self.average_strategy(i)
        own = np.zeros((len(f), len(self.ranges[p])))
        reach = np.zeros((len(f), len(self.ranges[o])))
        own[0], reach[0] = self.ranges[p], self.ranges[o]
        ck.forward(*f.links, p, sigma[p], sigma[o], own, reach, 0, -1)
        reach[:] = 0  # only the subtree matters: the opponent arrives at ``node_id`` with ``reach_o``
        reach[node_id] = reach_o
        ck.forward(*f.links, p, sigma[p], sigma[o], own, reach, node_id, f.end(node_id))
        values = np.empty_like(own)
        self._mode = ck.BEST if best else ck.AVERAGE
        try:
            self._terminals(p, reach, own, values)
        finally:
            self._mode = ck.TRAIN
        ck.backward(*f.links, p, sigma[p], values, self._regrets[p], self._sums[p], own, 0.0, 1.0,
                    ck.BEST if best else ck.AVERAGE)
        return values[node_id]
