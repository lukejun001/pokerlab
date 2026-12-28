"""Local best response (LBR): an opponent that maximally exploits a known strategy.

LBR (Lisy & Bowling, "Eqilibrium Approximation Quality of Current No-Limit
Poker Bots", 2017) is the standard way to measure how exploitable a poker
strategy is when an exact best response is out of reach. It is given the
target's strategy but not the target's cards, and at each decision it:

1. keeps the target's range: the probability of every hole-card combo given
   the public actions so far and the target's strategy;
2. values every candidate action greedily, assuming that after the action
   both players just check or call down:

   * fold: 0;  check/call: ``WP * pot - to_call``;
   * bet/raise to ``T``: ``FP * pot + (1 - FP) * (WPc * final_pot - added)``,
     where ``FP`` is the target's fold probability against that bet (from its
     strategy, combo by combo) and ``WPc`` our equity against the hands that
     continue;

3. takes the action of highest value.

The winnings of LBR in actual play are a lower bound on the target's
exploitability, however rough its model is: any approximation in LBR only
makes it weaker. Its bet sizes include sizes the target never solved for
(``extra_sizes``), which is how translation weaknesses show up.

Here the target must be ``GTOStrategy`` or a subclass (``gto``, ``exploit``).
A *shadow* copy of it, built with the same parameters and fed the same public
history, reproduces the target's range tracking and solves (``GTOStrategy.track``).
The target's response to each LBR bet comes from the solved spot at LBR's
decision; for sizes outside that tree, from the neighbouring solved sizes
mixed with the target's own pseudo-harmonic translation.

With ``deep=True`` bets, calls and checks inside the solved tree are valued by a
full best response instead of the greedy check-down: LBR may bet, face raises
and act again on this street and, on the turn, on the river too
(``_deep_values``). Off-tree sizes keep the greedy value, which understates
them. It is a stronger attacker, at the cost of one more solve per turn.

Preflop, LBR plays the target's own preflop solution for its seat (``preflop:
target``), so the measurement is of the postflop play, or calls/checks with
every hand (``preflop: call``) as in the paper's LBR variants.

With three to six players the target must solve pots live (``exploit``,
``blueprint?exploit=true`` or ``blueprint?search=true``). LBR then attacks the
pots that are heads-up on the flop, the ones the target solves; before the flop
and in bigger pots it plays the target's blueprint, or the blueprint at
``attacker``: a best response trained with ``solver.blueprint --attack``. The
other seats are all taken to play the target's strategy.

``preflop: sizes`` (three to six players) looks for raise sizes the target
answers badly. Before each preflop decision it asks a copy of the target how
every player left would answer raises of ``preflop_sizes`` big blinds and
all-in, and makes the best one when it beats calling or raising normally by
``edge`` big blinds. Everyone is taken to check the hand down after a call.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Any

import numpy as np

from pokerlab.agents.base import Agent
from pokerlab.agents.heuristics import all_in, check_or_call
from pokerlab.agents.preflop import hand_class
from pokerlab.engine.actions import Action, ActionType
from pokerlab.engine.observations import ActionRecord, Observation, PublicHandRecord, Street
from pokerlab.solver.lookahead import LookaheadSolver
from pokerlab.solver.preflop import CLASSES, class_equity, pair_counts
from pokerlab.solver.ranges import card_mask, combo_index, equity_matrices
from pokerlab.solver.street import DECISION
from pokerlab.strategies.base import load_strategy
from pokerlab.strategies.blueprint import BlueprintStrategy
from pokerlab.strategies.gto import GTOStrategy, pseudo_harmonic

BETS = ("bet", "raise")


class LBRAgent(Agent):
    archetype = "LBR"

    def __init__(
        self,
        agent_id: str | None = None,
        seed: int | str = 0,
        target: str = "gto",
        target_params: dict[str, Any] | None = None,
        preflop: str = "target",
        extra_sizes: tuple[float, ...] = (0.5, 1.25, 2.0),
        equity_samples: int = 40,
        deep: bool = False,
        deep_iterations: int = 40,
        attacker: str | None = None,
        preflop_sizes: tuple[float, ...] = (5, 12, 30),
        edge: float = 0.3,
    ) -> None:
        super().__init__(agent_id, seed, target=target, target_params=target_params, preflop=preflop,
                         extra_sizes=extra_sizes, equity_samples=equity_samples, deep=deep,
                         deep_iterations=deep_iterations, attacker=attacker,
                         preflop_sizes=preflop_sizes, edge=edge)
        self.shadow = load_strategy(target, seed=f"{seed}-shadow", **(target_params or {}))
        self._copy = self.shadow  # the whole target; ``shadow`` is the part of it that solves
        if isinstance(self.shadow, BlueprintStrategy) and self.shadow.search:
            self.shadow = self.shadow.search
        solves = isinstance(self.shadow, GTOStrategy)
        if not solves and not (preflop == "sizes" and isinstance(self.shadow, BlueprintStrategy)):
            raise TypeError(f"LBR needs a solver-based target ('gto', 'exploit'), not {target!r}")
        if preflop not in ("target", "call", "sizes"):
            raise ValueError("preflop must be 'target', 'call' or 'sizes'")
        self.preflop_sizes, self.edge = tuple(float(x) for x in preflop_sizes), edge
        self._size_plans: dict = {}  # preflop situation -> best odd raise for each class
        self.preflop_mode = preflop
        self.extra_sizes = tuple(float(x) for x in extra_sizes)
        self.equity_samples = equity_samples
        self.deep = deep
        self.deep_iterations = deep_iterations
        self._attacker, self._table_seed = attacker, f"{seed}-table"
        self._table: BlueprintStrategy | None = None  # what we play outside the pots we attack, once at a full table
        self._river_plan: tuple | None = None  # (spot, its solver with the river attached)
        self.stats: Counter = Counter()
        self.last_error: str | None = None
        self._broken_hand: int | None = None
        self._seat: dict[int, int] = {}  # hand id -> our seat, for attributing results
        self._tags: dict[int, set[str]] = {}  # hand id -> what we did postflop

    # --- entry points ----------------------------------------------------------

    def new_hand(self, hand_id: int) -> None:
        super().new_hand(hand_id)
        self._copy.new_hand(hand_id)
        if self._table:
            self._table.new_hand(hand_id)

    def act(self, obs: Observation) -> Action:
        if self._broken_hand == obs.hand_id:
            return check_or_call(obs)
        self._seat[obs.hand_id] = obs.seat
        if obs.num_players != 2 and not self._attackable(obs):
            if self.preflop_mode == "sizes" and self._table and obs.street == Street.PREFLOP:
                action = self._size_attack(obs)
                if action:
                    return action
            return self._table.decide(obs) if self._table else check_or_call(obs)
        try:
            target_seat = self._target_seat(obs)
            self.shadow.track(obs, target_seat)
            if obs.street == Street.PREFLOP:
                return self._preflop(obs)
            return self._postflop(obs)
        except Exception as exc:  # never crash a run; finish the hand passively
            self._broken_hand = obs.hand_id
            self.stats["broken_hands"] += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            return check_or_call(obs)

    def _attackable(self, obs: Observation) -> bool:
        """At a full table: whether the target solves this pot live."""
        if self._table is None and 3 <= obs.num_players <= 6:
            whole = self._copy if isinstance(self._copy, BlueprintStrategy) else getattr(
                self._copy, "_blueprint", lambda players: None)(obs.num_players)
            if whole is None:
                raise TypeError("with three to six players LBR needs a target that plays the blueprint and solves live")
            self._whole, self.shadow = whole, whole.search
            path = {"path": self._attacker} if self._attacker else {}
            self._table = BlueprintStrategy(seed=self._table_seed, **path)
            self._table.stats = Counter()  # its counts would mix with the net:/hands: ones
        return self._table is not None and self.shadow is not None and self._table._near_solved_depth(obs) and self.shadow._heads_up_pot(obs)

    def _size_attack(self, obs: Observation) -> Action | None:
        """A raise of unusual size worth more than normal play, if the target's answers allow one."""
        if not obs.can(ActionType.RAISE) or not self._table._near_solved_depth(obs):
            return None
        key = (obs.history and tuple((a.seat, a.type, a.amount) for a in obs.history), obs.seat, obs.button_seat, obs.stacks)
        if key not in self._size_plans:
            bb, level = obs.big_blind, obs.current_bet
            normal = 2.5 * level if level <= bb else 3 * level
            sizes = [int(s * bb) for s in self.preflop_sizes if s * bb > 1.6 * normal and s * bb < 0.7 * obs.max_raise_to]
            odd = [(s, self._raise_value(obs, s)) for s in [*sizes, obs.max_raise_to]]
            usual = self._raise_value(obs, int(max(obs.min_raise_to, min(normal, obs.max_raise_to))))
            self._size_plans[key] = [(s, v) for s, v in odd if v is not None], usual
        odd, usual = self._size_plans[key]
        if not odd:
            return None
        k = CLASSES.index(hand_class(obs.hole_cards))
        size, value = max(((s, float(v[k])) for s, v in odd), key=lambda x: x[1])
        weights = [self._whole._preflop_range(obs, s) for s in obs.seat_positions
                   if s != obs.seat and obs.in_hand[s] and obs.bets[s] == obs.current_bet > obs.big_blind]
        call = 0.0
        if weights and weights[0] is not None:
            reach = pair_counts()[k] * weights[0]
            equity = float(reach @ class_equity()[k] / max(reach.sum(), 1e-12))
            call = equity * (obs.pot + obs.to_call) - obs.to_call
        if value <= max(0.0, call, float(usual[k]) if usual is not None else 0.0) + self.edge * obs.big_blind:
            return None
        tag = "preflop_allin" if size >= obs.max_raise_to else f"preflop_raise_{size / obs.big_blind:g}bb"
        self.stats[f"decisions:{tag}"] += 1
        self._tags.setdefault(obs.hand_id, set()).add(tag)
        return all_in(obs) if size >= obs.max_raise_to else Action(ActionType.RAISE, size)

    def _raise_value(self, obs: Observation, to: int) -> np.ndarray | None:
        """Chips each of the 169 classes gains by raising to ``to``: the pot when all fold, or its equity against
        the first player who does not (the rest then fold)."""
        size, counts, equity = len(obs.stacks), pair_counts(), class_equity()
        added = to - obs.bets[obs.seat]
        bets, stacks, live = list(obs.bets), list(obs.stacks), list(obs.in_hand)
        bets[obs.seat], stacks[obs.seat] = to, obs.stack - added
        history = [*obs.history, ActionRecord(obs.seat, Street.PREFLOP, ActionType.RAISE, to, stacks[obs.seat] == 0)]
        alone, value = np.ones(len(CLASSES)), np.zeros(len(CLASSES))
        for k in range(1, size):
            s = (obs.seat + k) % size
            if not live[s] or not obs.seat_positions.get(s) or stacks[s] == 0:
                continue
            seen = replace(obs, seat=s, hole_cards=(0, 1), bets=tuple(bets), stacks=tuple(stacks), in_hand=tuple(live),
                           history=tuple(history), pot=obs.pot + added)
            policy, reach = self._whole.preflop_policy(seen), self._whole._preflop_range(seen, s)
            if policy is None:
                return None
            weights = counts * (np.ones(len(CLASSES)) if reach is None else reach)
            stay = weights @ (1 - policy[0]) / np.maximum(weights.sum(axis=1), 1e-12)
            going = weights * (1 - policy[0])
            share = (going * equity).sum(axis=1) / np.maximum(going.sum(axis=1), 1e-12)
            matched = min(to, bets[s] + stacks[s])
            cost = matched - obs.bets[obs.seat]
            value += alone * stay * (share * (obs.pot + cost + matched - bets[s]) - cost)
            alone = alone * (1 - stay)
            live[s] = False
            history.append(ActionRecord(s, Street.PREFLOP, ActionType.FOLD, 0, False))
        return value + alone * obs.pot

    @staticmethod
    def _target_seat(obs: Observation) -> int:
        return next(s for s in obs.seat_positions if s != obs.seat and obs.in_hand[s])

    def observe_hand(self, record: PublicHandRecord) -> None:
        self._copy.observe_hand(record)
        if self._table:
            self._table.observe_hand(record)
        seat = self._seat.pop(record.hand_id, None)
        tags = self._tags.pop(record.hand_id, set()) or {"no_postflop_decision"}
        if seat is None or seat not in record.net:
            return
        net = record.net[seat]
        for tag in tags | {"all"}:  # chips won in hands where we did this (a hand can count twice)
            self.stats[f"net:{tag}"] += net
            self.stats[f"hands:{tag}"] += 1

    def diagnostics(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.stats.items()}

    # --- preflop -----------------------------------------------------------------

    def _preflop(self, obs: Observation) -> Action:
        if self.preflop_mode == "call":
            return check_or_call(obs)
        sh = self.shadow
        node = sh.preflop.tree.nodes[sh.pf_node]
        if node.kind != DECISION or node.player != sh.pre_player[obs.seat]:
            raise RuntimeError("preflop tree out of sync")
        probs = sh.preflop.strategy(sh.pf_node, hand_class(obs.hole_cards))
        r, acc, label = self.rng.random(), 0.0, node.actions[-1]
        total = sum(max(0.0, p) for p in probs.values()) or 1.0
        for a in node.actions:
            acc += max(0.0, probs[a]) / total
            if r < acc:
                label = a
                break
        idx = node.actions.index(label)
        return sh._to_action(obs, label, node.amounts[idx], preflop=True, tree_call_level=max(node.bets))

    # --- postflop ------------------------------------------------------------------

    def _postflop(self, obs: Observation) -> Action:
        sh = self.shadow
        sh._enter_street(obs.street, obs.board)
        me = sh.post_player[obs.seat]
        them = 1 - me
        spot, node_id = sh.spot, sh.spot_node
        usable = (spot is not None and sh.spot_street == obs.street
                  and spot.tree.nodes[node_id].kind == DECISION and spot.tree.nodes[node_id].player == me)
        if not usable:  # the same solve the target makes when it sees our action
            state = sh._street_state(obs.history, len(obs.history), obs)
            spot = sh._solve(obs.board, state, to_act=me)
            node_id = 0
            sh.spot, sh.spot_node, sh.spot_street = spot, 0, obs.street
            self.stats["solves"] += 1
        node = spot.tree.nodes[node_id]

        weights = sh.ranges[them] * card_mask(obs.hole_cards)
        if weights.sum() <= 0:
            raise RuntimeError("empty target range")
        equity, valid, cols = self._equity(combo_index(obs.hole_cards), weights, obs.board)

        def win_prob(w: np.ndarray) -> float:
            mass = float(w[cols] @ valid)
            return float(w[cols] @ equity) / mass if mass > 0 else 0.5

        target_seat = self._target_seat(obs)
        pot, to_call = obs.pot, obs.to_call
        my_bet, opp_bet = obs.bets[obs.seat], obs.bets[target_seat]
        my_stack, opp_stack = obs.stack, obs.stacks[target_seat]
        wp = win_prob(weights)

        deep = self._deep_values(spot, node_id, me, combo_index(obs.hole_cards)) if self.deep else {}
        options: list[tuple[float, str, Action]] = []
        if to_call > 0:
            options.append((0.0, "fold", Action.fold()))
            call = min(to_call, my_stack)
            pot_eff = pot - (to_call - call)  # an uncalled excess goes back
            options.append((deep.get("call", wp * (pot_eff + call) - call), "call", check_or_call(obs)))
        else:
            options.append((deep.get("check", wp * pot), "check", check_or_call(obs)))

        if obs.can(ActionType.BET) or obs.can(ActionType.RAISE):
            for size, fold_vec, kind in self._bet_responses(spot, node_id, them, obs):
                target = min(max(size, obs.min_raise_to), obs.max_raise_to)
                matched = min(target, opp_bet + opp_stack)  # the most the target can put in
                added = matched - my_bet
                fold_p = float(weights @ fold_vec) / float(weights.sum())
                continuing = weights * (1.0 - fold_vec)
                wpc = win_prob(continuing) if continuing.sum() > 0 else wp
                value = fold_p * pot + (1 - fold_p) * (wpc * (pot + added + (matched - opp_bet)) - added)
                if kind == "tree":
                    value = deep.get(size, value)
                if target >= obs.max_raise_to:
                    action, label = all_in(obs), "allin"
                else:
                    move = ActionType.RAISE if obs.can(ActionType.RAISE) else ActionType.BET
                    action = Action(move, int(round(target)))
                    label = f"{'raise' if to_call > 0 else 'bet'}_{kind}"
                options.append((value, label, action))

        best = max(options, key=lambda o: o[0])  # first (passive) option wins ties
        tag = f"{obs.street.name.lower()}_{best[1]}"
        self.stats[f"decisions:{tag}"] += 1
        self._tags.setdefault(obs.hand_id, set()).add(tag)
        return best[2]

    def _deep_values(self, spot, node_id: int, me: int, combo: int) -> dict:
        """Best-response value of each action at ``node_id``, by ``"check"``/``"call"`` or raise-to amount.

        Chips are counted from now, like the greedy values (folding is worth 0). The target
        follows its solved strategy on this street. On the turn, river play under each leaf is
        solved with both players' turn strategies held fixed, which is how the target will
        arrive there; LBR then best-responds on both streets.
        """
        at = np.flatnonzero(spot.combos[me] == combo)
        if not len(at):  # the target's model rules our hand out: keep the greedy values
            self.stats["deep_misses"] += 1
            return {}
        solver = spot.solver
        if len(spot.board) == 4 and not isinstance(solver, LookaheadSolver):
            if self._river_plan is None or self._river_plan[0] is not spot:
                full = LookaheadSolver(solver.tree, solver.ranges, solver.payoffs, spot.combos, spot.board, spot.stacks)
                full.locks = {i: (1.0, solver.average_strategy(i)) for i in solver.regrets}
                full.iterate(self.deep_iterations)
                self._river_plan = (spot, full)
            solver = self._river_plan[1]
        them = 1 - me
        reach = self.shadow.ranges[them][spot.combos[them]]
        mass = solver.payoffs.mass(me, reach)[at[0]]
        if mass <= 0:
            return {}
        node = solver.tree.nodes[node_id]
        out = {}
        for label, amount, child in zip(node.actions, node.amounts, node.children):
            if label == "fold":
                continue
            value = solver._values(child, me, reach, True)[at[0]] / mass + node.bets[me]
            out[label if label in ("check", "call") else amount] = float(value)
        return out

    def _bet_responses(self, spot, node_id: int, them: int, obs: Observation):
        """``(raise-to amount, target fold probability per combo)`` for every bet LBR considers."""
        tree = spot.tree
        node = tree.nodes[node_id]
        b_p, b_o = node.bets[node.player], node.bets[1 - node.player]
        pot_after_call = tree.pot + b_p + b_o + (b_o - b_p)

        def frac(t: float) -> float:
            return (t - b_o) / max(pot_after_call, 1e-9)

        solved = []  # (fraction, amount, fold vector) for the bets in the target's tree
        for label, amount, child in zip(node.actions, node.amounts, node.children):
            if not (label.startswith(BETS) or label == "allin"):
                continue
            c = tree.nodes[child]
            fold = np.zeros(1326)
            if c.kind == DECISION and c.player == them and "fold" in c.actions:
                fold = spot.full_strategy(child)[c.actions.index("fold")]
            solved.append((frac(amount), amount, fold))
        if not solved:
            return []
        solved.sort(key=lambda s: s[0])
        out = [(amount, fold, "tree") for _, amount, fold in solved]
        top = obs.max_raise_to or 0
        for f in self.extra_sizes:
            amount = b_o + f * pot_after_call
            if amount >= top or (obs.min_raise_to and amount < obs.min_raise_to):
                continue
            if any(abs(amount - a) <= 0.05 * pot_after_call for a, _, _ in out):
                continue
            below = [s for s in solved if s[0] <= f]
            above = [s for s in solved if s[0] >= f]
            if not below:
                fold = above[0][2]
            elif not above:
                fold = below[-1][2]
            else:
                lo, hi = below[-1], above[0]
                p = pseudo_harmonic(f, lo[0], hi[0])
                fold = p * lo[2] + (1 - p) * hi[2]
            out.append((amount, fold, "overbet" if f > 1.0 else "offtree"))
        return out

    def _equity(self, mine: int, weights: np.ndarray, board: tuple[int, ...]):
        """Equity of our combo against each live target combo (and the conflict-free mask)."""
        cols = np.flatnonzero(weights > weights.max() * 1e-4)
        e, v = equity_matrices(np.array([mine]), cols, tuple(board), self.equity_samples, 0)
        return e[0], v[0].astype(float), cols
