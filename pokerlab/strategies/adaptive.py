"""GTO first; reads on top, inside limits that do not depend on the read.

``AdaptiveStrategy`` plays the GTO solution against everybody it has no convincing read on: the record of an opponent
must say with at least ``convinced`` that it does not play like a balanced player (``exploit.belief``). Then every solve
goes on with the opponent locked to the picture its record paints, and we lean toward the answer. What it never does,
however sure the read:

* **Risk more than ``risk`` of the pot.** An opponent who knew exactly how we adjusted could win at most that much more on
  this street than from our balanced play (``solver.safe``). Before the flop the limit is ``preflop_risk`` big blinds a hand.
* **Make a play that is worse either way.** An action is dropped if one the solution plays more often beats it by more than
  ``slack`` of the pot, both against a balanced opponent and against the opponent we think we have. (More often, because the
  solver hardly works out what follows actions it does not play: what they seem to be worth proves nothing.)
* **Bet the river for nothing.** A bet or raise that hardly any worse hand calls and hardly any better hand folds to
  is a check (or a call). Before the river such a bet can still be right, because worse hands fold that could improve.
* **Fold for free.** There is no such action in the solver's trees.

``style`` makes it play like a person instead of a machine (``HumanStyle``): ``pro``, ``regular`` or ``casual``.
With three to six players the stored blueprint plays before the flop, without reads; the rest applies to pots that are
heads-up after it. Pots with three or four players are solved without reads, as in ``exploit``.
"""

from __future__ import annotations

import dataclasses
import math
import random
import zlib
from dataclasses import dataclass, field

import numpy as np

from pokerlab.agents.preflop import hand_class
from pokerlab.engine.observations import Street
from pokerlab.solver.postflop import SpotSolution
from pokerlab.solver.preflop import CLASSES
from pokerlab.solver.ranges import COMBOS, _strengths, card_mask, expand_classes
from pokerlab.solver.safe import against_balanced, lean, twin
from pokerlab.solver.street import DECISION
from pokerlab.strategies.exploit import ExploitStrategy, belief
from pokerlab.strategies.gto import GTOStrategy

RAISING = ("bet", "raise", "allin")
PLAYED = 0.1  # an action the solution plays at least this often has a value to go by


def pointless(spot: SpotSolution, at: int, combo: int, least: float = 0.02) -> list[str]:
    """Bets and raises on the river that make fewer than ``least`` of the opponent's hands either call with a worse hand
    or fold one that is not worse."""
    node, solver = spot.tree.nodes[at], spot.solver
    them = 1 - node.player
    theirs = spot.combos[them]
    ours = COMBOS[combo]
    apart = np.array([not set(COMBOS[c]) & set(ours) for c in theirs])
    reach = solver.average_reach(them)[at] * apart
    if reach.sum() <= 0:
        return []
    rank, mine = _strengths(theirs, spot.board), _strengths(np.array([combo]), spot.board)[0]
    out = []
    for action, child in zip(node.actions, node.children):
        answer = spot.tree.nodes[child]
        if not action.startswith(RAISING) or answer.kind != DECISION:
            continue
        sigma = solver.average_strategy(child)
        good = np.zeros(len(theirs))
        for a, name in enumerate(answer.actions):
            if name == "call":
                good += sigma[a] * (rank < mine)
            elif name == "fold":
                good += sigma[a] * (rank >= mine)
        if (reach @ good) / reach.sum() < least:
            out.append(action)
    return out


@dataclass
class HumanStyle:
    """Plays like a person: one clear choice where the solver mixes, small slips that rarely cost much, habits, round bets.

    ``budget`` caps what all of this may cost at one decision, as a share of the pot and measured against a balanced
    opponent. ``sharpen``: how strongly the likeliest action is preferred. ``slips``: a slip is as likely as its price
    is small, on this scale (share of the pot). ``routine``: how often it does the same with the same kind of hand in the
    same kind of spot. ``habits``: log odds added to an action in a kind of situation (``HABITS``)."""

    budget: float
    sharpen: float = 1.5
    slips: float = 0.02
    routine: float = 0.6
    habits: dict[str, float] = field(default_factory=dict)
    seed: int | str = 0

    def adjust(self, probs: dict[str, float], values: dict[str, float], pot: float, tags: dict[str, list[str]]) -> dict[str, float]:
        """New odds for the actions. ``values`` in chips against a balanced opponent; ``tags``: habits that concern each action."""
        total = sum(probs.values())
        base = {a: max(p, 0.0) / total for a, p in probs.items()}
        if len(base) < 2 or not values:
            return base
        top = max(v for a, v in values.items() if base[a] >= min(PLAYED, max(base.values())))
        values = {a: min(v, top) for a, v in values.items()}  # nobody is drawn to an action by a value that was never worked out
        near = {a: math.exp((values[a] - top) / max(self.slips * pot, 1e-9)) for a in base}
        scale = sum(near.values())
        wish = {a: (0.85 * base[a] ** self.sharpen + 0.15 * near[a] / scale) * math.exp(sum(self.habits.get(t, 0.0) for t in tags.get(a, ())))
                for a in base}
        total = sum(wish.values())
        wish = {a: w / total for a, w in wish.items()}
        cost = sum((base[a] - wish[a]) * values[a] for a in base)
        share = 1.0 if cost <= self.budget * pot else self.budget * pot / cost
        return {a: (1 - share) * base[a] + share * wish[a] for a in base}

    def sharper(self, probs: dict) -> dict:
        """The likelier actions still likelier, where nothing says what they are worth."""
        wish = {a: max(p, 0.0) ** self.sharpen for a, p in probs.items()}
        total = sum(wish.values()) or 1.0
        return {a: w / total for a, w in wish.items()}

    def pick(self, probs: dict[str, float], kind: tuple, rng: random.Random) -> dict[str, float]:
        """With chance ``routine`` the choice this player always makes with this kind of hand in this kind of spot, for certain."""
        if rng.random() >= self.routine:
            return probs
        u, acc = random.Random(zlib.crc32(repr((self.seed, kind)).encode())).random(), 0.0
        for a, p in probs.items():
            acc += p
            if u < acc:
                return {a: 1.0}
        return probs

    @staticmethod
    def round_chips(amount: float, big_blind: float) -> int:
        """Half big blinds up to 20 of them, whole ones above, fives of them above 100."""
        unit = big_blind * (0.5 if amount < 20 * big_blind else 1 if amount < 100 * big_blind else 5)
        return int(round(amount / unit) * unit)


HABITS = ("river_bluff", "big_fold", "small_call", "raise", "barrel", "open")
SKILL = {  # budget per decision (share of the pot), spread of the habits, sharpen, slips, routine
    "pro": (0.002, 0.15, 1.3, 0.01, 0.6),
    "regular": (0.01, 0.4, 1.8, 0.03, 0.75),
    "casual": (0.04, 0.9, 2.5, 0.08, 0.85),
}
# What people tend to do whoever they are: bluff too little on the river, fold too much to big bets, call small ones, raise too little.
TENDENCY = {"river_bluff": -1.0, "big_fold": 0.7, "small_call": 0.7, "raise": -0.7, "barrel": -0.3, "open": 0.0}


def human_style(skill: str, seed: int | str = 0) -> HumanStyle:
    """A player of this skill with habits of its own (the seed decides which)."""
    if skill not in SKILL:
        raise ValueError(f"unknown style {skill!r}; choose from {sorted(SKILL)}")
    budget, spread, sharpen, slips, routine = SKILL[skill]
    rng = random.Random(f"habits-{seed}")
    return HumanStyle(budget, sharpen, slips, routine, {h: spread * (TENDENCY[h] + rng.gauss(0, 1)) for h in HABITS}, seed)


class AdaptiveStrategy(ExploitStrategy):
    name = "adaptive"

    def __init__(self, seed: int | str = 0, risk: float = 0.02, preflop_risk: float = 0.02, convinced: float = 0.2,
                 slack: float = 0.01, max_lock: float = 0.9, style: str | None = None, **params) -> None:
        super().__init__(seed, max_lock=max_lock, **params)
        self.risk, self.preflop_risk, self.convinced, self.slack = risk, preflop_risk, convinced, slack
        self.style = human_style(style, seed) if style else None
        if self._table_options:
            self._table_options["exploit"] = "adaptive"
            self._table_options["style"] = style
            self._table_options["solver"].update(risk=risk, preflop_risk=preflop_risk, convinced=convinced, slack=slack, style=style)

    # --- leaning on a read ---------------------------------------------------------

    def _solve(self, board, state, to_act, locks=None, sizing=None) -> SpotSolution:
        self._board = tuple(board)
        spot = GTOStrategy._solve(self, board, state, to_act, locks if locks is not None else {}, sizing)
        read = self._locks(to_act) if locks is None else None
        found = read(spot.solver, spot.combos) if read else {}
        found = {i: (weight / self.max_lock, fixed) for i, (weight, fixed) in found.items() if weight >= self.max_lock * self.convinced}
        if locks is not None or not found and self.read_range is None:
            return spot
        me = self.post_player[self.me]
        theirs = None if self.read_range is None else self.read_range[spot.combos[1 - me]]
        pot = spot.tree.pot + sum(spot.tree.nodes[0].bets)
        self._note_trust("leaned", *lean(spot.solver, me, found, spot.solver.iterations, self.risk * pot, theirs, most=self.max_lock))
        return spot

    def _note_trust(self, what: str, trust: float, share: float) -> None:
        self.stats[what] += 1
        self.stats[f"{what}_trust"] += trust
        self.stats[f"{what}_share"] += share

    # The opponent's hands are followed twice: in ``ranges`` as if it played like the solution, which is what balanced play and
    # the limit go by, and in ``read_range`` as the player we take it for (None: no difference).

    def _new_hand(self, obs, seat=None) -> None:
        super()._new_hand(obs, seat)
        self.read_range = None

    def _new_multiway_hand(self, obs, seat=None) -> None:
        GTOStrategy._new_multiway_hand(self, obs, seat)
        k = self.post_player[self.villain]
        solved = self.ranges[k]
        super()._new_multiway_hand(obs, seat)
        self.read_range = None if np.array_equal(self.ranges[k], solved) else self.ranges[k]
        self.ranges[k] = solved

    def take_over(self, obs, ranges) -> None:
        super().take_over(obs, ranges)
        self.read_range = None

    def _enter_street(self, street, board) -> None:
        first, k = self.ranges is None, self.post_player[self.villain]
        super()._enter_street(street, board)
        unread = getattr(self.preflop, "unread", None) if first else None
        if unread is not None:
            self.read_range = self.ranges[k]
            reach = unread.range_after(self.pf_path, self.pre_player[self.villain])
            self.ranges[k] = expand_classes(dict(zip(CLASSES, reach))) * card_mask(board)
        elif self.read_range is not None:
            self.read_range = self.read_range * card_mask(board)

    def _apply(self, spot, node: int, idx: int, actor: int) -> None:
        them = self.post_player[self.villain]
        if actor != them or (self.read_range is None and getattr(spot.solver, "balanced", None) is None):
            super()._apply(spot, node, idx, actor)
            return
        before = self.ranges[them] if self.read_range is None else self.read_range
        read = before * spot.full_strategy(node)[idx]
        self.read_range = read if read.sum() > 1e-9 * before.sum() else before
        with against_balanced(spot.solver, 1 - them):
            super()._apply(spot, node, idx, actor)

    def _preflop_weight(self, n, counts, solved):
        sure = max(belief([(counts[k], n, min(max(solved[k], 0.01), 0.99))])[0] for k in counts)
        return self.max_lock * sure if sure >= self.convinced else 0.0

    def _with_read(self, base, read):
        """A preflop solution that uses a read, held to the limit like the ones after the flop."""
        me, new = 1 - self.pre_player[self.villain], {i: lock for i, lock in read.solver.locks.items() if i not in base.solver.locks}
        safe = dataclasses.replace(base, solver=twin(base.solver))
        found = {i: (weight / self.max_lock, fixed) for i, (weight, fixed) in new.items()}
        self._note_trust("preflop_leaned", *lean(safe.solver, me, found, 400, self.preflop_risk * base.big_blind, most=self.max_lock))
        safe.unread = base
        return safe

    # --- fundamentals and style ------------------------------------------------------

    def _refine(self, obs, spot, at: int, probs: dict[str, float], values: dict[str, float]) -> dict[str, float]:
        """The odds of our actions after the rules no read can switch off, and in this player's style."""
        if not values or len(probs) < 2:
            return probs
        preflop = obs.street == Street.PREFLOP
        node = spot.tree.nodes[at]
        scale = self.scale if preflop else 1.0
        pot = (spot.tree.pot + sum(node.bets)) * scale
        balanced = values
        if preflop and getattr(spot, "unread", None) is not None:
            self.preflop, read = spot.unread, self.preflop
            balanced = self._preflop_values(hand_class(obs.hole_cards))
            self.preflop = read
        elif getattr(spot.solver, "balanced", None) is not None:
            with against_balanced(spot.solver, node.player):
                balanced = self._spot_values(spot, self._own, at) or values
        bad = set(pointless(spot, at, self._own)) if obs.street == Street.RIVER else set()
        fair = [a for a in probs if a not in bad]  # never empty: checking, calling and folding are not bets
        bad |= {a for a in fair for b in fair
                if probs[b] >= max(probs[a], PLAYED)
                and values[b] - values[a] > self.slack * pot and balanced[b] - balanced[a] > self.slack * pot}
        kept = {a: p for a, p in probs.items() if a not in bad}
        if sum(kept.values()) <= 1e-9:  # everything it would have done is ruled out: the best of the rest
            best = max((a for a in probs if a not in bad), key=lambda a: min(values[a], balanced[a]))
            kept = {best: 1.0}
        dropped = 1 - sum(kept.values()) / max(sum(probs.values()), 1e-12)
        if dropped > 1e-9:
            self.stats["ruled_out"] += dropped
        total = sum(kept.values())
        out = {a: kept.get(a, 0.0) / total for a in probs}
        return self._in_style(obs, node, out, balanced, pot, bad) if self.style else out

    def _in_style(self, obs, node, probs, values, pot: float, bad: set) -> dict[str, float]:
        choices = {a: p for a, p in probs.items() if a not in bad}
        to_call = max(node.bets) - node.bets[node.player]
        tags: dict[str, list[str]] = {a: [] for a in choices}
        for a in choices:
            if a.startswith(RAISING):
                tags[a].append("open" if obs.street == Street.PREFLOP else "raise" if to_call > 0 else "barrel")
                if obs.street == Street.RIVER and values.get("check", values.get("call", 0.0)) < 0.25 * pot:
                    tags[a].append("river_bluff")  # a hand that does not win much by itself
            elif a == "fold" and to_call >= 0.35 * pot:
                tags[a].append("big_fold")
            elif a == "call" and 0 < to_call < 0.25 * pot:
                tags[a].append("small_call")
        human = self.style.adjust(choices, {a: values[a] for a in choices}, pot, tags)
        self.stats["style_cost_bb"] += sum((probs[a] - human[a]) * values[a] for a in choices) / self.big_blind
        best = max(choices, key=lambda a: values[a])
        hand = (hand_class(obs.hole_cards) if obs.street == Street.PREFLOP
                else round(4 * values.get("check", values.get("call", 0.0)) / pot))  # how good, in quarters of the pot
        kind = (int(obs.street), node.player, best, tuple(a.split(":")[0] for a in choices),
                round(math.log2(max(to_call / pot, 1e-3))), hand)
        human = self.style.pick(human, kind, self.rng)
        return {a: human.get(a, 0.0) for a in probs}

    def _to_action(self, obs, label, amount, preflop, tree_call_level=0.0):
        action = super()._to_action(obs, label, amount, preflop, tree_call_level)
        if self.style and action.amount and label.startswith(("bet", "raise")):
            to = self.style.round_chips(action.amount, obs.big_blind)
            if obs.min_raise_to <= to <= obs.max_raise_to:
                action = type(action)(action.type, to)
        return action
