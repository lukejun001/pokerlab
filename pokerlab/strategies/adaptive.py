"""GTO first; reads on top, inside limits that do not depend on the read.

``AdaptiveStrategy`` plays the GTO solution, untouched, against everybody it has no convincing read on: the record of an
opponent must say with at least ``convinced`` that it does not play like a balanced player (``exploit.belief``). Balanced players
differ too: heads-up our own GTO play bets half its flops, Slumbot a third. So only more than that is a read. Then every
solve goes on with the opponent locked to the picture its record paints, and we lean toward the answer. What it never does
when it leans, however sure the read:

* **Risk more than ``risk`` of the pot.** An opponent who knew exactly how we adjusted could win at most that much more on
  this street than from our balanced play (``solver.safe``). Before the flop the limit is ``preflop_risk`` big blinds a hand.
* **Bet the river for nothing because of a read.** No read makes us bet or raise more often than the solution does where hardly any
  worse hand of a balanced opponent calls and hardly any better one folds. What the solution itself does there stays: raising
  the best hands, though only equal ones call, is what lets others be bluffs. (Banning those as well gave a perfect opponent up to
  8% of the pot.) What only our read makes pointless, like bluffing somebody who never folds, is a matter of leaning, within the
  limit. Before the river such a bet can still be right, because worse hands fold that could improve.
* **Play a leftover.** An action it would take at most ``LEFTOVER`` of the time is dropped if one it plays more often beats it
  by more than ``slack`` of the pot, both against a balanced opponent and against the opponent we think we have.
* **Fold for free.** There is no such action in the solver's trees.

These rules stay away from the solution itself, and from plays it makes often. A balanced strategy mixes plays that are worth
nearly the same, and which ones it mixes is what protects it. Always dropping the one that looks 1% of the pot worse gave an
opponent who knows the rule 3.4% of the pot on average and up to 15%; dropping leftovers gives 0.1%.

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
from pokerlab.solver.reads import Read
from pokerlab.solver.ranges import COMBOS, _strengths, card_mask, expand_classes
from pokerlab.solver.safe import against_balanced, before_leaning, lean, twin
from pokerlab.solver.street import DECISION
from pokerlab.strategies.exploit import GRID, ExploitStrategy, belief, moved_rate
from pokerlab.strategies.gto import GTOStrategy

RAISING = ("bet", "raise", "allin")
PLAYED = 0.1  # an action the solution plays at least this often has a value to go by
LEFTOVER = 0.05  # one it plays at most this often can go without unbalancing the rest
# How often balanced players fold and raise before the flop, by number of players: with nobody in yet (from middle and late seats), against
# the first raise, and with their own raise raised again. The stored strategy at 100bb, 36,000 hands. The small blind is left out: how often it limps
# is a matter of taste.
BEFORE_FLOP = {
    6: {"middle": (0.79, 0.12), "late": (0.63, 0.29), "open": (0.77, 0.075), "3bet": (0.53, 0.15)},
    5: {"middle": (0.77, 0.14), "late": (0.63, 0.29), "open": (0.73, 0.085), "3bet": (0.57, 0.13)},
    4: {"middle": (0.77, 0.14), "late": (0.63, 0.29), "open": (0.69, 0.09), "3bet": (0.59, 0.10)},
    3: {"middle": (0.77, 0.14), "late": (0.55, 0.38), "open": (0.61, 0.10), "3bet": (0.59, 0.11)},
}
AMONG = 0.3  # how far balanced players are from the normal rates (log odds): our own GTO play and Slumbot, 14,500 hands heads-up


BETWEEN = 0.5  # how far a player is off in one kind of spot before the flop, give or take, from how far it is off in general (log odds)


def expected(seen: list[tuple[float, float, float]], general: float) -> float:
    """How far from normal a player is in one kind of spot, from what it did there and how far it is off in general."""
    chances = np.log(np.exp(-0.5 * ((GRID - general) / BETWEEN) ** 2) + 1e-300)
    for count, n, normal in seen:
        rate = np.clip(moved_rate(normal, GRID), 1e-6, 1 - 1e-6)
        chances += count * np.log(rate) + (n - count) * np.log(1 - rate)
    chances = np.exp(chances - chances.max())
    return float(chances @ GRID / chances.sum())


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


def capped(probs: dict[str, float], most: dict[str, float], best: str) -> dict[str, float]:
    """No action more often than ``most`` allows; the others take over in proportion, or ``best`` does if they are not played."""
    out = {a: min(p, most.get(a, 1.0)) for a, p in probs.items()}
    over = sum(probs.values()) - sum(out.values())
    if over <= 1e-12:
        return probs
    free = {a: out[a] for a in probs if a not in most}
    total = sum(free.values())
    if total <= 1e-9:
        return {**out, best: out[best] + over}
    return {a: p + over * free.get(a, 0.0) / total for a, p in out.items()}


@dataclass
class HumanStyle:
    """Plays like a person: one clear choice where the solver mixes, small slips that rarely cost much, habits, round bets.

    ``budget`` caps what all of this may cost at one decision on average, as a share of the pot, both against the opponent we
    think we have and against a balanced one. ``sharpen``: how strongly the likeliest action is preferred. ``drift``: how often it
    just takes something that looks about as good as the best; it is as likely as its price is small, on the scale of ``slips``
    (share of the pot). ``routine``: how often it does the same with the same kind of hand in the same kind of spot, and ``sees``
    how finely it tells hands apart for that: its exact ``cards``, only their ``class`` (AKs), or just their ``strength``.
    ``habits``: log odds added to an action in a kind of situation (``HABITS``).

    A budget says nothing about what an opponent wins who knows all of this by heart, and that is much more. Groups of hands
    that all do the same are what it lives on. ``pro`` gives it about 0.5% of the pot a street (2.7% together with a read,
    of which 1.8% is the read), ``regular`` 2 to 8%, ``casual`` over 10%. Nobody knows an opponent that well, but the better
    player is also the harder one to read."""

    budget: float
    sharpen: float = 1.0
    slips: float = 0.01
    routine: float = 0.2
    habits: dict[str, float] = field(default_factory=dict)
    seed: int | str = 0
    sees: str = "cards"
    drift: float = 0.05

    def adjust(self, probs: dict[str, float], values: dict[str, float], pot: float, tags: dict[str, list[str]],
               safe: dict[str, float] | None = None, kind: tuple | None = None) -> tuple[dict[str, float], float]:
        """New odds for the actions, and what they cost on average in chips.

        ``values`` in chips against the opponent we think we have, ``safe`` against a balanced one: the budget holds for both.
        ``tags``: habits that concern each action. ``kind``: hand and spot, for the routine."""
        total = sum(probs.values())
        base = {a: max(p, 0.0) / total for a, p in probs.items()}
        if len(base) < 2 or not values:
            return base, 0.0
        values, *others = (self._worked_out(base, v) for v in (values, safe) if v)
        behind = {a: max(max(v.values()) - v[a] for v in (values, *others)) for a in base}
        near = {a: math.exp((min(behind.values()) - x) / max(self.slips * pot, 1e-9)) for a, x in behind.items()}
        scale = sum(near.values())
        wish = {a: ((1 - self.drift) * base[a] ** self.sharpen + self.drift * near[a] / scale) * math.exp(sum(self.habits.get(t, 0.0) for t in tags.get(a, ())))
                for a in base}
        total = sum(wish.values())
        wish = {a: w / total for a, w in wish.items()}
        if kind is not None:
            wish = self.settled(wish, kind)
        cost, *more = (sum((base[a] - wish[a]) * v[a] for a in base) for v in (values, *others))
        share = min([1.0, *(self.budget * pot / c for c in (cost, *more) if c > self.budget * pot)])
        return {a: (1 - share) * base[a] + share * wish[a] for a in base}, share * cost

    @staticmethod
    def _worked_out(base: dict[str, float], values: dict[str, float]) -> dict[str, float]:
        """Nobody is drawn to an action by a value that was never worked out: at most the best one really played."""
        top = max(v for a, v in values.items() if a in base and base[a] >= min(PLAYED, max(base.values())))
        return {a: min(values[a], top) for a in base}

    def sharper(self, probs: dict) -> dict:
        """The likelier actions still likelier, where nothing says what they are worth."""
        wish = {a: max(p, 0.0) ** self.sharpen for a, p in probs.items()}
        total = sum(wish.values()) or 1.0
        return {a: w / total for a, w in wish.items()}

    def settled(self, probs: dict, kind: tuple) -> dict:
        """The odds of a player who, ``routine`` of the time, makes its usual choice with this kind of hand in this kind of spot."""
        u, acc, usual = random.Random(zlib.crc32(repr((self.seed, kind)).encode())).random(), 0.0, max(probs, key=probs.get)
        for a, p in probs.items():
            acc += p
            if u < acc:
                usual = a
                break
        return {a: (1 - self.routine) * p + self.routine * (a == usual) for a, p in probs.items()}

    @staticmethod
    def round_chips(amount: float, big_blind: float) -> int:
        """Half big blinds up to 20 of them, whole ones above, fives of them above 100."""
        unit = big_blind * (0.5 if amount < 20 * big_blind else 1 if amount < 100 * big_blind else 5)
        return int(round(amount / unit) * unit)


HABITS = ("river_bluff", "big_fold", "small_call", "raise", "barrel", "open")
SKILL = {  # budget per decision (share of the pot), spread of the habits, sharpen, slips, routine, what it goes by, drift
    "pro": (0.002, 0.15, 1.0, 0.01, 0.2, "cards", 0.05),
    "regular": (0.01, 0.4, 1.8, 0.03, 0.6, "class", 0.15),
    "casual": (0.04, 0.9, 2.5, 0.08, 0.85, "strength", 0.15),
}
# What people tend to do whoever they are: bluff too little on the river, fold too much to big bets, call small ones, raise too little.
TENDENCY = {"river_bluff": -1.0, "big_fold": 0.7, "small_call": 0.7, "raise": -0.7, "barrel": -0.3, "open": 0.0}


def human_style(skill: str, seed: int | str = 0) -> HumanStyle:
    """A player of this skill with habits of its own (the seed decides which)."""
    if skill not in SKILL:
        raise ValueError(f"unknown style {skill!r}; choose from {sorted(SKILL)}")
    budget, spread, sharpen, slips, routine, sees, drift = SKILL[skill]
    rng = random.Random(f"habits-{seed}")
    return HumanStyle(budget, sharpen, slips, routine, {h: spread * (TENDENCY[h] + rng.gauss(0, 1)) for h in HABITS}, seed, sees, drift)


class AdaptiveStrategy(ExploitStrategy):
    name = "adaptive"
    among = AMONG

    def __init__(self, seed: int | str = 0, risk: float = 0.02, preflop_risk: float = 0.02, convinced: float = 0.2,
                 slack: float = 0.01, max_lock: float = 0.9, style: str | None = None, table_reads: bool = False, **params) -> None:
        super().__init__(seed, max_lock=max_lock, **params)
        self.risk, self.preflop_risk, self.convinced, self.slack = risk, preflop_risk, convinced, slack
        self.style = human_style(style, seed) if style else None
        if self._table_options:
            self._table_options["exploit"] = "adaptive"
            self._table_options["style"] = style
            self._table_options["reads"] = table_reads  # reads before the flop with three to six players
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
        sure = max(belief([(counts[k], n, min(max(solved[k], 0.01), 0.99))], self.among)[0] for k in counts)
        return self.max_lock * sure if sure >= self.convinced else 0.0

    def _with_read(self, base, read):
        """A preflop solution that uses a read, held to the limit like the ones after the flop."""
        me, new = 1 - self.pre_player[self.villain], {i: lock for i, lock in read.solver.locks.items() if i not in base.solver.locks}
        safe = dataclasses.replace(base, solver=twin(base.solver))
        found = {i: (weight / self.max_lock, fixed) for i, (weight, fixed) in new.items()}
        self._note_trust("preflop_leaned", *lean(safe.solver, me, found, 400, self.preflop_risk * base.big_blind, most=self.max_lock))
        safe.unread = base
        return safe

    def preflop_read(self, seat: int, players: int) -> Read | None:
        """How far from balanced this player plays before the flop at a table of three to six, if its record says so.

        Its whole record decides whether it is balanced, and how far it is off in general. What it does in one kind of spot
        (``reads.SPOTS``) is expected to be about as far off, give or take ``BETWEEN``, until enough of it has been seen."""
        p, normal = self.model.players.get(f"seat{seat}"), BEFORE_FLOP.get(players)
        if p is None or normal is None:
            return None
        folds = [(p.rfi_opportunities[b] - p.rfi[b] - p.open_limps[b], p.rfi_opportunities[b], normal[b][0]) for b in ("middle", "late")]
        raises = [(p.rfi[b], p.rfi_opportunities[b], normal[b][1]) for b in ("middle", "late")]
        n = p.threebet_opportunities
        folds += [(n - p.threebets - p.cold_calls - p.bb_calls, n, normal["open"][0]), (p.vs_3bet_folds, p.vs_3bet, normal["3bet"][0])]
        raises += [(p.threebets, n, normal["open"][1]), (p.vs_3bet_fourbets, p.vs_3bet, normal["3bet"][1])]
        (tight, how_tight), (wild, how_wild) = belief(folds, self.among), belief(raises, self.among)
        sure = max(tight, wild)
        if sure < self.convinced:
            return None
        spots = ((0, 1), (2,), (3,))  # the rows of ``folds`` and ``raises``
        loose, wild = (tuple(round(4 * expected([rows[k] for k in spot], float(chances @ GRID))) / 4 for spot in spots)  # in steps: solved hands can be used again
                       for rows, chances in ((folds, how_tight), (raises, how_wild)))
        return Read(tuple(-x for x in loose), wild, round(sure, 1))

    # --- fundamentals and style ------------------------------------------------------

    def _refine(self, obs, spot, at: int, probs: dict[str, float], values: dict[str, float]) -> dict[str, float]:
        """The odds of our actions: as solved without a read; with one, after the rules no read can switch off. Then our style."""
        if not values or len(probs) < 2:
            return probs
        preflop = obs.street == Street.PREFLOP
        node = spot.tree.nodes[at]
        scale = self.scale if preflop else 1.0
        pot = (spot.tree.pot + sum(node.bets)) * scale
        balanced = None  # what our actions are worth against a balanced opponent, if we have a read
        most: dict[str, float] = {}  # the most we may play an action: a pointless bet no more than without the read
        if preflop and getattr(spot, "unread", None) is not None:
            self.preflop, read = spot.unread, self.preflop
            balanced = self._preflop_values(hand_class(obs.hole_cards))
            self.preflop = read
        elif not preflop and getattr(spot.solver, "balanced", None) is not None:
            with against_balanced(spot.solver, node.player):
                balanced = self._spot_values(spot, self._own, at) or values
                idle = pointless(spot, at, self._own) if obs.street == Street.RIVER else []
            if idle:
                with before_leaning(spot.solver, node.player):
                    solved = spot.strategy(at, self._own)
                most = {a: solved[a] for a in idle}
        if balanced is not None:
            leftovers = {a for a in probs for b in probs if a not in most and b not in most
                         and probs[a] <= LEFTOVER and probs[b] >= PLAYED
                         and values[b] - values[a] > self.slack * pot and balanced[b] - balanced[a] > self.slack * pot}
            most.update(dict.fromkeys(leftovers, 0.0))
        if most:
            total = sum(probs.values())
            probs = {a: p / total for a, p in probs.items()}
            best = max((a for a in probs if a not in most), key=lambda a: min(values[a], balanced[a]))  # checking, calling and folding are no bets
            now = capped(probs, most, best)
            self.stats["ruled_out"] += sum(max(probs[a] - now[a], 0.0) for a in probs)
            probs = now
        if not self.style:
            return probs
        human = self._in_style(obs, node, probs, values, balanced, pot, {a for a, p in most.items() if p == 0.0})
        return capped(human, most, best) if most else human

    def _in_style(self, obs, node, probs, values, balanced, pot: float, bad: set) -> dict[str, float]:
        choices = {a: p for a, p in probs.items() if a not in bad}
        to_call = max(node.bets) - node.bets[node.player]
        tags: dict[str, list[str]] = {a: [] for a in choices}
        passive = values.get("check", values.get("call", 0.0))
        for a in choices:
            if a.startswith(RAISING):
                tags[a].append("open" if obs.street == Street.PREFLOP else "raise" if to_call > 0 else "barrel")
                if obs.street == Street.RIVER and passive < 0.25 * pot:
                    tags[a].append("river_bluff")  # a hand that does not win much by itself
            elif a == "fold" and to_call >= 0.35 * pot:
                tags[a].append("big_fold")
            elif a == "call" and 0 < to_call < 0.25 * pot:
                tags[a].append("small_call")
        best = max(choices, key=lambda a: values[a])
        if obs.street == Street.PREFLOP or self.style.sees == "class":
            hand = hand_class(obs.hole_cards)
        else:
            hand = int(self._own) if self.style.sees == "cards" else round(4 * passive / pot)  # how good, in quarters of the pot
        kind = (int(obs.street), node.player, best, tuple(a.split(":")[0] for a in choices),
                round(math.log2(max(to_call / pot, 1e-3))), hand)
        human, cost = self.style.adjust(choices, values, pot, tags, balanced, kind)
        self.stats["style_cost_bb"] += cost / self.big_blind
        return {a: human.get(a, 0.0) for a in probs}

    def _to_action(self, obs, label, amount, preflop, tree_call_level=0.0):
        action = super()._to_action(obs, label, amount, preflop, tree_call_level)
        if self.style and action.amount and label.startswith(("bet", "raise")):
            to = self.style.round_chips(action.amount, obs.big_blind)
            if obs.min_raise_to <= to <= obs.max_raise_to:
                action = type(action)(action.type, to)
        return action
