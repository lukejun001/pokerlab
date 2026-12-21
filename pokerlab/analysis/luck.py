"""Luck correction for board cards (the chance-node part of AIVAT).

Each time board cards are dealt while two or more players are still in the
hand, a player's share of the pot in expectation moves from their equity
before the cards to their equity after them. The difference times the pot at
that moment is luck, so it is subtracted from the player's result:

    adjusted = net - sum over flop, turn, river of (equity_after - equity_before) * pot

Equity is taken over the cards that can still come, which excludes every
player's hole cards (folded hands included: those cards are out of the deck
too). Because ``equity_before`` is exactly the average of ``equity_after``
over those cards, each correction has mean zero and the adjusted result is an
unbiased estimate of the player's expected result, with much less variance.
The one estimate that is not exact is equity before the flop, which uses a
seeded Monte Carlo sample; that adds a little noise but no bias.

Not corrected: the luck of the hole cards themselves (use duplicate mode for
that) and the randomness of the players' own strategies. Rake is ignored, so
use it on rake-free games.
"""

from __future__ import annotations

import random
from itertools import combinations

from pokerlab.engine.actions import ActionType
from pokerlab.engine.cards import evaluate
from pokerlab.engine.game import HandResult
from pokerlab.engine.observations import Street

PREFLOP_SAMPLES = 1500


def equity_shares(holes: list[tuple[int, int]], board: tuple[int, ...], dead: set[int],
                  rng: random.Random | None = None, samples: int = PREFLOP_SAMPLES) -> list[float]:
    """Each hand's expected share of the pot (ties split) over the cards still to come.

    The rest of the board is enumerated when at most two cards are missing,
    otherwise sampled (``samples`` boards from ``rng``).
    """
    need = 5 - len(board)
    used = dead | set(board)
    for hole in holes:
        used |= set(hole)
    live = [c for c in range(52) if c not in used]
    if need <= 2:
        runouts = list(combinations(live, need))
    else:
        rng = rng or random.Random(0)
        runouts = [tuple(rng.sample(live, need)) for _ in range(samples)]
    shares = [0.0] * len(holes)
    for extra in runouts:
        full = board + extra
        values = [evaluate((*hole, *full)) for hole in holes]
        best = max(values)
        winners = [i for i, v in enumerate(values) if v == best]
        for i in winners:
            shares[i] += 1.0 / len(winners)
    return [s / len(runouts) for s in shares]


def luck_adjustments(result: HandResult, small_blind: int, big_blind: int) -> dict[int, float]:
    """Chips of board luck per seat; subtract them from ``result.net``.

    The pot used for each street is everything committed before its cards
    come (it only scales the correction, so any value known at that point
    keeps the estimate unbiased).
    """
    seats = result.seats
    adjust = dict.fromkeys(seats, 0.0)
    board = result.board
    if len(board) < 3:
        return adjust
    dead: set[int] = set()
    for hole in result.hole_cards.values():
        dead |= set(hole)

    # PokerKit order: heads-up the big blind is first and the button (small blind) second;
    # otherwise the small blind is first and the big blind second.
    sb_seat, bb_seat = (seats[1], seats[0]) if len(seats) == 2 else (seats[0], seats[1])
    committed = dict.fromkeys(seats, 0)
    bets = dict.fromkeys(seats, 0)
    bets[sb_seat], bets[bb_seat] = small_blind, big_blind
    folded: set[int] = set()
    dealt: dict[Street, tuple[int, tuple[int, ...]]] = {}  # street -> (pot, players still in)
    current = Street.PREFLOP

    def next_street() -> None:
        nonlocal current
        for seat in seats:
            committed[seat] += bets[seat]
            bets[seat] = 0
        current = Street(current + 1)
        dealt[current] = (sum(committed.values()), tuple(seat for seat in seats if seat not in folded))

    for a in result.actions:
        while a.street > current:
            next_street()
        if a.type is ActionType.FOLD:
            folded.add(a.seat)
        elif a.type in (ActionType.BET, ActionType.RAISE):
            bets[a.seat] = a.amount
        elif a.type is ActionType.CALL:
            bets[a.seat] += a.amount
    while current < Street.RIVER and len(board) > 2 + current:  # all-in runouts
        next_street()

    rng = random.Random(f"luck-{result.hand_id}")
    known_before = {Street.FLOP: 0, Street.TURN: 3, Street.RIVER: 4}
    for street, (pot, live) in dealt.items():
        if len(live) < 2:
            continue
        holes = [result.hole_cards[seat] for seat in live]
        before = equity_shares(holes, board[: known_before[street]], dead, rng)
        after = equity_shares(holes, board[: 2 + street], dead, rng)
        for seat, b, f in zip(live, before, after):
            adjust[seat] += (f - b) * pot
    return adjust
