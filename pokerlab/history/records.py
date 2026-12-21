"""``HandRecord``: one finished hand, whatever it came from.

Imported hand histories and simulated hands are both turned into this form so
the same profile code measures real players and simulated agents.

Seats are ``0..n-1`` in PokerKit order: index 0 acts first postflop and the
button is last (heads-up: big blind first, button last), so ``positions`` is
``position_labels(n)``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from pokerlab.engine.game import HandResult
from pokerlab.engine.observations import ActionRecord


@dataclass(frozen=True, slots=True)
class HandRecord:
    source: str  # file the hand came from, or "simulation"
    hand_id: str
    players: tuple[str, ...]  # name per seat
    positions: tuple[str, ...]  # position label per seat
    big_blind: float
    actions: tuple[ActionRecord, ...]  # ActionRecord.seat indexes ``players``
    pot_before: tuple[float | None, ...]  # pot (including bets in front) before each action; None if unknown
    flop_seats: tuple[int, ...]  # seats still in when the flop was dealt
    showdown_seats: tuple[int, ...]  # seats still in at the end, if more than one
    net: tuple[float | None, ...]  # chips won or lost per seat; None if the source does not say
    hole_cards: tuple[tuple[int, int] | None, ...]  # known hole cards per seat
    board: tuple[int, ...]

    @property
    def num_players(self) -> int:
        return len(self.players)

    @classmethod
    def from_public(cls, record, big_blind: float, name=lambda seat: f"seat{seat}") -> HandRecord:
        """Convert a ``PublicHandRecord`` (what agents see after a hand): players are named by seat."""
        from pokerlab.engine.actions import ActionType
        from pokerlab.engine.observations import Street, position_labels

        index = {seat: i for i, seat in enumerate(record.seats)}
        actions = tuple(ActionRecord(index[a.seat], a.street, a.type, a.amount, a.all_in) for a in record.actions)
        folded_preflop = {a.seat for a in actions if a.type is ActionType.FOLD and a.street == Street.PREFLOP}
        folded = {a.seat for a in actions if a.type is ActionType.FOLD}
        n = len(record.seats)
        flop = tuple(i for i in range(n) if i not in folded_preflop) if len(record.board) >= 3 else ()
        remaining = tuple(i for i in range(n) if i not in folded)
        hole = tuple(tuple(record.shown_cards[s]) if s in record.shown_cards else None for s in record.seats)
        return cls(
            source="public",
            hand_id=str(record.hand_id),
            players=tuple(name(s) for s in record.seats),
            positions=position_labels(n),
            big_blind=big_blind,
            actions=actions,
            pot_before=(None,) * len(actions),
            flop_seats=flop,
            showdown_seats=remaining if len(remaining) > 1 else (),
            net=tuple(record.net[s] for s in record.seats),
            hole_cards=hole,
            board=record.board,
        )

    @classmethod
    def from_result(cls, result: HandResult, names: Mapping[int, str], big_blind: float) -> HandRecord:
        """Convert a simulated ``HandResult``; ``names`` maps table seat -> agent id."""
        index = {seat: i for i, seat in enumerate(result.seats)}
        actions = tuple(
            ActionRecord(index[a.seat], a.street, a.type, a.amount, a.all_in) for a in result.actions
        )
        return cls(
            source="simulation",
            hand_id=str(result.hand_id),
            players=tuple(names[s] for s in result.seats),
            positions=tuple(result.positions[s] for s in result.seats),
            big_blind=big_blind,
            actions=actions,
            pot_before=(None,) * len(actions),
            flop_seats=tuple(index[s] for s in result.flop_seats),
            showdown_seats=tuple(index[s] for s in result.showdown_seats),
            net=tuple(result.net[s] for s in result.seats),
            hole_cards=tuple(result.hole_cards.get(s) for s in result.seats),
            board=result.board,
        )
