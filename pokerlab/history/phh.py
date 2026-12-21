"""Import hand histories in the PHH format (https://phh.readthedocs.io).

``.phh`` files hold one hand, ``.phhs`` files many. Every hand is replayed
through PokerKit, which checks it is legal and tells us, before each action,
the street, the amount to call and the pot. Only no-limit Texas hold'em
(variant ``NT``) is imported; other variants are counted and skipped.

PokerKit can also convert several sites' own text formats into PHH
(``HandHistory.from_pokerstars`` and friends), so other sources can be
added in front of this module.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from pokerkit import HandHistory

from pokerlab.engine.actions import ActionType
from pokerlab.engine.cards import parse_cards
from pokerlab.engine.observations import ActionRecord, Street, position_labels
from pokerlab.history.records import HandRecord

NO_LIMIT_HOLDEM = "NT"
SUFFIXES = (".phh", ".phhs")


class UnsupportedHand(ValueError):
    pass


@dataclass
class ImportReport:
    files: int = 0
    hands: int = 0  # imported
    straddled: int = 0  # imported, but with a straddle or extra blind
    skipped: Counter = field(default_factory=Counter)  # reason -> count
    error_samples: list[str] = field(default_factory=list)

    def skip(self, reason: str, detail: str) -> None:
        self.skipped[reason] += 1
        if len(self.error_samples) < 10:
            self.error_samples.append(detail)


def iter_files(paths: Iterable[str | Path]) -> Iterator[Path]:
    """PHH files named directly or found (recursively) in directories, in sorted order."""
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            yield from sorted(p for p in path.rglob("*") if p.suffix in SUFFIXES and p.is_file())
        elif path.exists():
            yield path
        else:
            raise FileNotFoundError(f"no such file or directory: {path}")


def load_hands(paths: Iterable[str | Path], report: ImportReport | None = None) -> Iterator[HandRecord]:
    """Yield every importable no-limit hold'em hand found under ``paths``."""
    report = report if report is not None else ImportReport()
    for path in iter_files(paths):
        report.files += 1
        try:
            with open(path, "rb") as f:
                histories = list(HandHistory.load_all(f)) if path.suffix == ".phhs" else [HandHistory.load(f)]
        except Exception as exc:  # unreadable file: record and move on
            report.skip("unreadable file", f"{path}: {type(exc).__name__}: {exc}")
            continue
        for i, history in enumerate(histories):
            hand_id = f"{path.name}#{i}" if len(histories) > 1 else path.name
            try:
                record = convert(history, str(path), hand_id)
            except UnsupportedHand as exc:
                report.skip(str(exc), f"{hand_id}: {exc}")
                continue
            except Exception as exc:  # inconsistent hand: PokerKit refused to replay it
                report.skip("could not replay", f"{hand_id}: {type(exc).__name__}: {exc}")
                continue
            report.hands += 1
            nonzero_blinds = [b for b in history.blinds_or_straddles if b]
            report.straddled += len(nonzero_blinds) > 2
            yield record


def _cards(text: str) -> tuple[int, ...] | None:
    """Parse ``AsKd``; None if any card is hidden (``????``)."""
    if "?" in text:
        return None
    return parse_cards(text)


def convert(history: HandHistory, source: str, hand_id: str) -> HandRecord:
    """Replay one PHH hand and summarize it as a ``HandRecord``."""
    if history.variant != NO_LIMIT_HOLDEM:
        raise UnsupportedHand(f"variant {history.variant}")
    n = len(history.starting_stacks)
    if not 2 <= n <= 9:
        raise UnsupportedHand(f"{n} players")
    blinds = sorted(b for b in history.blinds_or_straddles if b)
    if not blinds:
        raise UnsupportedHand("no blinds")
    big_blind = blinds[1] if len(blinds) > 1 else blinds[0]
    players = tuple(history.players) if history.players else tuple(f"p{i + 1}" for i in range(n))
    if len(players) != n:
        raise UnsupportedHand("player names do not match seats")

    actions: list[ActionRecord] = []
    pot_before: list[float | None] = []
    hole: list[tuple[int, int] | None] = [None] * n
    board: list[int] = []
    folded: set[int] = set()
    flop_seats: tuple[int, ...] = ()
    before = None  # state facts just before the next action
    state = None

    for state, action in history.state_actions:
        if action is not None:
            tokens = action.split("#", 1)[0].split()
            if tokens[0] == "d":
                if tokens[1] == "dh":
                    cards = _cards(tokens[3]) if len(tokens) > 3 else None
                    if cards is not None and len(cards) == 2:
                        hole[int(tokens[2][1:]) - 1] = cards
                elif tokens[1] == "db":
                    cards = _cards(tokens[2]) or ()
                    if not board:
                        flop_seats = tuple(i for i in range(n) if i not in folded)
                    board.extend(cards)
            else:
                seat = int(tokens[0][1:]) - 1
                verb = tokens[1]
                if verb in ("f", "cc", "cbr"):
                    street_index, to_call, max_bet, pot = before
                    street = Street(street_index)
                    if verb == "f":
                        kind, amount = ActionType.FOLD, 0
                        folded.add(seat)
                    elif verb == "cc":
                        kind = ActionType.CALL if to_call else ActionType.CHECK
                        amount = to_call
                    else:
                        kind = ActionType.RAISE if max_bet > 0 else ActionType.BET
                        amount = history.parse_value(tokens[2]) if hasattr(history, "parse_value") else float(tokens[2])
                    all_in = state.stacks[seat] == 0 and kind is not ActionType.FOLD
                    if kind is ActionType.CALL:
                        amount = min(amount, to_call)
                    actions.append(ActionRecord(seat, street, kind, amount, all_in))
                    pot_before.append(pot)
                elif verb == "sm" and len(tokens) > 2:
                    cards = _cards(tokens[2])
                    if cards is not None and len(cards) == 2:
                        hole[seat] = cards
                # "sd" (discard) cannot occur in hold'em; anything else is ignored
        if state.status and state.actor_index is not None:
            before = (
                state.street_index,
                state.checking_or_calling_amount,
                max(state.bets),
                state.total_pot_amount,
            )
        else:
            before = None

    if state is None:
        raise UnsupportedHand("empty hand")
    if state.status:
        raise UnsupportedHand("incomplete hand")

    net: list[float | None] = []
    for start, final in zip(history.starting_stacks, state.stacks):
        net.append(final - start if math.isfinite(start) and math.isfinite(final) else None)
    remaining = tuple(i for i in range(n) if i not in folded)
    return HandRecord(
        source=source,
        hand_id=hand_id,
        players=players,
        positions=position_labels(n),
        big_blind=big_blind,
        actions=tuple(actions),
        pot_before=tuple(pot_before),
        flop_seats=flop_seats,
        showdown_seats=remaining if len(remaining) > 1 else (),
        net=tuple(net),
        hole_cards=tuple(hole),
        board=tuple(board),
    )
