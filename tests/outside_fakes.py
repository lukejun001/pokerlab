"""Stand-ins for the outside bots, with betting rules written down on their own (nothing from ``pokerlab``), so that the adapters are
checked against something else than the engine they come from. As a program it speaks the protocol of ``experiments/outside/g5``."""

import json
import sys

STREETS = ["preflop", "flop", "turn", "river"]


class Referee:
    """No-limit hold'em betting for players in a ring; index 0 is the small blind (heads-up: the big blind)."""

    def __init__(self, stacks, small, big):
        self.stack, self.big, n = list(stacks), big, len(stacks)
        self.bet, self.total, self.folded, self.acted = [0] * n, [0] * n, [False] * n, [False] * n
        self.street, self.level, self.step = 0, big, big
        self.put(0 if n > 2 else 1, small)
        self.put(1 if n > 2 else 0, big)
        self.turn = 2 if n > 3 else n - 1 if n == 2 else 2 % n
        self.closed = False

    def put(self, i, chips):
        chips = min(chips, self.stack[i])
        self.stack[i] -= chips
        self.bet[i] += chips
        self.total[i] += chips

    def price(self):
        return min(self.level - self.bet[self.turn], self.stack[self.turn])

    def raising(self):
        """(smallest, biggest) street total of a raise, or None."""
        i = self.turn
        most = self.bet[i] + self.stack[i]
        others = any(not f and self.stack[k] > 0 for k, f in enumerate(self.folded) if k != i)
        if most <= self.level or self.acted[i] or not others:
            return None
        return min(self.level + self.step, most), most

    def play(self, kind, to=None):
        i = self.turn
        if kind == "fold":
            self.folded[i] = True
        elif kind == "raise":
            low, high = self.raising()
            assert low <= to <= high, (low, to, high)
            by = to - self.level
            self.put(i, to - self.bet[i])
            self.level = to
            if by >= self.step:  # a full raise: everybody may raise again
                self.step, self.acted = by, [False] * len(self.acted)
        else:
            self.put(i, self.price())
        self.acted[i] = True
        self.follow()

    def follow(self):
        n, i = len(self.stack), self.turn
        for k in range(1, n + 1):
            j = (i + k) % n
            if not self.folded[j] and self.stack[j] > 0 and (not self.acted[j] or self.bet[j] < self.level):
                self.turn, self.closed = j, False
                return
        self.closed = True

    def deal(self):
        assert self.closed, "the street is not over"
        n = len(self.stack)
        self.street += 1
        self.bet, self.acted, self.level, self.step = [0] * n, [False] * n, 0, self.big
        self.turn = n - 1
        self.follow()


def g5():
    """The bridge's protocol; it calls or checks, and raises to twice the price when the hand number is even."""
    sit = table = None
    number, played = None, 0
    ended = 0
    for line in sys.stdin:
        q = json.loads(line)
        try:
            if q["op"] == "new":
                sit, out = q, {"ok": True}
            else:
                n = sit["players"]
                ring = [(q["button"] + 1 + k) % n for k in range(n)]  # places at the table in the referee's order
                if number != q["hand"] or table is None:
                    assert table is None, "the last hand was never finished"
                    table, number, played = Referee([q["stacks"][p] for p in ring], sit["bb"] // 2, sit["bb"]), q["hand"], 0
                for step in q["steps"][played:]:
                    if step[0] == "board":
                        table.deal()
                        assert len(step) == (4 if table.street == 1 else 2)
                    else:
                        i = ring.index(step[1])
                        assert i == table.turn and not table.closed, "wrong player"
                        table.play(step[0], step[2] - table.total[i] + table.bet[i] if step[0] == "raise" else None)
                        assert table.total[i] == step[2], (table.total[i], step)
                played = len(q["steps"])
                if q["op"] == "act":
                    i = table.turn
                    assert not table.closed and ring[i] == sit["hero"] and len(q["hole"]) == 2
                    room = table.raising()
                    up = number % 2 == 0 and room
                    out = {"action": "raise" if up else "call", "by": room[0] - table.bet[i] if up else 0, "turn": ring[i], "to_call": table.price(),
                           "pot": sum(table.total), "stack": table.stack[i], "ms": 1.0}
                else:
                    assert sum(q["won"]) == sum(table.total), "chips are missing"
                    table, ended, out = None, ended + 1, {"ok": True, "ended": ended + 1}
        except Exception as e:
            out = {"error": f"{type(e).__name__}: {e}"}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    g5()
