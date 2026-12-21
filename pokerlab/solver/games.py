"""Small poker games with known solutions, used to verify the solvers.

* Kuhn poker: three cards (J, Q, K), ante 1, one bet of 1. Its equilibrium
  value is -1/18 for the first player.
* Leduc hold'em: six cards (two each of J, Q, K), ante 1, two betting rounds
  (bets of 2 then 4, at most a bet and a raise per round) and one public
  card; a pair with the board wins, else the higher card. Equilibrium value
  about -0.0856 for the first player.
"""

from __future__ import annotations

from itertools import permutations

from pokerlab.solver.tree import Game

RANK_NAMES = "JQK"


class KuhnPoker(Game):
    """State: (cards or None, history) with history over 'p' (pass) and 'b' (bet)."""

    TERMINALS = {"pp", "bp", "bb", "pbp", "pbb"}

    def initial(self):
        return (None, "")

    def is_terminal(self, state) -> bool:
        return state[1] in self.TERMINALS

    def utility(self, state) -> float:
        cards, h = state
        if h == "bp":
            return 1.0
        if h == "pbp":
            return -1.0
        stake = 2.0 if h in ("bb", "pbb") else 1.0
        return stake if cards[0] > cards[1] else -stake

    def is_chance(self, state) -> bool:
        return state[0] is None

    def chance_outcomes(self, state):
        deals = list(permutations(range(3), 2))
        return [(d, 1 / len(deals)) for d in deals]

    def player(self, state) -> int:
        return len(state[1]) % 2

    def actions(self, state):
        return ("p", "b")

    def infoset(self, state):
        cards, h = state
        return (RANK_NAMES[cards[self.player(state)]], h)

    def next(self, state, action):
        cards, h = state
        return (action, h) if cards is None else (cards, h + action)


class LeducPoker(Game):
    """State: (cards or None, board or None, rounds) where ``rounds`` is a tuple of
    per-round histories over 'f' (fold), 'c' (check/call) and 'r' (bet/raise)."""

    BET_SIZES = (2, 4)
    MAX_RAISES = 2

    def initial(self):
        return (None, None, ("",))

    @staticmethod
    def _round_over(h: str) -> bool:
        return h == "cc" or (len(h) >= 2 and h[-1] == "c" and "r" in h)

    def _contributions(self, rounds) -> list[int]:
        contrib = [1, 1]
        for r, h in enumerate(rounds):
            level = max(contrib)
            actor = 0
            for a in h:
                if a == "r":
                    level += self.BET_SIZES[r]
                    contrib[actor] = level
                elif a == "c":
                    contrib[actor] = level
                actor = 1 - actor
        return contrib

    def is_terminal(self, state) -> bool:
        cards, board, rounds = state
        if cards is None:
            return False
        h = rounds[-1]
        if h.endswith("f"):
            return True
        return len(rounds) == 2 and self._round_over(h)

    def utility(self, state) -> float:
        cards, board, rounds = state
        contrib = self._contributions(rounds)
        h = rounds[-1]
        if h.endswith("f"):
            folder = (len(h) - 1) % 2
            return -contrib[0] if folder == 0 else contrib[1]
        ranks = [c // 2 for c in cards]
        board_rank = board // 2
        strength = [(r == board_rank) * 10 + r for r in ranks]
        if strength[0] == strength[1]:
            return 0.0
        return contrib[1] if strength[0] > strength[1] else -contrib[0]

    def is_chance(self, state) -> bool:
        cards, board, rounds = state
        return cards is None or (board is None and self._round_over(rounds[0]))

    def chance_outcomes(self, state):
        cards, board, rounds = state
        if cards is None:
            deals = list(permutations(range(6), 2))
            return [(d, 1 / len(deals)) for d in deals]
        remaining = [c for c in range(6) if c not in cards]
        return [(c, 1 / len(remaining)) for c in remaining]

    def player(self, state) -> int:
        return len(state[2][-1]) % 2

    def actions(self, state):
        h = state[2][-1]
        facing = h.endswith("r")
        acts = ["f"] if facing else []
        acts.append("c")
        if h.count("r") < self.MAX_RAISES:
            acts.append("r")
        return tuple(acts)

    def infoset(self, state):
        cards, board, rounds = state
        own = RANK_NAMES[cards[self.player(state)] // 2]
        public = "" if board is None else RANK_NAMES[board // 2]
        return (own, public, "/".join(rounds))

    def next(self, state, action):
        cards, board, rounds = state
        if cards is None:
            return (action, None, rounds)
        if board is None and self._round_over(rounds[0]):
            return (cards, action, (rounds[0], ""))
        return (cards, board, rounds[:-1] + (rounds[-1] + action,))
