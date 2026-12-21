"""Two-player zero-sum games in extensive form, expanded into an explicit tree.

A ``Game`` describes the rules; ``GameTree.build`` walks every history once
and stores nodes in flat lists so solvers and best-response code never call
back into the rules. Utilities are for player 0 (player 1 gets the negative).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field

CHANCE, DECISION, TERMINAL = 0, 1, 2


class Game(ABC):
    """Rules of a two-player zero-sum game with perfect recall."""

    @abstractmethod
    def initial(self) -> Hashable: ...

    @abstractmethod
    def is_terminal(self, state) -> bool: ...

    @abstractmethod
    def utility(self, state) -> float:
        """Payoff to player 0 at a terminal state."""

    @abstractmethod
    def is_chance(self, state) -> bool: ...

    @abstractmethod
    def chance_outcomes(self, state) -> Sequence[tuple[Hashable, float]]: ...

    @abstractmethod
    def player(self, state) -> int: ...

    @abstractmethod
    def actions(self, state) -> Sequence[Hashable]: ...

    @abstractmethod
    def infoset(self, state) -> Hashable:
        """What the player to act knows: equal keys must have equal actions."""

    @abstractmethod
    def next(self, state, action) -> Hashable: ...


@dataclass
class Infoset:
    key: Hashable
    player: int
    actions: tuple
    nodes: list[int] = field(default_factory=list)


@dataclass
class GameTree:
    kind: list[int]
    player: list[int]
    infoset: list[int]  # -1 unless a decision node
    children: list[tuple[int, ...]]
    chance_probs: list[tuple[float, ...]]
    utility: list[float]  # player 0's payoff at terminals
    infosets: list[Infoset]
    depth: list[int]

    @property
    def root(self) -> int:
        return 0

    def __len__(self) -> int:
        return len(self.kind)

    def infoset_index(self) -> dict[Hashable, int]:
        return {info.key: i for i, info in enumerate(self.infosets)}

    @classmethod
    def build(cls, game: Game) -> GameTree:
        tree = cls([], [], [], [], [], [], [], [])
        index: dict[Hashable, int] = {}
        # Iterative depth-first walk; node ids are assigned in pre-order.
        pending: list[tuple[object, int, int | None]] = [(game.initial(), 0, None)]  # state, depth, parent
        children_lists: list[list[int]] = []
        while pending:
            state, depth, parent = pending.pop()
            node = len(tree.kind)
            if parent is not None:
                children_lists[parent].append(node)
            tree.depth.append(depth)
            children_lists.append([])
            if game.is_terminal(state):
                tree.kind.append(TERMINAL)
                tree.player.append(-1)
                tree.infoset.append(-1)
                tree.chance_probs.append(())
                tree.utility.append(float(game.utility(state)))
                continue
            tree.utility.append(0.0)
            if game.is_chance(state):
                outcomes = list(game.chance_outcomes(state))
                tree.kind.append(CHANCE)
                tree.player.append(-1)
                tree.infoset.append(-1)
                tree.chance_probs.append(tuple(p for _, p in outcomes))
                nexts = [game.next(state, a) for a, _ in outcomes]
            else:
                player = game.player(state)
                actions = tuple(game.actions(state))
                key = (player, game.infoset(state))
                i = index.get(key)
                if i is None:
                    i = index[key] = len(tree.infosets)
                    tree.infosets.append(Infoset(key, player, actions))
                elif tree.infosets[i].actions != actions:
                    raise ValueError(f"infoset {key} has inconsistent actions")
                tree.infosets[i].nodes.append(node)
                tree.kind.append(DECISION)
                tree.player.append(player)
                tree.infoset.append(i)
                tree.chance_probs.append(())
                nexts = [game.next(state, a) for a in actions]
            # Push in reverse so children are popped, and listed, in action order.
            for child_state in reversed(nexts):
                pending.append((child_state, depth + 1, node))
        tree.children = [tuple(c) for c in children_lists]
        return tree
