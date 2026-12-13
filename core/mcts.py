from __future__ import annotations

import math
import random
import time
from core.game_engine import GameEngine, DRAW


class MCTSNode:
    """Node of the Monte Carlo seach tree.

    Stores the game state reached by its move, the link to its parent and children,
    the moves not yet expanded and the visit / win statistics used by UCB1.
    """

    # __slots__ keeps the memory per node small (no per-instance __dict__)
    __slots__ = (
        "state",
        "parent",
        "move",
        "player_just_moved",
        "children",
        "untried_moves",
        "visits",
        "wins",
    )

    def __init__(
        self,
        state: GameEngine,
        parent: MCTSNode | None = None,
        move: tuple[int, int] | None = None,
        player_just_moved: int | None = None,
    ):
        """Create a node for state, reached from parent by move played by player_just_moved."""
        self.state = state
        self.parent = parent
        self.move = move
        self.player_just_moved = player_just_moved

        self.children: list[MCTSNode] = []
        self.untried_moves: list[tuple[int, int]] = state.get_legal_moves()
        self.visits: int = 0
        self.wins: float = 0.0

    def is_fully_expanded(self) -> bool:
        """Return True if every legal move of this node already has a child."""
        return len(self.untried_moves) == 0

    def select_child(self, exploration_c: float = math.sqrt(2)) -> MCTSNode:
        """Selection phase: return the child with the highest UCB1 score."""
        log_parent_visits = math.log(self.visits)

        best_child = self.children[0]
        best_score = -1.0

        for child in self.children:
            # UCB1 = average win rate + exploration bonus for rarely visited children
            exploitation = child.wins / child.visits
            exploration = exploration_c * math.sqrt(log_parent_visits / child.visits)
            score = exploitation + exploration
            if score > best_score:
                best_score = score
                best_child = child

        return best_child

    def expand(self) -> MCTSNode:
        """Expansion phase: pick a random untried move and create the child node for it."""
        idx = random.randrange(len(self.untried_moves))
        move = self.untried_moves.pop(idx)

        next_state = self.state.clone()
        # Save who moves BEFORE apply_move (which switches the turn)
        mover = next_state.current_player
        next_state.apply_move(move, validate=False)

        child = MCTSNode(
            state=next_state,
            parent=self,
            move=move,
            player_just_moved=mover,
        )
        self.children.append(child)
        return child