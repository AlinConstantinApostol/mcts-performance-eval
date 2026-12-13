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



class MCTS:
    """Standard Monte Carlo Tree Search player.

    Runs a fixed number of simulations (Selection, Expansion, Simulation, Backpropagation)
    from a given state, returns the most visited move and records statistics in last_stats.
    """

    def __init__(self, num_simulations: int = 500, exploration_c: float = math.sqrt(2)):
        """Configure the number of simulations per move and the UCB1 exploration constant."""
        self.num_simulations: int = 500
        self.set_simulations(num_simulations)
        self.exploration_c: float = exploration_c
        # Statistics of the last choose_move call (read by tests and benchmarks)
        self.last_stats: dict[str, float | int] = {
            "time": 0.0,
            "win_rate": 0.0,
            "visits": 0,
            "simulations": self.num_simulations,
            "nodes_created": 0,
            "max_depth": 0,
            "root_visits": 0,
            "children_visits_sum": 0,
        }

    def set_simulations(self, num_simulations: int) -> None:
        """Set the number of simulations per move (must be >= 1)."""
        if num_simulations < 1:
            raise ValueError("Numarul de simulari trebuie sa fie >= 1.")
        self.num_simulations = int(num_simulations)

    def _simulate(self, state: GameEngine) -> int:
        """Simulation phase (rollout): play random moves until the game ends, return the winner."""
        # Work on a copy so the tree node's state is not modified
        sim_state = state.clone()
        while not sim_state.is_terminal():
            legal_moves = sim_state.get_legal_moves()
            sim_state.apply_move(random.choice(legal_moves), validate=False)
        return sim_state.winner

    def _backpropagate(self, node: MCTSNode | None, result: int) -> None:
        """Backpropagation phase: update visits and wins from node up to the root."""
        while node is not None:
            node.visits += 1
            # Reward from the point of view of the player who made the move into this node
            if result == DRAW:
                node.wins += 0.5
            elif result == node.player_just_moved:
                node.wins += 1.0
            node = node.parent


    @staticmethod
    def _compute_tree_metrics(root: MCTSNode) -> tuple[int, int]:
        """Return the total number of nodes and the maximum depth of the tree."""
        nodes_count = 0
        max_depth = 0
        # Iterative DFS with an explicit stack (no recursion)
        stack: list[tuple[MCTSNode, int]] = [(root, 0)]

        while stack:
            current, depth = stack.pop()
            nodes_count += 1
            if depth > max_depth:
                max_depth = depth
            for child in current.children:
                stack.append((child, depth + 1))

        return nodes_count, max_depth

    def choose_move(self, root_state: GameEngine) -> tuple[int, int] | None:
        """Run the MCTS loop from root_state and return the best move (board_idx, cell_idx).

        Returns None if root_state is already terminal. root_state is never modified.
        """
        # Terminal state: nothing to search
        if root_state.is_terminal():
            self.last_stats = {
                "time": 0.0,
                "win_rate": 0.0,
                "visits": 0,
                "simulations": self.num_simulations,
                "nodes_created": 0,
                "max_depth": 0,
                "root_visits": 0,
                "children_visits_sum": 0,
            }
            return None

        start_time = time.perf_counter()
        root = MCTSNode(root_state.clone())

        for _ in range(self.num_simulations):
            node = root

            # Phase 1: Selection - descend while the node is fully expanded
            while node.is_fully_expanded() and node.children:
                node = node.select_child(self.exploration_c)

            # Phase 2: Expansion - add one new child (unless the node is terminal)
            if not node.is_fully_expanded() and not node.state.is_terminal():
                node = node.expand()

            # Phase 3: Simulation (rollout)
            result = self._simulate(node.state)

            # Phase 4: Backpropagation
            self._backpropagate(node, result)

        # Final choice: the most visited child (robust child)
        best_child = max(root.children, key=lambda ch: ch.visits)
        elapsed = time.perf_counter() - start_time

        # Tree metrics are collected AFTER the timer stops, so they do not affect the measured time
        nodes_created, max_depth = self._compute_tree_metrics(root)
        self.last_stats = {
            "time": elapsed,
            "win_rate": (best_child.wins / best_child.visits) * 100.0,
            "visits": best_child.visits,
            "simulations": self.num_simulations,
            "nodes_created": nodes_created,
            "max_depth": max_depth,
            "root_visits": root.visits,
            "children_visits_sum": sum(ch.visits for ch in root.children),
        }
        return best_child.move