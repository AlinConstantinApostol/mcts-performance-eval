import unittest
from core.game_engine import GameEngine, PLAYER_X
from core.mcts import MCTS
from core.scenarios import (
    make_terminal_state,
    make_endgame_forced_state,
    make_center_lock_state,
    make_midgame_state,
    make_opening_state,
)


class TestMCTS(unittest.TestCase):
    """Functional tests for MCTS and automatic checks of the loop invariants from section 5b."""

    def test_returns_valid_move(self):
        """On the empty board, MCTS returns a legal move and fills last_stats."""
        game = make_opening_state()
        ai = MCTS(num_simulations=100)

        move = ai.choose_move(game)
        self.assertIsNotNone(move)
        self.assertTrue(game.is_valid_move(*move))
        self.assertEqual(ai.last_stats["simulations"], 100)
        self.assertGreater(ai.last_stats["visits"], 0)

    def test_takes_immediate_winning_move(self):
        """In the Center T4 scenario, MCTS finds the immediate winning move (4, 2)."""
        game = make_center_lock_state()
        ai = MCTS(num_simulations=400)

        move = ai.choose_move(game)
        self.assertEqual(move, (4, 2))

    def test_forced_endgame_move_and_node_bound(self):
        """Active Best Case (d=1, b0=1): picks (2, 8) and creates exactly 2 nodes."""
        game = make_endgame_forced_state()
        ai = MCTS(num_simulations=150)

        move = ai.choose_move(game)
        self.assertEqual(move, (2, 8))
        self.assertEqual(ai.last_stats["nodes_created"], 2)
        self.assertEqual(ai.last_stats["max_depth"], 1)

    def test_terminal_state_returns_none(self):
        """On a finished game, MCTS returns None without building a tree."""
        game = make_terminal_state()
        ai = MCTS(num_simulations=50)

        self.assertIsNone(ai.choose_move(game))
        self.assertEqual(ai.last_stats["nodes_created"], 0)
        self.assertEqual(ai.last_stats["root_visits"], 0)

    def test_invalid_simulation_count_raises(self):
        """A number of simulations below 1 is rejected with ValueError."""
        ai = MCTS(num_simulations=100)
        with self.assertRaises(ValueError):
            ai.set_simulations(0)
        with self.assertRaises(ValueError):
            ai.set_simulations(-10)

    def test_loop_invariants_across_scenarios(self):
        """Checks the invariants I1, I2, I3 from the formal proof (5b) on every active scenario."""
        scenarios = [
            make_endgame_forced_state(),
            make_center_lock_state(),
            make_midgame_state(),
            make_opening_state(),
        ]
        for n_sim in (1, 25, 120):
            ai = MCTS(num_simulations=n_sim)
            for state in scenarios:
                cells_before = state.cells[:]
                macro_before = state.macro_board[:]
                player_before = state.current_player

                move = ai.choose_move(state)
                stats = ai.last_stats

                # The input state was not modified
                self.assertEqual(state.cells, cells_before)
                self.assertEqual(state.macro_board, macro_before)
                self.assertEqual(state.current_player, player_before)

                # I3: the returned move is legal
                self.assertIsNotNone(move)
                self.assertTrue(state.is_valid_move(*move))

                # I2: visits are conserved at the root and across its children
                self.assertEqual(stats["root_visits"], n_sim)
                self.assertEqual(stats["children_visits_sum"], n_sim)
                self.assertGreaterEqual(stats["visits"], 1)
                self.assertLessEqual(stats["visits"], n_sim)
                self.assertGreaterEqual(stats["win_rate"], 0.0)
                self.assertLessEqual(stats["win_rate"], 100.0)

                # I1: the number of created nodes satisfies 2 <= |V_N| <= N + 1
                self.assertGreaterEqual(stats["nodes_created"], 2)
                self.assertLessEqual(stats["nodes_created"], n_sim + 1)


if __name__ == "__main__":
    unittest.main()
