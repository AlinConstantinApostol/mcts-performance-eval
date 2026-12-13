import random
import tracemalloc
import unittest

from core.game_engine import GameEngine, PLAYER_X, PLAYER_O
from core.mcts import MCTS
from core.scenarios import (
    make_terminal_state,
    make_endgame_forced_state,
    make_center_lock_state,
    make_midgame_state,
    make_opening_state,
)


class TestMCTSPerformance(unittest.TestCase):

    def test_terminal_state_constant_time(self):
        # Best Case trivial: Theta(1), indiferent de valoarea lui N
        state = make_terminal_state()
        ai = MCTS(num_simulations=2000)

        move = ai.choose_move(state)
        self.assertIsNone(move)
        self.assertEqual(ai.last_stats["nodes_created"], 0)
        self.assertLess(ai.last_stats["time"], 0.005)

    def test_forced_endgame_constant_tree_space(self):
        # Best Case activ (d=1, b0=1): spatiul arborelui ramane Theta(1) (exact 2 noduri)
        state = make_endgame_forced_state()
        for n_sim in (50, 500):
            ai = MCTS(num_simulations=n_sim)
            move = ai.choose_move(state)
            self.assertEqual(move, (2, 8))
            self.assertEqual(ai.last_stats["nodes_created"], 2)

    def test_worst_case_slower_than_best_case(self):
        # La acelasi N, starea de inceput (d=81) trebuie sa consume mai mult timp decat finalul (d=1)
        random.seed(42)
        ai = MCTS(num_simulations=300)

        ai.choose_move(make_endgame_forced_state())
        t_best = float(ai.last_stats["time"])

        ai.choose_move(make_opening_state())
        t_worst = float(ai.last_stats["time"])

        self.assertGreater(t_worst, t_best * 3.0)

    def test_linear_time_scaling_trend(self):
        # Cresterea de 4x a lui N (100 -> 400) trebuie sa produca o crestere aproximativ liniara
        state = make_opening_state()

        random.seed(42)
        ai_small = MCTS(num_simulations=100)
        ai_small.choose_move(state)
        t_100 = float(ai_small.last_stats["time"])

        random.seed(42)
        ai_large = MCTS(num_simulations=400)
        ai_large.choose_move(state)
        t_400 = float(ai_large.last_stats["time"])

        ratio = t_400 / max(t_100, 1e-9)
        # Prag largit pentru variatii normale de scheduling ale sistemului de operare
        self.assertGreaterEqual(ratio, 1.8)
        self.assertLessEqual(ratio, 7.5)

    def test_memory_and_node_upper_bounds(self):
        # Verifica marginea teoretica |V_N| <= N + 1 si un plafon rezonabil de memorie
        n_sim = 300
        ai = MCTS(num_simulations=n_sim)
        for state in (make_center_lock_state(), make_midgame_state(), make_opening_state()):
            tracemalloc.start()
            ai.choose_move(state)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            self.assertLessEqual(ai.last_stats["nodes_created"], n_sim + 1)
            # 300 de noduri cu __slots__ ocupa mult sub 5 MiB
            self.assertLess(peak_bytes, 5 * 1024 * 1024)

    def test_mcts_outperforms_random_player(self):
        # Test statistic determinist: MCTS(80) castiga majoritatea partidelor contra Random
        random.seed(7)
        ai = MCTS(num_simulations=80)
        mcts_wins = 0
        total_games = 6

        for g in range(total_games):
            mcts_player = PLAYER_X if g % 2 == 0 else PLAYER_O
            game = GameEngine(starting_player=PLAYER_X)
            while not game.is_terminal():
                if game.current_player == mcts_player:
                    move = ai.choose_move(game)
                else:
                    move = random.choice(game.get_legal_moves())
                game.apply_move(move, validate=False)
            if game.winner == mcts_player:
                mcts_wins += 1

        self.assertGreaterEqual(mcts_wins, 5)


if __name__ == "__main__":
    unittest.main()