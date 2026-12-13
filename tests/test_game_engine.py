import random
import unittest
from core.game_engine import (
    GameEngine,
    EMPTY,
    PLAYER_X,
    PLAYER_O,
    DRAW,
    coords_to_move,
    move_to_coords,
)


class TestGameEngine(unittest.TestCase):

    def test_initial_state(self):
        game = GameEngine(starting_player=PLAYER_X)
        self.assertEqual(game.current_player, PLAYER_X)
        self.assertEqual(game.winner, EMPTY)
        self.assertFalse(game.is_terminal())
        self.assertEqual(len(game.get_allowed_boards()), 9)
        self.assertEqual(len(game.get_legal_moves()), 81)

    def test_coord_conversions(self):
        for r in range(9):
            for c in range(9):
                b, cell = coords_to_move(r, c)
                self.assertEqual(move_to_coords(b, cell), (r, c))

    def test_non_adjacent_constraint_corner(self):
        # Dupa o mutare in T0, vecinii T1, T3, T4 trebuie sa fie blocati
        game = GameEngine()
        self.assertTrue(game.apply_move((0, 4)))
        self.assertEqual(game.get_allowed_boards(), [0, 2, 5, 6, 7, 8])
        self.assertFalse(game.is_valid_move(1, 0))
        self.assertFalse(game.is_valid_move(3, 0))
        self.assertFalse(game.is_valid_move(4, 0))
        self.assertTrue(game.is_valid_move(0, 0))
        self.assertTrue(game.is_valid_move(8, 8))

    def test_center_lock_and_fallback(self):
        # Dupa o mutare in T4, toate celelalte 8 table sunt adiacente -> blocat in T4
        game = GameEngine()
        self.assertTrue(game.apply_move((4, 0)))
        self.assertEqual(game.get_allowed_boards(), [4])

        # O joaca in T4, apoi X castiga T4 (linia 0-1-2)
        self.assertTrue(game.apply_move((4, 3)))
        self.assertTrue(game.apply_move((4, 1)))
        self.assertTrue(game.apply_move((4, 4)))
        self.assertTrue(game.apply_move((4, 2)))

        self.assertEqual(game.get_mini_board_status(4), PLAYER_X)
        # Fallback: T4 s-a inchis -> toate celelalte 8 mini-table devin permise
        self.assertEqual(game.get_allowed_boards(), [0, 1, 2, 3, 5, 6, 7, 8])

    def test_macro_game_win(self):
        game = GameEngine()
        game.macro_board[0] = PLAYER_X
        game.macro_board[1] = PLAYER_X
        game.last_board = 2
        game.cells[2 * 9 + 0] = PLAYER_X
        game.cells[2 * 9 + 1] = PLAYER_X

        self.assertTrue(game.apply_move((2, 2)))
        self.assertEqual(game.get_mini_board_status(2), PLAYER_X)
        self.assertEqual(game.winner, PLAYER_X)
        self.assertTrue(game.is_terminal())
        self.assertEqual(game.get_legal_moves(), [])

    def test_mini_board_draw(self):
        game = GameEngine()
        layout = [
            PLAYER_X, PLAYER_O, PLAYER_X,
            PLAYER_X, PLAYER_O, PLAYER_O,
            PLAYER_O, PLAYER_X, EMPTY,
        ]
        for idx, val in enumerate(layout):
            game.cells[idx] = val
        game.last_board = 0
        game.current_player = PLAYER_X

        self.assertTrue(game.apply_move((0, 8)))
        self.assertEqual(game.get_mini_board_status(0), DRAW)

    def test_clone_isolation(self):
        original = GameEngine()
        original.apply_move((0, 0))
        clone = original.clone()
        clone.apply_move((8, 8))

        self.assertEqual(original.get_cell(8, 8), EMPTY)
        self.assertEqual(original.last_board, 0)
        self.assertEqual(clone.last_board, 8)

    def test_random_full_games(self):
        rng = random.Random(123)
        for _ in range(50):
            game = GameEngine()
            steps = 0
            while not game.is_terminal():
                moves = game.get_legal_moves()
                self.assertTrue(len(moves) > 0)
                move = rng.choice(moves)
                self.assertTrue(game.apply_move(move))
                steps += 1
                self.assertLessEqual(steps, 81)
            self.assertIn(game.winner, (PLAYER_X, PLAYER_O, DRAW))


if __name__ == "__main__":
    unittest.main()