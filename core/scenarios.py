from __future__ import annotations

import random
from core.game_engine import GameEngine, EMPTY, PLAYER_X, PLAYER_O, DRAW


def make_terminal_state() -> GameEngine:
    # Best Case trivial: partida deja incheiata -> choose_move() returneaza None in Theta(1)
    game = GameEngine(starting_player=PLAYER_X)
    game.macro_board[0] = PLAYER_X
    game.macro_board[1] = PLAYER_X
    game.macro_board[2] = PLAYER_X
    game.winner = PLAYER_X
    return game


def make_endgame_forced_state() -> GameEngine:
    # Best Case activ (d = 1, b0 = 1): o singura mutare legala (2, 8) care inchide jocul imediat
    game = GameEngine(starting_player=PLAYER_X)
    game.macro_board = [
        PLAYER_X, PLAYER_X, EMPTY,
        PLAYER_O, DRAW, DRAW,
        PLAYER_O, DRAW, DRAW,
    ]
    game.last_board = 2
    # Mini-tabla 2 are 8 celule ocupate fara 3-in-linie; celula 8 completeaza diagonala 0-4-8 pt X
    base = 2 * 9
    layout = [
        PLAYER_X, PLAYER_O, PLAYER_X,
        PLAYER_O, PLAYER_X, PLAYER_O,
        PLAYER_O, PLAYER_X, EMPTY,
    ]
    for idx, val in enumerate(layout):
        game.cells[base + idx] = val
    return game


def make_center_lock_state() -> GameEngine:
    # Regula de neadiacenta (centru T4): b0 = 5, X castiga cu (4, 2), O ameninta cu (4, 5)
    game = GameEngine(starting_player=PLAYER_X)
    game.macro_board[3] = PLAYER_X
    game.macro_board[5] = PLAYER_X
    game.macro_board[0] = PLAYER_O
    game.macro_board[8] = PLAYER_O
    game.last_board = 4

    base = 4 * 9
    game.cells[base + 0] = PLAYER_X
    game.cells[base + 1] = PLAYER_X
    game.cells[base + 3] = PLAYER_O
    game.cells[base + 4] = PLAYER_O
    return game


def make_midgame_state(target_moves: int = 34, seed: int = 42) -> GameEngine:
    # Average Case: stare de mijloc de partida (determinista si garantat accesibila legal)
    current_seed = seed
    while True:
        rng = random.Random(current_seed)
        game = GameEngine(starting_player=PLAYER_X)
        played = 0
        while played < target_moves and not game.is_terminal():
            legal = game.get_legal_moves()
            game.apply_move(rng.choice(legal), validate=False)
            played += 1
        if not game.is_terminal() and len(game.get_legal_moves()) >= 10:
            return game
        current_seed += 1


def make_opening_state() -> GameEngine:
    # Worst Case: tabla complet goala (b0 = 81, d = 81)
    return GameEngine(starting_player=PLAYER_X)


def get_all_benchmark_scenarios() -> dict[str, GameEngine]:
    # Returneaza setul ordonat de scenarii folosite in benchmark si teste
    return {
        "Best (Terminal)": make_terminal_state(),
        "Best (Final d=1)": make_endgame_forced_state(),
        "Centru T4 (b=5)": make_center_lock_state(),
        "Average (Mijloc)": make_midgame_state(),
        "Worst (Inceput)": make_opening_state(),
    }