from __future__ import annotations

import csv
import gc
import random
import statistics
import tracemalloc
from pathlib import Path

from core.game_engine import GameEngine, PLAYER_X, PLAYER_O, DRAW
from core.mcts import MCTS
from core.scenarios import get_all_benchmark_scenarios

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SIMULATION_LEVELS = [50, 100, 250, 500, 1000, 2000]


def run_scalability_benchmark(
    sim_levels: list[int] | None = None,
    trials: int = 5,
    seed: int = 42,
) -> Path:
    """Measure time, peak memory, node count and tree depth for every scenario and N.

    Each (scenario, N) pair is run `trials` times; the means are saved to scalability_data.csv.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sim_levels = sim_levels or SIMULATION_LEVELS
    scenarios = get_all_benchmark_scenarios()
    csv_path = RESULTS_DIR / "scalability_data.csv"

    rows: list[dict[str, object]] = []
    print("=== Benchmark 1: Scalabilitate (Timp, Memorie, Noduri) ===")

    for scenario_name, state in scenarios.items():
        legal_count = len(state.get_legal_moves())
        for n_sim in sim_levels:
            times_ms: list[float] = []
            peaks_kib: list[float] = []
            nodes_list: list[int] = []
            depths_list: list[int] = []

            for trial in range(trials):
                # Different but reproducible seed for each trial
                random.seed(seed + trial)
                ai = MCTS(num_simulations=n_sim)

                # Clean up garbage first so the memory peak only reflects this search
                gc.collect()
                tracemalloc.start()
                ai.choose_move(state)
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                stats = ai.last_stats
                times_ms.append(float(stats["time"]) * 1000.0)
                peaks_kib.append(peak_bytes / 1024.0)
                nodes_list.append(int(stats["nodes_created"]))
                depths_list.append(int(stats["max_depth"]))

            # Aggregate the trials into one CSV row
            row = {
                "scenario": scenario_name,
                "legal_moves_root": legal_count,
                "simulations": n_sim,
                "mean_time_ms": round(statistics.mean(times_ms), 3),
                "std_time_ms": round(statistics.stdev(times_ms) if trials > 1 else 0.0, 3),
                "mean_peak_kib": round(statistics.mean(peaks_kib), 2),
                "mean_nodes": round(statistics.mean(nodes_list), 1),
                "mean_max_depth": round(statistics.mean(depths_list), 2),
            }
            rows.append(row)
            print(
                f"{scenario_name:18s} | N={n_sim:4d} | "
                f"timp={row['mean_time_ms']:7.2f} ms | "
                f"mem={row['mean_peak_kib']:7.1f} KiB | "
                f"noduri={row['mean_nodes']:6.1f} | "
                f"adancime={row['mean_max_depth']:.1f}"
            )

    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Salvat: {csv_path}\n")
    return csv_path


def run_convergence_benchmark(
    sim_levels: list[int] | None = None,
    games_per_level: int = 12,
    seed: int = 100,
) -> Path:
    """Measure the MCTS win rate against a random player (decision quality vs time per move).

    Plays games_per_level full games for each N; results are saved to convergence_data.csv.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sim_levels = sim_levels or [10, 50, 150, 300]
    csv_path = RESULTS_DIR / "convergence_data.csv"

    rows: list[dict[str, object]] = []
    print("=== Benchmark 2: Convergenta calitatii (MCTS vs Random) ===")

    for n_sim in sim_levels:
        random.seed(seed)
        ai = MCTS(num_simulations=n_sim)
        wins, draws, losses = 0, 0, 0
        move_times_ms: list[float] = []

        for g in range(games_per_level):
            # Alternate who starts to cancel out the first-move advantage
            mcts_player = PLAYER_X if g % 2 == 0 else PLAYER_O
            game = GameEngine(starting_player=PLAYER_X)

            while not game.is_terminal():
                if game.current_player == mcts_player:
                    move = ai.choose_move(game)
                    move_times_ms.append(float(ai.last_stats["time"]) * 1000.0)
                else:
                    move = random.choice(game.get_legal_moves())
                game.apply_move(move, validate=False)

            if game.winner == mcts_player:
                wins += 1
            elif game.winner == DRAW:
                draws += 1
            else:
                losses += 1

        win_rate = (wins / games_per_level) * 100.0
        avg_move_ms = statistics.mean(move_times_ms)
        row = {
            "simulations": n_sim,
            "games": games_per_level,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "win_rate_pct": round(win_rate, 1),
            "avg_move_time_ms": round(avg_move_ms, 2),
        }
        rows.append(row)
        print(
            f"N={n_sim:4d} | V/E/I: {wins}/{draws}/{losses} | "
            f"Win rate: {win_rate:5.1f}% | Timp mediu/mutare: {avg_move_ms:6.2f} ms"
        )

    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Salvat: {csv_path}\n")
    return csv_path


if __name__ == "__main__":
    run_scalability_benchmark()
    run_convergence_benchmark()
