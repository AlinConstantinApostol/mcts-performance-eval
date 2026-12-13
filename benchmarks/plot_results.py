from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-GUI backend (safe to run from a terminal/script)
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _load_scalability_csv(csv_path: Path) -> dict[str, list[dict[str, float]]]:
    """Read scalability_data.csv and group its rows by scenario name."""
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            grouped[row["scenario"]].append({
                "simulations": float(row["simulations"]),
                "mean_time_ms": float(row["mean_time_ms"]),
                "std_time_ms": float(row["std_time_ms"]),
                "mean_peak_kib": float(row["mean_peak_kib"]),
                "mean_nodes": float(row["mean_nodes"]),
                "mean_max_depth": float(row["mean_max_depth"]),
            })
    return grouped


def plot_time_scalability(grouped: dict[str, list[dict[str, float]]]) -> Path:
    """Plot 1: mean execution time (ms) vs number of simulations N, one line per scenario."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for scenario, entries in grouped.items():
        xs = [e["simulations"] for e in entries]
        ys = [e["mean_time_ms"] for e in entries]
        yerr = [e["std_time_ms"] for e in entries]
        # Error bars show the standard deviation across trials
        ax.errorbar(xs, ys, yerr=yerr, marker="o", capsize=3, linewidth=2, label=scenario)

    ax.set_title("Scalabilitatea timpului de executie MCTS pe stari din Ultimate Tic-Tac-Toe")
    ax.set_xlabel("Numar de simulari (N)")
    ax.set_ylabel("Timp mediu per mutare (ms)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()

    out_path = RESULTS_DIR / "time_vs_simulations.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_memory_and_nodes(grouped: dict[str, list[dict[str, float]]]) -> Path:
    """Plot 2: peak memory (KiB) and node count vs N, compared with the N + 1 upper bound."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))

    sim_axis: list[float] = []
    for scenario, entries in grouped.items():
        xs = [e["simulations"] for e in entries]
        sim_axis = xs
        mem_ys = [e["mean_peak_kib"] for e in entries]
        node_ys = [e["mean_nodes"] for e in entries]

        ax1.plot(xs, mem_ys, marker="o", linewidth=2, label=scenario)
        ax2.plot(xs, node_ys, marker="s", linewidth=2, label=scenario)

    # Theoretical upper bound from sections 5a/5b: |V_N| <= N + 1
    if sim_axis:
        ax2.plot(
            sim_axis,
            [n + 1 for n in sim_axis],
            linestyle="--",
            color="black",
            linewidth=1.5,
            label="Limita teoretica (N + 1)",
        )

    ax1.set_title("Consum maxim de memorie (tracemalloc)")
    ax1.set_xlabel("Numar de simulari (N)")
    ax1.set_ylabel("Memorie peak (KiB)")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=8)

    ax2.set_title("Numar de noduri create in arborele MCTS")
    ax2.set_xlabel("Numar de simulari (N)")
    ax2.set_ylabel("Noduri alocate (|V|)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_path = RESULTS_DIR / "memory_and_nodes_vs_simulations.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_convergence(csv_path: Path) -> Path:
    """Plot 3: win rate vs random player and mean time per move, both against N."""
    sims, win_rates, move_times = [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sims.append(int(row["simulations"]))
            win_rates.append(float(row["win_rate_pct"]))
            move_times.append(float(row["avg_move_time_ms"]))

    fig, ax1 = plt.subplots(figsize=(8.0, 4.8))
    color_win = "#1f77b4"
    color_time = "#d62728"

    # Left axis: win rate
    ax1.set_xlabel("Numar de simulari MCTS (N)")
    ax1.set_ylabel("Rata de castig vs. Random (%)", color=color_win)
    line1 = ax1.plot(sims, win_rates, marker="o", linewidth=2.2, color=color_win, label="Win Rate (%)")
    ax1.tick_params(axis="y", labelcolor=color_win)
    ax1.set_ylim(0, 108)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Right axis: time per move (shares the same x axis)
    ax2 = ax1.twinx()
    ax2.set_ylabel("Timp mediu per mutare (ms)", color=color_time)
    line2 = ax2.plot(sims, move_times, marker="s", linestyle="--", linewidth=2.0, color=color_time, label="Timp/mutare (ms)")
    ax2.tick_params(axis="y", labelcolor=color_time)

    # Single legend for both axes
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="lower right")
    ax1.set_title("Compromisul Calitate vs. Cost de Executie (MCTS vs. Jucator Aleator)")
    fig.tight_layout()

    out_path = RESULTS_DIR / "quality_vs_time.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def generate_all_plots() -> list[Path]:
    """Generate every plot whose CSV exists in results/ and return the PNG paths."""
    scalability_csv = RESULTS_DIR / "scalability_data.csv"
    convergence_csv = RESULTS_DIR / "convergence_data.csv"
    outputs: list[Path] = []

    if scalability_csv.exists():
        grouped = _load_scalability_csv(scalability_csv)
        outputs.append(plot_time_scalability(grouped))
        outputs.append(plot_memory_and_nodes(grouped))

    if convergence_csv.exists():
        outputs.append(plot_convergence(convergence_csv))

    for p in outputs:
        print(f"Grafic generat: {p}")
    return outputs


if __name__ == "__main__":
    generate_all_plots()
