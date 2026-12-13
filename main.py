from benchmarks.run_benchmarks import run_scalability_benchmark, run_convergence_benchmark
from benchmarks.plot_results import generate_all_plots


def main() -> None:
    print("Pornire evaluare performante MCTS pe Ultimate Tic-Tac-Toe...\n")
    run_scalability_benchmark()
    run_convergence_benchmark()
    generate_all_plots()
    print("\nEvaluare completa! Verifica CSV-urile si graficele PNG din folderul results/.")


if __name__ == "__main__":
    main()