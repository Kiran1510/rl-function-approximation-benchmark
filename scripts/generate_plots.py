"""
Generate all plots from saved experiment results.

Training-score figures come from results/*.json.gz; the greedy-score figures
(heatmap_greedy.png, frame_effect.png) from results/evaluation_greedy.json,
written by scripts/evaluate.py --save.

Usage:
    python scripts/generate_plots.py              # <repo>/results -> <repo>/figures
    python scripts/generate_plots.py --dir path/  # custom results directory
"""

import argparse
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from snake_rl.utils.experiment import load_results, ExperimentResult
from snake_rl.utils.plotting import (
    ALGO_LABELS as ALGO_DISPLAY,
    REP_LABELS as REP_DISPLAY,
    REP_COLORS, REP_LINESTYLES, REP_ORDER,
    plot_frame_effect,
    plot_score_heatmap,
    plot_learning_curve,
    plot_comparison,
    plot_comparison_by_representation,
    plot_final_performance_table,
    plot_performance_heatmap,
)

RESULTS_DIR = os.path.join(ROOT, "results")
GREEDY_PATH = os.path.join(RESULTS_DIR, "evaluation_greedy.json")
FIGURES_DIR = os.path.join(ROOT, "figures")


def _output_name(name: str) -> str:
    """Output filename stem for a run. Results written before the rename used
    the identifier 'mlp_sarsa' for the Double DQN; map it to 'double_dqn'."""
    return name.replace("mlp_sarsa", "double_dqn")


def load_all_results(results_dir: str) -> dict:
    """Load all JSON result files from a directory."""
    results = {}
    if not os.path.exists(results_dir):
        print(f"Results directory not found: {results_dir}")
        return results

    for fname in sorted(os.listdir(results_dir)):
        if fname.endswith(".json") or fname.endswith(".json.gz"):
            filepath = os.path.join(results_dir, fname)
            try:
                result = load_results(filepath)
                key = result.config.name
                results[key] = result
                print(f"  Loaded: {fname} ({result.n_runs} seeds)")
            except Exception as e:
                print(f"  FAILED: {fname} — {e}")

    return results


def generate_all_plots(results: dict, figures_dir: str):
    """Generate all standard plots."""
    os.makedirs(figures_dir, exist_ok=True)
    all_results = list(results.values())

    if not all_results:
        print("No results to plot.")
        return

    # 1. Individual learning curves (in their own folder)
    print("\n--- Individual learning curves ---")
    for name, result in results.items():
        save_path = os.path.join(figures_dir, "learning_curves", f"{_output_name(name)}.png")
        plot_learning_curve(result, window=100, save_path=save_path)

    # 2. Comparison by algorithm (all reps on one plot per algo)
    print("\n--- Algorithm comparison plots ---")
    algos = set()
    reps = set()
    for name in results:
        parts = name.split("__")
        if len(parts) == 2:
            algos.add(parts[0])
            reps.add(parts[1])

    for algo in sorted(algos):
        algo_results = [r for name, r in results.items() if name.split("__")[0] == algo]
        algo_results.sort(key=lambda r: REP_ORDER.index(r.config.representation)
                          if r.config.representation in REP_ORDER else len(REP_ORDER))
        if algo_results:
            reps_here = [r.config.representation for r in algo_results]
            labels = [REP_DISPLAY.get(rep, rep) for rep in reps_here]
            display = ALGO_DISPLAY.get(algo, algo)
            save_path = os.path.join(figures_dir, f"comparison_{_output_name(algo)}.png")
            plot_comparison(
                algo_results, labels=labels,
                title=f"{display}: training score by representation",
                save_path=save_path,
                colors=[REP_COLORS.get(rep, "gray") for rep in reps_here],
                linestyles=[REP_LINESTYLES.get(rep, "-") for rep in reps_here],
            )

    # 3. Comparison by representation (all algos on one plot per rep)
    print("\n--- Representation comparison plots ---")
    for rep in sorted(reps):
        rep_results = [r for name, r in results.items() if name.endswith(f"__{rep}")]
        if rep_results:
            labels = [ALGO_DISPLAY.get(r.config.algorithm, r.config.algorithm)
                      for r in rep_results]
            display = REP_DISPLAY.get(rep, rep)
            save_path = os.path.join(figures_dir, f"comparison_{rep}.png")
            plot_comparison(
                rep_results, labels=labels,
                title=f"{display}: training score by learner",
                save_path=save_path,
            )

    # 4. Multi-panel comparison (one panel per representation)
    if len(all_results) >= 3:
        print("\n--- Per-representation panel comparison ---")
        save_path = os.path.join(figures_dir, "comparison_by_representation.png")
        plot_comparison_by_representation(all_results, save_path=save_path)

    # 5. Final performance bar chart
    print("\n--- Final performance bar chart ---")
    save_path = os.path.join(figures_dir, "final_performance.png")
    plot_final_performance_table(all_results, save_path=save_path)

    # 6. Heatmap (algorithms × representations summary)
    print("\n--- Performance heatmap ---")
    save_path = os.path.join(figures_dir, "heatmap.png")
    plot_performance_heatmap(all_results, save_path=save_path)

    # 7. Greedy-score figures (the primary metric), if the evaluation exists
    greedy_figures(GREEDY_PATH, figures_dir)

    # 8. Print summary table (for copy-paste into report)
    print("\n" + "=" * 70)
    print("RESULTS TABLE (for report)")
    print("=" * 70)
    print(f"\n{'Configuration':<40} {'Mean':>8} {'± Std':>8} {'Max':>6}")
    print("-" * 65)
    for name in sorted(results.keys()):
        result = results[name]
        perf = result.final_performance()
        max_score = max(max(l.scores) for l in result.run_loggers)
        print(f"{name:<40} {perf['mean_score']:>8.2f} {perf['std_score']:>8.2f} {max_score:>6}")


def greedy_figures(path: str, figures_dir: str) -> None:
    """Heatmap of greedy scores and the frame-effect dumbbell chart."""
    if not os.path.exists(path):
        print(f"\n(no {os.path.relpath(path, ROOT)}; skipping greedy-score figures)")
        return
    from run_experiments import ALGO_IDS
    from compare import t_ci
    with open(path) as f:
        policies = json.load(f)["policies"]
    means, intervals = {}, {}
    for key, pol in policies.items():
        if "/" not in key:
            continue
        algo, rep = key.split("/")
        algo = ALGO_IDS.get(algo, algo)
        x = np.asarray(pol["per_seed"], float)
        lo, hi = t_ci(x)
        means[(algo, rep)] = float(x.mean())
        intervals[(algo, rep)] = (float(x.mean()), lo, hi)
    print("\n--- Greedy-score figures ---")
    plot_score_heatmap(means, "Greedy score of the final weights (ε = 0, 10 seeds × 100 games)",
                       colorbar_label="Mean greedy score",
                       save_path=os.path.join(figures_dir, "heatmap_greedy.png"))
    plot_frame_effect(intervals, save_path=os.path.join(figures_dir, "frame_effect.png"))


def main():
    parser = argparse.ArgumentParser(description="Generate plots from experiment results")
    parser.add_argument("--dir", type=str, default=RESULTS_DIR,
                        help="Results directory (default: results/)")
    parser.add_argument("--figures", type=str, default=FIGURES_DIR,
                        help="Output directory for figures (default: figures/)")
    args = parser.parse_args()

    print("=" * 70)
    print("PLOT GENERATION")
    print("=" * 70)
    print(f"\nLoading results from: {os.path.abspath(args.dir)}")

    results = load_all_results(args.dir)
    if not results:
        print("\nNo results found. Run experiments first:")
        print("  python scripts/run_experiments.py --quick --parallel")
        sys.exit(1)

    print(f"\nLoaded {len(results)} configurations.")
    generate_all_plots(results, args.figures)

    print(f"\nFigures saved to: {os.path.abspath(args.figures)}/")


if __name__ == "__main__":
    main()
