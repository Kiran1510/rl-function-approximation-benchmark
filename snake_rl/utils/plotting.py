"""
Plotting utilities for visualizing training results.

All functions save to file AND return the figure, so they work
both in scripts (save to disk) and notebooks (inline display).

Requires matplotlib: pip install matplotlib
"""

import os
from typing import Optional

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend for saving
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def _check_matplotlib():
    if not HAS_MPL:
        raise ImportError(
            "matplotlib is required for plotting. "
            "Install with: pip install matplotlib"
        )


# ============================================================
# Shared labels, order and colors
# ============================================================

ALGO_ORDER = ["linear_sarsa", "linear_sarsa_adam", "tile_joint_sarsa", "tile_subset_sarsa", "neural_sarsa",
              "double_dqn", "tile_sarsa", "mlp_sarsa"]
ALGO_LABELS = {
    "linear_sarsa":      "Linear SARSA",
    "linear_sarsa_adam": "Linear SARSA (Adam)",
    "tile_joint_sarsa":  "Tile coding (joint)",
    "tile_subset_sarsa": "Tile coding (subsets)",
    "neural_sarsa":      "Neural SARSA",
    "double_dqn":        "Double DQN",
    "tile_sarsa":        "Tile coding",    # identifier used by earlier result files
    "mlp_sarsa":         "Double DQN",     # identifier used before the DQN rename
}
ALGO_COLORS = {
    "linear_sarsa":      "#4878d0",
    "linear_sarsa_adam": "#82c6e2",
    "tile_joint_sarsa":  "#ee854a",
    "tile_subset_sarsa": "#d65f5f",
    "neural_sarsa":      "#956cb4",
    "double_dqn":        "#6acc65",
    "tile_sarsa":        "#ee854a",
    "mlp_sarsa":         "#6acc65",
}
REP_ORDER = ["compact", "compact_relative", "local", "local_relative",
             "extended", "extended_relative"]
REP_LABELS = {
    "compact":           "Compact (11d)",
    "compact_relative":  "Compact, relative (11d)",
    "local":             "Local (113d)",
    "local_relative":    "Local, relative (113d)",
    "extended":          "Extended (126d)",
    "extended_relative": "Extended, relative (126d)",
}
REP_LABELS_SHORT = {   # multi-line, for heatmap and bar-chart ticks
    "compact":           "Compact\n(11d)",
    "compact_relative":  "Compact\nrelative",
    "local":             "Local\n(113d)",
    "local_relative":    "Local\nrelative",
    "extended":          "Extended\n(126d)",
    "extended_relative": "Extended\nrelative",
}


def _order(items, order):
    """Sort names by a reference order (unknown names last, alphabetically)."""
    return sorted(items, key=lambda n: (order.index(n) if n in order else len(order), n))


# ============================================================
# Single experiment plots
# ============================================================

def _episode_axis(ax) -> None:
    """Label an episode x-axis with compact ticks (0, 5k, 10k, ...) so they don't collide."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    ax.set_xlabel("Episode")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: f"{x / 1000:g}k" if abs(x) >= 1000 else f"{x:g}")
    )


def plot_learning_curve(
    result,
    window: int = 100,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    figsize: tuple = (10, 5),
):
    """
    Plot mean learning curve (score) with confidence band across seeds.

    Parameters
    ----------
    result : ExperimentResult
        Results from one experiment configuration.
    window : int
        Smoothing window size.
    title : str or None
        Plot title (auto-generated if None).
    save_path : str or None
        Path to save the figure. If None, not saved.
    """
    _check_matplotlib()

    mean, std = result.mean_learning_curve(window)
    episodes = np.arange(len(mean)) + window

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(episodes, mean, linewidth=1.5, label="Mean score")
    ax.fill_between(
        episodes, mean - std, mean + std,
        alpha=0.2, label="±1 std"
    )

    if title is None:
        title = f"Learning Curve: {result.config.name}"
    ax.set_title(title, fontsize=13)
    _episode_axis(ax)
    ax.set_ylabel(f"Score (smoothed, window={window})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    return fig


def plot_reward_curve(
    result,
    window: int = 100,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    figsize: tuple = (10, 5),
):
    """Plot mean reward curve with confidence band across seeds."""
    _check_matplotlib()

    mean, std = result.mean_reward_curve(window)
    episodes = np.arange(len(mean)) + window

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(episodes, mean, linewidth=1.5, color="tab:orange", label="Mean reward")
    ax.fill_between(
        episodes, mean - std, mean + std,
        alpha=0.2, color="tab:orange", label="±1 std"
    )

    if title is None:
        title = f"Reward Curve: {result.config.name}"
    ax.set_title(title, fontsize=13)
    _episode_axis(ax)
    ax.set_ylabel(f"Total Reward (smoothed, window={window})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    return fig


# ============================================================
# Comparison plots
# ============================================================

def plot_comparison(
    results: list,
    labels: Optional[list[str]] = None,
    window: int = 100,
    title: str = "Algorithm Comparison",
    save_path: Optional[str] = None,
    figsize: tuple = (12, 6),
):
    """
    Compare learning curves from multiple experiments on one plot.

    Parameters
    ----------
    results : list of ExperimentResult
        Results to compare.
    labels : list of str or None
        Legend labels (auto-generated from config if None).
    window : int
        Smoothing window.
    title : str
        Plot title.
    save_path : str or None
        Path to save the figure.
    """
    _check_matplotlib()

    if labels is None:
        labels = [r.config.name for r in results]

    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))

    fig, ax = plt.subplots(figsize=figsize)

    for result, label, color in zip(results, labels, colors):
        mean, std = result.mean_learning_curve(window)
        episodes = np.arange(len(mean)) + window
        ax.plot(episodes, mean, linewidth=1.5, color=color, label=label)
        ax.fill_between(episodes, mean - std, mean + std, alpha=0.15, color=color)

    ax.set_title(title, fontsize=13)
    _episode_axis(ax)
    ax.set_ylabel(f"Score (smoothed, window={window})")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    return fig


def plot_comparison_by_representation(
    results: list,
    window: int = 100,
    save_path: Optional[str] = None,
    figsize: Optional[tuple] = None,
):
    """
    Create a multi-panel figure: one subplot per representation, comparing
    algorithms within each. When every representation comes with its
    heading-relative twin, panels form a grid (columns: base representation,
    rows: absolute / relative frame); otherwise one row. figsize defaults to
    about 4.5 x 4.2 inches per panel.

    Parameters
    ----------
    results : list of ExperimentResult
        All experiment results (will be grouped by representation).
    """
    _check_matplotlib()

    # Group by representation
    rep_groups: dict[str, list] = {}
    for r in results:
        rep_groups.setdefault(r.config.representation, []).append(r)
    reps = _order(rep_groups, REP_ORDER)

    # With every absolute/relative pair present, lay the panels out as a grid:
    # columns compact / local / extended, rows absolute / heading-relative.
    bases = [b for b in ("compact", "local", "extended")
             if b in rep_groups and f"{b}_relative" in rep_groups]
    if bases and len(bases) * 2 == len(reps):
        layout = [bases, [f"{b}_relative" for b in bases]]
    else:
        layout = [reps]
    n_rows, n_cols = len(layout), len(layout[0])
    if figsize is None:
        figsize = (4.5 * n_cols, 4.2 * n_rows)
    # sharey=False: each representation has a different score range
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharey=False, squeeze=False)

    for row, names in zip(axes, layout):
        for ax, rep_name in zip(row, names):
            for r in sorted(rep_groups[rep_name],
                            key=lambda r: (ALGO_ORDER.index(r.config.algorithm)
                                           if r.config.algorithm in ALGO_ORDER else len(ALGO_ORDER))):
                mean, std = r.mean_learning_curve(window)
                episodes = np.arange(len(mean)) + window
                algo = r.config.algorithm
                color = ALGO_COLORS.get(algo, "gray")
                ax.plot(episodes, mean, linewidth=1.5, color=color,
                        label=ALGO_LABELS.get(algo, algo))
                ax.fill_between(episodes, mean - std, mean + std, alpha=0.15, color=color)
            ax.set_title(REP_LABELS.get(rep_name, rep_name), fontsize=11)
            _episode_axis(ax)
            ax.grid(True, alpha=0.3)
            ax.set_ylabel(f"Score (window={window})")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9,
               bbox_to_anchor=(0.5, -0.04 if n_rows > 1 else -0.08))

    fig.suptitle("Algorithm × Representation Comparison", fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    return fig


def plot_final_performance_table(
    results: list,
    last_n: int = 1000,
    save_path: Optional[str] = None,
    figsize: tuple = (14, 5),
):
    """Bar chart of final performance grouped by representation."""
    _check_matplotlib()

    # Build score lookup
    scores: dict[tuple, tuple] = {}
    for r in results:
        perf = r.final_performance(last_n)
        scores[(r.config.algorithm, r.config.representation)] = (
            perf["mean_score"], perf["std_score"]
        )

    reps = [r for r in REP_ORDER if any((a, r) in scores for a in ALGO_ORDER)]
    algos = [a for a in ALGO_ORDER if any((a, r) in scores for r in REP_ORDER)]

    n_reps = len(reps)
    n_algos = len(algos)
    x = np.arange(n_reps)
    width = 0.8 / max(n_algos, 1)

    fig, ax = plt.subplots(figsize=figsize)

    for i, algo in enumerate(algos):
        means = [scores.get((algo, rep), (0, 0))[0] for rep in reps]
        stds  = [scores.get((algo, rep), (0, 0))[1] for rep in reps]
        offset = (i - n_algos / 2 + 0.5) * width
        bars = ax.bar(x + offset, means, width, yerr=stds, capsize=3,
                      label=ALGO_LABELS.get(algo, algo),
                      color=ALGO_COLORS.get(algo, "gray"), alpha=0.85)
        for bar, mean in zip(bars, means):
            if mean > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.4,
                        f"{mean:.1f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([REP_LABELS_SHORT.get(r, r) for r in reps], fontsize=10)
    ax.set_ylabel(f"Mean Score (final {last_n} episodes)")
    ax.set_title(f"Final Performance: All Configurations (last {last_n} episodes)")
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    return fig


def plot_performance_heatmap(
    results: list,
    last_n: int = 1000,
    save_path: Optional[str] = None,
    figsize: Optional[tuple] = None,
):
    """
    Heatmap of final mean scores: algorithms (rows) × representations (cols).
    Clean summary figure for a paper.
    """
    _check_matplotlib()

    scores: dict[tuple, float] = {}
    for r in results:
        perf = r.final_performance(last_n)
        scores[(r.config.algorithm, r.config.representation)] = perf["mean_score"]

    algos = [a for a in ALGO_ORDER if any((a, r) in scores for r in REP_ORDER)]
    reps  = [r for r in REP_ORDER  if any((a, r) in scores for a in ALGO_ORDER)]

    matrix = np.array([
        [scores.get((a, r), np.nan) for r in reps]
        for a in algos
    ])

    if figsize is None:
        figsize = (1.5 * len(reps) + 3, 0.8 * len(algos) + 1.5)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
    plt.colorbar(im, ax=ax, label="Mean Score")

    ax.set_xticks(range(len(reps)))
    ax.set_yticks(range(len(algos)))
    ax.set_xticklabels([REP_LABELS_SHORT.get(r, r) for r in reps], fontsize=10)
    ax.set_yticklabels([ALGO_LABELS.get(a, a) for a in algos], fontsize=10)

    for i in range(len(algos)):
        for j in range(len(reps)):
            val = matrix[i, j]
            if not np.isnan(val):
                text_color = "black" if val < matrix[~np.isnan(matrix)].max() * 0.7 else "white"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                        fontsize=11, fontweight="bold", color=text_color)

    ax.set_title(f"Final Mean Score (last {last_n} episodes)", fontsize=13)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    return fig
