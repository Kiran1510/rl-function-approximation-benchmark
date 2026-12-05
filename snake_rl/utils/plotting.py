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
# Categorical slots in a fixed order, checked for colour-blind separation
# (worst adjacent CVD delta-E 11.8, normal-vision 20.5 on white).
ALGO_COLORS = {
    "linear_sarsa":      "#257de0",   # blue
    "linear_sarsa_adam": "#f47230",   # orange
    "tile_joint_sarsa":  "#00b894",   # aqua
    "tile_subset_sarsa": "#f2a600",   # yellow
    "neural_sarsa":      "#ee7fac",   # magenta
    "double_dqn":        "#008a17",   # green
    "tile_sarsa":        "#00b894",
    "mlp_sarsa":         "#008a17",
}
# For plots whose lines are representations: one colour per base representation
# (the first three slots, which stay distinct even all-pairs), dashed for the
# heading-relative twin.
REP_COLORS = {
    "compact": "#257de0", "compact_relative": "#257de0",
    "local": "#f47230", "local_relative": "#f47230",
    "extended": "#00b894", "extended_relative": "#00b894",
}
REP_LINESTYLES = {r: ("--" if r.endswith("_relative") else "-")
                  for r in REP_COLORS}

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
    colors: Optional[list] = None,
    linestyles: Optional[list] = None,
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

    if colors is None:
        colors = [ALGO_COLORS.get(r.config.algorithm, "gray") for r in results]
    if linestyles is None:
        linestyles = ["-"] * len(results)

    fig, ax = plt.subplots(figsize=figsize)

    for result, label, color, ls in zip(results, labels, colors, linestyles):
        mean, std = result.mean_learning_curve(window)
        episodes = np.arange(len(mean)) + window
        ax.plot(episodes, mean, linewidth=1.5, color=color, linestyle=ls, label=label)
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

    fig.suptitle("Training score by representation (100-episode moving average, ±1 std over seeds)", fontsize=13, y=1.02)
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
        ax.bar(x + offset, means, width * 0.9, yerr=stds, capsize=2,
               label=ALGO_LABELS.get(algo, algo),
               color=ALGO_COLORS.get(algo, "gray"), error_kw={"linewidth": 0.8})

    ax.set_xticks(x)
    ax.set_xticklabels([REP_LABELS_SHORT.get(r, r) for r in reps], fontsize=10)
    ax.set_ylabel("Mean score")
    ax.set_title(f"Training score (last {last_n:,} episodes), mean ± std over seeds")
    ax.legend(fontsize=9, ncol=3)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    return fig


def plot_score_heatmap(
    scores: dict,
    title: str,
    colorbar_label: str = "Mean score",
    save_path: Optional[str] = None,
    figsize: Optional[tuple] = None,
):
    """Heatmap of scores[(algorithm, representation)]: algorithms as rows,
    representations as columns, one sequential hue, value printed in each cell."""
    _check_matplotlib()

    algos = [a for a in ALGO_ORDER if any((a, r) in scores for r in REP_ORDER)]
    reps = [r for r in REP_ORDER if any((a, r) in scores for a in ALGO_ORDER)]
    matrix = np.array([[scores.get((a, r), np.nan) for r in reps] for a in algos])

    if figsize is None:
        figsize = (1.3 * len(reps) + 3, 0.6 * len(algos) + 1.6)
    fig, ax = plt.subplots(figsize=figsize)
    vmax = np.nanmax(matrix)
    im = ax.imshow(matrix, cmap="Blues", aspect="auto", vmin=0, vmax=vmax)
    plt.colorbar(im, ax=ax, label=colorbar_label)

    ax.set_xticks(range(len(reps)))
    ax.set_yticks(range(len(algos)))
    ax.set_xticklabels([REP_LABELS_SHORT.get(r, r) for r in reps], fontsize=10)
    ax.set_yticklabels([ALGO_LABELS.get(a, a) for a in algos], fontsize=10)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # white gaps between cells
    ax.set_xticks(np.arange(len(reps) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(algos) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)

    for i in range(len(algos)):
        for j in range(len(reps)):
            val = matrix[i, j]
            if not np.isnan(val):
                color = "white" if val > 0.55 * vmax else "#191919"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=11, color=color)

    ax.set_title(title, fontsize=13)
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
    """Heatmap of the mean training score over each seed's last `last_n` episodes."""
    scores = {(r.config.algorithm, r.config.representation):
              r.final_performance(last_n)["mean_score"] for r in results}
    return plot_score_heatmap(scores, f"Training score (last {last_n:,} episodes, ε = 0.01)",
                              save_path=save_path, figsize=figsize)


def plot_frame_effect(
    scores: dict,
    title: str = "Greedy score, absolute vs. heading-relative frame",
    save_path: Optional[str] = None,
    figsize: tuple = (11, 3.6),
):
    """Dumbbell chart, one panel per base representation: for each learner, the
    score with the absolute features (hollow) and their heading-relative twin
    (filled). scores[(algorithm, representation)] = (mean, low, high); the
    interval is drawn as a thin line through each dot."""
    _check_matplotlib()
    bases = [b for b in ("compact", "local", "extended")
             if any((a, b) in scores and (a, f"{b}_relative") in scores for a in ALGO_ORDER)]
    algos = [a for a in ALGO_ORDER if any((a, b) in scores for b in bases)]
    fig, axes = plt.subplots(1, len(bases), figsize=figsize, sharey=True, sharex=True, squeeze=False)
    abs_color, rel_color = "#8c8c8c", "#257de0"
    y = np.arange(len(algos))[::-1]
    for ax, base in zip(axes[0], bases):
        for yi, a in zip(y, algos):
            if (a, base) not in scores:
                continue
            m0, lo0, hi0 = scores[(a, base)]
            m1, lo1, hi1 = scores[(a, f"{base}_relative")]
            ax.plot([m0, m1], [yi, yi], color="#cccccc", linewidth=2, zorder=1)
            ax.plot([lo0, hi0], [yi, yi], color=abs_color, linewidth=1, zorder=2)
            ax.plot([lo1, hi1], [yi, yi], color=rel_color, linewidth=1, zorder=2)
            ax.scatter([m0], [yi], s=55, facecolor="white", edgecolor=abs_color,
                       linewidth=1.8, zorder=3, label="Absolute frame" if yi == y[0] else None)
            ax.scatter([m1], [yi], s=55, color=rel_color, edgecolor="white", linewidth=1,
                       zorder=4, label="Heading-relative" if yi == y[0] else None)
        ax.set_title(REP_LABELS.get(base, base).split(" (")[0], fontsize=11)
        ax.set_yticks(y)
        ax.set_yticklabels([ALGO_LABELS.get(a, a) for a in algos], fontsize=10)
        ax.grid(True, axis="x", alpha=0.3)
        ax.set_axisbelow(True)
        ax.set_xlabel("Greedy score")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=10,
               bbox_to_anchor=(0.5, -0.08), frameon=False)
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    return fig
