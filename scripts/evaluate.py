"""
Evaluate baselines and saved agents under the same environment used for training.

Uses the grid size and step limit from run_experiments.py (20x20, 1,200 steps),
so learned agents and baselines are compared on equal terms. Scores count food
eaten.

Usage:
    python scripts/evaluate.py                           # baselines + all saved agents, greedy
    python scripts/evaluate.py --epsilon 0.01            # match the training-time metric
    python scripts/evaluate.py --episodes 200 --baselines-only
    python scripts/evaluate.py --algo tile --rep local
    python scripts/evaluate.py --jobs 1                  # single process (default: all cores)
"""

import argparse
import contextlib
import io
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from run_experiments import (
    ALGO_IDS, GRID_SIZE, MAX_STEPS_FACTOR, REPRESENTATIONS, WEIGHTS_DIR, weight_name,
)
from snake_rl.env.snake_env import SnakeEnv
from snake_rl.agents.baselines import RandomAgent, GreedyHeuristicAgent, evaluate_agent
from snake_rl.agents.linear_sarsa import LinearSarsaAgent
from snake_rl.agents.tile_sarsa import TileCodingSarsaAgent
from snake_rl.utils.save_load import load_agent_weights

try:
    from snake_rl.agents.double_dqn import DoubleDQNAgent
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

ALGOS = list(ALGO_IDS)
DISPLAY = {"linear": "Linear FA", "tile": "Tile Coding", "dqn": "Double DQN"}


EVAL_SEED_OFFSET = 10_000


def make_env(seed: int) -> SnakeEnv:
    return SnakeEnv(grid_size=GRID_SIZE, max_steps_factor=MAX_STEPS_FACTOR, seed=seed)


def load_agent(algo: str, rep_name: str, seed: int, epsilon: float,
               weights_dir: str = WEIGHTS_DIR):
    """Rebuild an agent with its training configuration and load its weights."""
    rep = REPRESENTATIONS[rep_name]()
    name = weight_name(algo, rep_name, seed)
    if algo == "linear":
        agent = LinearSarsaAgent(rep, seed=seed)
    elif algo == "tile":
        data = np.load(os.path.join(weights_dir, f"{name}.npz"))
        agent = TileCodingSarsaAgent(
            rep,
            n_tilings=int(np.asarray(data["n_tilings"]).ravel()[0]),
            max_size=len(data["w"]),
            seed=seed,
        )
    elif algo == "dqn":
        if not HAS_TORCH:
            raise ImportError("PyTorch required for Double DQN")
        import torch
        ckpt = torch.load(os.path.join(weights_dir, f"{name}.pt"), weights_only=False)
        agent = DoubleDQNAgent(rep, hidden_dims=tuple(ckpt["hidden_dims"]), seed=seed)
    else:
        raise ValueError(f"Unknown algo: {algo}")
    with contextlib.redirect_stdout(io.StringIO()):
        load_agent_weights(agent, name, weights_dir)
    agent.epsilon = epsilon
    return agent


def weight_exists(algo: str, rep_name: str, seed: int, weights_dir: str = WEIGHTS_DIR) -> bool:
    ext = ".pt" if algo == "dqn" else ".npz"
    return os.path.exists(os.path.join(weights_dir, f"{weight_name(algo, rep_name, seed)}{ext}"))


def fmt_causes(causes: dict) -> str:
    total = sum(causes.values())
    return ", ".join(f"{c} {n / total:.0%}" for c, n in sorted(causes.items(), key=lambda kv: -kv[1]))


def _eval_task(task: tuple, episodes: int, epsilon: float, weights_dir: str) -> tuple:
    """Evaluate one (policy, seed) pair on env seed EVAL_SEED_OFFSET + seed.

    task is ("random", None, seed), ("heuristic", None, seed) or (algo, rep_name, seed).
    Runs in a worker process, so it rebuilds everything from picklable arguments.
    """
    if HAS_TORCH:
        import torch
        torch.set_num_threads(1)   # one thread per worker, so workers don't oversubscribe
    kind, rep_name, seed = task
    if kind == "random":
        agent = RandomAgent(seed=seed)
    elif kind == "heuristic":
        agent = GreedyHeuristicAgent()
    else:
        agent = load_agent(kind, rep_name, seed, epsilon, weights_dir)
    r = evaluate_agent(agent, make_env(EVAL_SEED_OFFSET + seed), n_episodes=episodes)
    return task, r["mean_score"], r["max_score"], r["causes"]


class Progress:
    """Progress bar on stderr, shown only when stderr is a terminal (so redirected
    output, e.g. `evaluate.py > results/evaluation_greedy.txt`, stays clean)."""

    def __init__(self, total: int, width: int = 30):
        self.total, self.done, self.width = total, 0, width
        self.start = time.time()
        self.enabled = sys.stderr.isatty()
        self._draw()

    def step(self) -> None:
        self.done += 1
        self._draw()

    def _draw(self) -> None:
        if not self.enabled:
            return
        frac = self.done / self.total if self.total else 1.0
        filled = int(round(frac * self.width))
        elapsed = time.time() - self.start
        eta = f"~{elapsed / self.done * (self.total - self.done):.0f}s left" if self.done else ""
        sys.stderr.write(f"\r  [{'█' * filled}{'░' * (self.width - filled)}] "
                         f"{self.done}/{self.total} evaluations  {elapsed:.0f}s  {eta}   ")
        sys.stderr.flush()

    def close(self) -> None:
        if self.enabled:
            sys.stderr.write("\n")
            sys.stderr.flush()


# Rough relative cost per task, used only to start the slowest tasks first
_COST = {("tile", "local"): 8, ("tile", "extended"): 8, ("tile", "compact"): 3,
         ("tile", "compact_relative"): 3}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baselines and saved agents")
    parser.add_argument("--episodes", type=int, default=100, help="Episodes per agent/seed")
    parser.add_argument("--epsilon", type=float, default=0.0, help="Exploration during evaluation")
    parser.add_argument("--seeds", type=int, default=5, help="Number of saved seeds to evaluate")
    parser.add_argument("--algo", choices=ALGOS, default=None)
    parser.add_argument("--rep", choices=list(REPRESENTATIONS), default=None)
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                        help="Worker processes (default: all CPU cores; 1 = run in this process)")
    parser.add_argument("--weights-dir", type=str, default=WEIGHTS_DIR,
                        help="Directory of saved weights (default: <repo>/weights)")
    args = parser.parse_args()

    # One row per policy: (label, [tasks]). Every policy, baselines included,
    # plays the same games: for seed s the environment is seeded with
    # EVAL_SEED_OFFSET + s, which is distinct from the training env seeds (s + 1000).
    rows = [("Random", [("random", None, s) for s in range(args.seeds)]),
            ("Greedy heuristic", [("heuristic", None, s) for s in range(args.seeds)])]
    n_baselines = len(rows)
    skipped = []
    if not args.baselines_only:
        for algo in ([args.algo] if args.algo else ALGOS):
            if algo == "dqn" and not HAS_TORCH:
                skipped.append(f"  {DISPLAY[algo]}: skipped (PyTorch not installed)")
                continue
            for rep_name in ([args.rep] if args.rep else list(REPRESENTATIONS)):
                seeds = [s for s in range(args.seeds) if weight_exists(algo, rep_name, s, args.weights_dir)]
                if not seeds:
                    skipped.append(f"  {DISPLAY[algo] + ' × ' + rep_name:<30} no weights found")
                    continue
                rows.append((f"{DISPLAY[algo]} × {rep_name}", [(algo, rep_name, s) for s in seeds]))

    tasks = [t for _, row_tasks in rows for t in row_tasks]
    jobs = max(1, min(args.jobs, len(tasks)))
    results = {}
    progress = Progress(len(tasks))
    if jobs == 1:
        for t in tasks:
            results[t] = _eval_task(t, args.episodes, args.epsilon, args.weights_dir)[1:]
            progress.step()
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(var, "1")
        ordered = sorted(tasks, key=lambda t: -_COST.get((t[0], t[1]), 1))
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(_eval_task, t, args.episodes, args.epsilon, args.weights_dir)
                       for t in ordered]
            for f in as_completed(futures):
                t, *rest = f.result()
                results[t] = rest
                progress.step()
    progress.close()

    limit = GRID_SIZE ** 2 * MAX_STEPS_FACTOR
    print(f"Grid {GRID_SIZE}x{GRID_SIZE}, step limit {limit}, "
          f"{args.episodes} episodes, epsilon={args.epsilon}\n")
    print(f"Every policy plays the same {args.seeds} x {args.episodes} games "
          f"(env seeds {EVAL_SEED_OFFSET}..{EVAL_SEED_OFFSET + args.seeds - 1}).")
    print("Values: mean ± sample std across seeds of the per-seed mean score, then per-seed means.\n")
    print("Baselines")
    for i, (label, row_tasks) in enumerate(rows):
        if i == n_baselines:
            print("\nSaved agents")
        report(label, [results[t] for t in row_tasks])
    if skipped:
        print("\n".join(skipped))


def report(label: str, seed_results: list) -> None:
    """Print one row from per-seed (mean score, max score, causes) results."""
    seed_means = [m for m, _, _ in seed_results]
    best = max(b for _, b, _ in seed_results)
    causes = {}
    for _, _, c in seed_results:
        for k, n in c.items():
            causes[k] = causes.get(k, 0) + n
    sd = np.std(seed_means, ddof=1) if len(seed_means) > 1 else 0.0
    per_seed = " ".join(f"{m:.2f}" for m in seed_means)
    print(f"  {label:<30} {np.mean(seed_means):6.2f} ± {sd:5.2f}  max {best:3d}  "
          f"per-seed [{per_seed}]  [{fmt_causes(causes)}]")

if __name__ == "__main__":
    main()
