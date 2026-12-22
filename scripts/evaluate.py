"""
Evaluate baselines and saved agents under the same environment used for training.

Uses the grid size and step limit from run_experiments.py (20x20, 1,200 steps),
so learned agents and baselines are compared on equal terms. Scores count food
eaten.

Usage:
    python scripts/evaluate.py                           # baselines + all saved agents, greedy
    python scripts/evaluate.py --epsilon 0.01            # match the training-time metric
    python scripts/evaluate.py --episodes 200 --baselines-only
    python scripts/evaluate.py --algo tile_subset --rep local
    python scripts/evaluate.py --jobs 1                  # single process (default: all cores)
    python scripts/evaluate.py --save results/evaluation_greedy.json   # per-seed scores for compare.py
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from run_experiments import (
    ALGO_IDS, GRID_SIZE, MAX_STEPS_FACTOR, REPRESENTATIONS, WEIGHTS_DIR, weight_name,
)
from snake_rl.env.snake_env import SnakeEnv
from snake_rl.agents.baselines import RandomAgent, GreedyHeuristicAgent, PlanningAgent, evaluate_agent
from snake_rl.agents.linear_sarsa import LinearSarsaAgent
from snake_rl.agents.tile_sarsa import TileCodingSarsaAgent
from snake_rl.utils.save_load import load_agent_weights

try:
    from snake_rl.agents.double_dqn import DoubleDQNAgent
    from snake_rl.agents.neural_sarsa import NeuralSarsaAgent
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

ALGOS = list(ALGO_IDS)
DISPLAY = {"linear": "Linear SARSA", "linear_adam": "Linear SARSA (Adam)", "tile_joint": "Tile (joint)", "tile_subset": "Tile (subset)",
           "nsarsa": "Neural SARSA", "dqn": "Double DQN"}
TORCH_ALGOS = ("nsarsa", "dqn")


EVAL_SEED_OFFSET = 10_000
CEILING_STEPS = 5_000   # step limit for the planning player's context-only run


def make_env(seed: int) -> SnakeEnv:
    return SnakeEnv(grid_size=GRID_SIZE, max_steps_factor=MAX_STEPS_FACTOR, seed=seed)


def load_agent(algo: str, rep_name: str, seed: int, epsilon: float,
               weights_dir: str = WEIGHTS_DIR, alpha: float = None):
    """Rebuild an agent with its training configuration and load its weights.

    alpha selects a sweep run's weights (names tagged __a<alpha>)."""
    rep = REPRESENTATIONS[rep_name]()
    name = weight_name(algo, rep_name, seed, alpha)
    if algo in ("linear", "linear_adam"):
        agent = LinearSarsaAgent(rep, seed=seed)
    elif algo in ("tile_joint", "tile_subset"):
        data = np.load(os.path.join(weights_dir, f"{name}.npz"))
        coder = str(data["coder"].ravel()[0]) if "coder" in data.files else "joint"
        kwargs = {}
        if coder == "subset":
            kwargs = dict(subsets=data["subsets"],
                          subset_size=int(data["subset_size"].ravel()[0]),
                          n_tiles_per_dim=int(data["n_tiles_per_dim"].ravel()[0]))
        agent = TileCodingSarsaAgent(
            rep,
            coder=coder,
            n_tilings=int(np.asarray(data["n_tilings"]).ravel()[0]),
            max_size=len(data["w"]),
            seed=seed,
            **kwargs,
        )
    elif algo in TORCH_ALGOS:
        if not HAS_TORCH:
            raise ImportError("PyTorch required for Double DQN and neural SARSA")
        import torch
        ckpt = torch.load(os.path.join(weights_dir, f"{name}.pt"), weights_only=False)
        cls = DoubleDQNAgent if algo == "dqn" else NeuralSarsaAgent
        agent = cls(rep, hidden_dims=tuple(ckpt["hidden_dims"]), seed=seed)
    else:
        raise ValueError(f"Unknown algo: {algo}")
    with contextlib.redirect_stdout(io.StringIO()):
        load_agent_weights(agent, name, weights_dir)
    agent.epsilon = epsilon
    return agent


def weight_exists(algo: str, rep_name: str, seed: int, weights_dir: str = WEIGHTS_DIR) -> bool:
    ext = ".pt" if algo in TORCH_ALGOS else ".npz"
    return os.path.exists(os.path.join(weights_dir, f"{weight_name(algo, rep_name, seed)}{ext}"))


def fmt_causes(causes: dict) -> str:
    total = sum(causes.values())
    return ", ".join(f"{c} {n / total:.0%}" for c, n in sorted(causes.items(), key=lambda kv: -kv[1]))


def _eval_task(task: tuple, episodes: int, epsilon: float, weights_dir: str) -> tuple:
    """Evaluate one (policy, seed) pair on env seed EVAL_SEED_OFFSET + seed.

    task is ("random", None, seed), ("heuristic", None, seed), ("planning", None, seed)
    or (algo, rep_name, seed).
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
    elif kind in ("planning", "planning_ceiling"):
        agent = PlanningAgent()
    else:
        agent = load_agent(kind, rep_name, seed, epsilon, weights_dir)
    env = make_env(EVAL_SEED_OFFSET + seed)
    if kind == "planning_ceiling":   # same seeds, longer step limit; context only
        env = SnakeEnv(grid_size=GRID_SIZE, max_steps_factor=CEILING_STEPS / GRID_SIZE ** 2,
                       seed=EVAL_SEED_OFFSET + seed)
    r = evaluate_agent(agent, env, n_episodes=episodes)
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
def _cost(task: tuple) -> int:
    if task[0] == "planning_ceiling":
        return 60
    if task[0] == "planning":
        return 20
    if task[0] == "tile_joint" and not task[1].startswith("compact"):
        return 8
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baselines and saved agents")
    parser.add_argument("--episodes", type=int, default=100, help="Episodes per agent/seed")
    parser.add_argument("--epsilon", type=float, default=0.0, help="Exploration during evaluation")
    parser.add_argument("--seeds", type=int, default=10, help="Number of saved seeds to evaluate")
    parser.add_argument("--algo", choices=ALGOS, default=None)
    parser.add_argument("--rep", choices=list(REPRESENTATIONS), default=None)
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                        help="Worker processes (default: all CPU cores; 1 = run in this process)")
    parser.add_argument("--weights-dir", type=str, default=WEIGHTS_DIR,
                        help="Directory of saved weights (default: <repo>/weights)")
    parser.add_argument("--planner-ceiling", action="store_true",
                        help=f"Also run the planning player with a {CEILING_STEPS:,}-step limit "
                             "(context only: shows how far the 1,200-step limit caps it)")
    parser.add_argument("--save", type=str, default=None, metavar="PATH",
                        help="Also write per-seed scores as JSON (input for scripts/compare.py)")
    args = parser.parse_args()

    # One row per policy: (label, [tasks]). Every policy, baselines included,
    # uses the same environment seeds: for seed s the environment is seeded with
    # EVAL_SEED_OFFSET + s, which is distinct from the training env seeds (s + 1000).
    rows = [("Random", [("random", None, s) for s in range(args.seeds)]),
            ("Greedy heuristic", [("heuristic", None, s) for s in range(args.seeds)]),
            ("Planning player", [("planning", None, s) for s in range(args.seeds)])]
    if args.planner_ceiling:
        rows.append((f"Planning, {CEILING_STEPS:,}-step limit (context)",
                     [("planning_ceiling", None, s) for s in range(args.seeds)]))
    n_baselines = len(rows)
    skipped = []
    if not args.baselines_only:
        for algo in ([args.algo] if args.algo else ALGOS):
            if algo in TORCH_ALGOS and not HAS_TORCH:
                skipped.append(f"  {DISPLAY[algo]}: skipped (PyTorch not installed)")
                continue
            for rep_name in ([args.rep] if args.rep else list(REPRESENTATIONS)):
                seeds = [s for s in range(args.seeds) if weight_exists(algo, rep_name, s, args.weights_dir)]
                if not seeds:
                    skipped.append(f"  {DISPLAY[algo] + ' × ' + rep_name:<36} no weights found")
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
        ordered = sorted(tasks, key=lambda t: -_cost(t))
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
    print(f"Every policy plays {args.seeds} x {args.episodes} games on the same environment seeds "
          f"({EVAL_SEED_OFFSET}..{EVAL_SEED_OFFSET + args.seeds - 1}); food positions diverge "
          f"once policies act differently.")
    print("Values: mean ± sample std across seeds of the per-seed mean score, then per-seed means.\n")
    print("Baselines")
    for i, (label, row_tasks) in enumerate(rows):
        if i == n_baselines:
            print("\nSaved agents")
        report(label, [results[t] for t in row_tasks])
    if skipped:
        print("\n".join(skipped))

    if args.save:
        out = {"episodes": args.episodes, "epsilon": args.epsilon,
               "eval_env_seed_offset": EVAL_SEED_OFFSET, "policies": {}}
        for label, row_tasks in rows:
            kind, rep_name, _ = row_tasks[0]
            key = kind if rep_name is None else f"{kind}/{rep_name}"
            out["policies"][key] = {
                "label": label,
                "seeds": [t[2] for t in row_tasks],
                "per_seed": [results[t][0] for t in row_tasks],
            }
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        with open(args.save, "w") as f:
            json.dump(out, f, indent=1)
        print(f"\nPer-seed scores written to {args.save}")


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
    print(f"  {label:<36} {np.mean(seed_means):6.2f} ± {sd:5.2f}  max {best:3d}  "
          f"per-seed [{per_seed}]  [{fmt_causes(causes)}]")

if __name__ == "__main__":
    main()
