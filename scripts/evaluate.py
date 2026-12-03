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
"""

import argparse
import contextlib
import io
import os
import sys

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baselines and saved agents")
    parser.add_argument("--episodes", type=int, default=100, help="Episodes per agent/seed")
    parser.add_argument("--epsilon", type=float, default=0.0, help="Exploration during evaluation")
    parser.add_argument("--seeds", type=int, default=5, help="Number of saved seeds to evaluate")
    parser.add_argument("--algo", choices=ALGOS, default=None)
    parser.add_argument("--rep", choices=list(REPRESENTATIONS), default=None)
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--weights-dir", type=str, default=WEIGHTS_DIR,
                        help="Directory of saved weights (default: <repo>/weights)")
    args = parser.parse_args()

    limit = GRID_SIZE ** 2 * MAX_STEPS_FACTOR
    print(f"Grid {GRID_SIZE}x{GRID_SIZE}, step limit {limit}, "
          f"{args.episodes} episodes, epsilon={args.epsilon}\n")

    print("Baselines (env seed 0)")
    for label, agent in [("Random", RandomAgent(seed=0)), ("Greedy heuristic", GreedyHeuristicAgent())]:
        r = evaluate_agent(agent, make_env(0), n_episodes=args.episodes)
        print(f"  {label:<18} {r['mean_score']:6.2f} ± {r['std_score']:5.2f}  max {r['max_score']:3d}  "
              f"steps {r['mean_steps']:6.1f}  [{fmt_causes(r['causes'])}]")
    if args.baselines_only:
        return

    algos = [args.algo] if args.algo else ALGOS
    reps = [args.rep] if args.rep else list(REPRESENTATIONS)
    print("\nSaved agents: mean ± sample std across seeds of per-seed mean score")
    for algo in algos:
        if algo == "dqn" and not HAS_TORCH:
            print(f"  {DISPLAY[algo]}: skipped (PyTorch not installed)")
            continue
        for rep_name in reps:
            seed_means, best, causes = [], 0, {}
            for seed in range(args.seeds):
                if not weight_exists(algo, rep_name, seed, args.weights_dir):
                    continue
                agent = load_agent(algo, rep_name, seed, args.epsilon, args.weights_dir)
                # Fixed evaluation seeds, distinct from the training env seeds (seed + 1000)
                r = evaluate_agent(agent, make_env(10_000 + seed), n_episodes=args.episodes)
                seed_means.append(r["mean_score"])
                best = max(best, r["max_score"])
                for c, n in r["causes"].items():
                    causes[c] = causes.get(c, 0) + n
            if not seed_means:
                print(f"  {DISPLAY[algo]:<12} × {rep_name:<9} no weights found")
                continue
            sd = np.std(seed_means, ddof=1) if len(seed_means) > 1 else 0.0
            print(f"  {DISPLAY[algo]:<12} × {rep_name:<9} {np.mean(seed_means):6.2f} ± {sd:5.2f}  "
                  f"max {best:3d}  seeds {len(seed_means)}  [{fmt_causes(causes)}]")


if __name__ == "__main__":
    main()
