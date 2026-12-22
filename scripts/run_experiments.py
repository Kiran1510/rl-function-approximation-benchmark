"""
Experiment runner: trains every algorithm x representation pair over several seeds.

Shared setup:
    - 20x20 grid, episodes capped at 1,200 steps (max_steps_factor=3)
    - The plain environment reward for every agent (+10 food, -10 death,
      -0.1 per step); no reward shaping
    - 20,000 episodes per seed, epsilon decayed linearly over the first 80%

Learners (--algo): linear (linear SARSA, plain SGD), linear_adam (linear SARSA
with Adam and a Huber loss, like the neural agents), tile_joint (tile coding,
tilings over all dimensions jointly: 8 on compact, 4 on local and extended),
tile_subset (tile coding over structured subsets of dimensions), nsarsa
(online neural SARSA), dqn (Double DQN).
Representations (--rep): compact, local and extended, each in the absolute
frame and in the heading frame (*_relative).

The protocol has three steps:

    1. Sweep:  --stage sweep    trains every configuration once per value in
                                its step-size grid (alpha_grid: ALPHA_GRID plus
                                ALPHA_EXTENSIONS) on separate
                                sweep seeds (100, 101, ...); outputs go to
                                results/sweep and weights/sweep.
    2. Select: --select         plays each sweep seed's final weights greedily
                                for 100 games (env seed 20000 + seed, used by
                                no other stage), picks per configuration the
                                step size with the best mean greedy score (the
                                primary metric of the final comparison), and
                                writes results/tuned_alphas.json.
    3. Final:  --stage final    (default) trains every configuration with its
                                tuned step size on seeds 0..N-1.

Usage (from anywhere; outputs go to <repo>/results and <repo>/weights):
    python scripts/run_experiments.py --stage sweep --parallel --resume --detach
    python scripts/run_experiments.py --select
    python scripts/run_experiments.py --parallel --resume --detach     # final runs
    python scripts/run_experiments.py --algo dqn --rep compact --alpha 0.001  # one config
    python scripts/run_experiments.py --quick --default-alpha          # 2k eps, 2 seeds
        --detach starts the run in the background in its own process session
        (survives closing the terminal), keeps macOS awake, and logs to
        <results-dir>/run.log; watch it with scripts/progress.py --watch

With --jobs/--parallel, every (configuration, seed) pair is an independent
task in one shared process pool, so several configurations run at once and
all cores stay busy. Each worker is limited to one BLAS/PyTorch thread so the
workers don't compete for cores.

Interruptions: every seed is saved the moment it finishes (its weights, then
results/seeds/<algo>__<rep>_seed<N>.json.gz, both written atomically), and a
configuration's combined results file is written once all its seeds are in.
With --resume, finished configurations are skipped and finished seeds of
unfinished configurations are reused, so an interruption only loses the seeds
that were mid-training. Seed files are reused only if their configuration
matches the current one.
"""

import argparse
import contextlib
import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from snake_rl.env.snake_env import SnakeEnv
from snake_rl.representations.features import (
    CompactRepresentation, CompactRelativeRepresentation,
    LocalNeighborhoodRepresentation, LocalRelativeRepresentation,
    ExtendedRepresentation, ExtendedRelativeRepresentation,
)
from snake_rl.agents.linear_sarsa import LinearSarsaAgent
from snake_rl.agents.tile_sarsa import TileCodingSarsaAgent
from snake_rl.agents.train import train_sarsa
from snake_rl.utils.experiment import (
    ExperimentConfig, ExperimentResult, RunLogger, save_results, load_results,
)
from snake_rl.utils.save_load import save_agent

try:
    from snake_rl.agents.double_dqn import DoubleDQNAgent
    from snake_rl.agents.neural_sarsa import NeuralSarsaAgent
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("WARNING: PyTorch not installed. DQN and neural SARSA experiments will be skipped.")


# ============================================================
# Configuration
# ============================================================

RESULTS_DIR = os.path.join(ROOT, "results")
WEIGHTS_DIR = os.path.join(ROOT, "weights")
SWEEP_RESULTS_DIR = os.path.join(RESULTS_DIR, "sweep")
SWEEP_WEIGHTS_DIR = os.path.join(WEIGHTS_DIR, "sweep")
TUNED_PATH = os.path.join(RESULTS_DIR, "tuned_alphas.json")
GRID_SIZE = 20
MAX_STEPS_FACTOR = 3   # 3 × 400 = 1,200 steps max
SWEEP_SEED_OFFSET = 100   # sweep seeds 100, 101, ... never overlap the final seeds 0..N-1

REPRESENTATIONS = {
    "compact":           CompactRepresentation,
    "compact_relative":  CompactRelativeRepresentation,
    "local":             LocalNeighborhoodRepresentation,
    "local_relative":    LocalRelativeRepresentation,
    "extended":          ExtendedRepresentation,
    "extended_relative": ExtendedRelativeRepresentation,
}

# CLI key -> algorithm identifier used in result files, weight files and plots
ALGO_IDS = {
    "linear":      "linear_sarsa",
    "linear_adam": "linear_sarsa_adam",
    "tile_joint":  "tile_joint_sarsa",
    "tile_subset": "tile_subset_sarsa",
    "nsarsa":      "neural_sarsa",
    "dqn":         "double_dqn",
}
TORCH_ALGOS = ("nsarsa", "dqn")
LINEAR_ALGOS = ("linear", "linear_adam")


def _small(rep: str) -> bool:
    return rep.startswith("compact")


ALGO_CONFIGS = {
    "linear": {
        "alpha": 0.01,
        "algo_params": {"optimizer": "sgd"},
    },
    "linear_adam": {
        "alpha": 0.001,
        "algo_params": {"optimizer": "adam"},
    },
    "tile_joint": {
        # The original tile coder, kept as its own condition: tilings over all
        # dimensions jointly, with uniform offsets and sampled normalization.
        "alpha": 0.05,
        "algo_params": {
            "coder": "joint",
            "n_tilings_small": 8,    # compact reps
            "n_tilings_large": 4,    # local/extended reps (the joint coder is slow there)
            "n_tiles_per_dim": 4,
            "max_size": 262_144,
        },
    },
    "tile_subset": {
        # Structured subsets (tile_sarsa.structured_subsets): every pair of
        # non-window features, the heading with each window cell, and 64
        # random triples of window cells. 55 / 167 / 414 tilings on the
        # compact / local / extended representations.
        "alpha": 0.1,
        "algo_params": {
            "coder": "subset",
            "subsets": "structured",
            "n_tiles_per_dim": 4,
            "max_size": 262_144,
        },
    },
    "nsarsa": {
        "alpha": 0.0003,
        "algo_params": {
            "hidden_dims": (256, 128),
        },
    },
    "dqn": {
        "alpha": 0.001,
        "algo_params": {
            "hidden_dims": (256, 128),
            "buffer_capacity": 50_000,
            "batch_size": 64,
            "target_update_freq": 100,
        },
    },
}

# Step sizes tried in the sweep (the tile-coding alpha is divided by the
# number of tilings inside the agent, as usual)
ALPHA_GRID = {
    "linear":      [0.0003, 0.001, 0.003, 0.01, 0.03],
    "linear_adam": [0.0001, 0.0003, 0.001, 0.003, 0.01],
    "tile_joint":  [0.01, 0.03, 0.1, 0.3],
    "tile_subset": [0.01, 0.03, 0.1, 0.3],
    "nsarsa":      [0.0001, 0.0003, 0.001],
    "dqn":         [0.0001, 0.0003, 0.001],
}

# Deviation 1 (PROTOCOL.md, 2026-12-04, decided after the first selection and
# before the final runs): where the selected step size was at an edge of its
# grid and beat the adjacent grid value by more than 2 points of greedy score,
# one more value past that edge (next value in the 1-3 sequence) is swept on
# the same sweep seeds and included in the selection. One step only.
ALPHA_EXTENSIONS = {
    "linear":      {"compact": 0.0001},
    "linear_adam": {"compact_relative": 0.03, "local_relative": 0.00003, "extended": 0.00003},
    "tile_joint":  {"compact_relative": 0.003},
    "tile_subset": {"compact_relative": 0.003, "local": 1.0, "local_relative": 1.0},
    "nsarsa":      {"compact": 0.003, "compact_relative": 0.003, "local": 0.00003,
                    "extended": 0.00003, "extended_relative": 0.00003},
    "dqn":         {"compact": 0.00003, "compact_relative": 0.003, "local": 0.00003,
                    "local_relative": 0.00003, "extended": 0.00003, "extended_relative": 0.00003},
}


def alpha_grid(algo: str, rep: str) -> list:
    """Step sizes swept for one configuration: ALPHA_GRID plus any extension."""
    extra = ALPHA_EXTENSIONS.get(algo, {}).get(rep)
    return sorted(ALPHA_GRID[algo] + ([extra] if extra is not None else []))


def make_env(seed: int) -> SnakeEnv:
    """Training environment, identical for every algorithm (no reward shaping)."""
    return SnakeEnv(
        grid_size=GRID_SIZE,
        max_steps_factor=MAX_STEPS_FACTOR,
        seed=seed,
    )


def make_config(algo: str, rep: str, n_episodes: int, n_seeds: int,
                alpha: float) -> ExperimentConfig:
    ac = ALGO_CONFIGS[algo]
    params = dict(ac["algo_params"])
    if "n_tilings_small" in params:   # resolve the tiling count for this representation
        small, large = params.pop("n_tilings_small"), params.pop("n_tilings_large")
        params["n_tilings"] = small if _small(rep) else large
    return ExperimentConfig(
        algorithm=ALGO_IDS[algo],
        representation=rep,
        n_episodes=n_episodes,
        n_seeds=n_seeds,
        grid_size=GRID_SIZE,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay_fraction=0.8,
        alpha=alpha,
        algo_params=params,
    )


def make_agent(algo: str, rep_instance, config: ExperimentConfig, seed: int, env):
    p = config.algo_params
    if algo in ("linear", "linear_adam"):
        return LinearSarsaAgent(
            representation=rep_instance,
            alpha=config.alpha, gamma=config.gamma, seed=seed,
            optimizer=p.get("optimizer", "sgd"),
        )
    elif algo in ("tile_joint", "tile_subset"):
        agent = TileCodingSarsaAgent(
            base_representation=rep_instance,
            coder=p["coder"],
            subsets=p.get("subsets"),
            n_tilings=p.get("n_tilings", 8),
            n_tiles_per_dim=p.get("n_tiles_per_dim", 4),
            subset_size=p.get("subset_size", 4),
            max_size=p.get("max_size", 262_144),
            alpha=config.alpha, gamma=config.gamma, seed=seed,
        )
        agent.initialize(env)   # sampled normalization (joint coder); no-op for subset
        return agent
    elif algo == "nsarsa":
        if not HAS_TORCH:
            raise ImportError("PyTorch required for the neural SARSA agent")
        return NeuralSarsaAgent(
            representation=rep_instance,
            hidden_dims=tuple(p.get("hidden_dims", (256, 128))),
            alpha=config.alpha, gamma=config.gamma, seed=seed,
        )
    elif algo == "dqn":
        if not HAS_TORCH:
            raise ImportError("PyTorch required for DQN agent")
        return DoubleDQNAgent(
            representation=rep_instance,
            hidden_dims=tuple(p.get("hidden_dims", (256, 128))),
            alpha=config.alpha,
            gamma=config.gamma,
            buffer_capacity=p.get("buffer_capacity", 50_000),
            batch_size=p.get("batch_size", 64),
            target_update_freq=p.get("target_update_freq", 100),
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo}")


def alpha_tag(alpha: float) -> str:
    return f"a{alpha:g}"


def run_name(algo: str, rep: str, alpha: float = None) -> str:
    """<algo_id>__<rep>, plus __a<alpha> for sweep runs."""
    base = f"{ALGO_IDS[algo]}__{rep}"
    return base if alpha is None else f"{base}__{alpha_tag(alpha)}"


def weight_name(algo: str, rep: str, seed: int, alpha: float = None) -> str:
    return f"{run_name(algo, rep, alpha)}_seed{seed}"


def result_path(algo: str, rep: str, results_dir: str = RESULTS_DIR, alpha: float = None) -> str:
    return os.path.join(results_dir, f"{run_name(algo, rep, alpha)}.json.gz")


def seed_result_path(algo: str, rep: str, seed: int, results_dir: str = RESULTS_DIR,
                     alpha: float = None) -> str:
    return os.path.join(results_dir, "seeds", f"{weight_name(algo, rep, seed, alpha)}.json.gz")


def _weights_exist(algo: str, rep: str, seed: int, weights_dir: str, alpha: float = None) -> bool:
    ext = ".pt" if algo in TORCH_ALGOS else ".npz"
    return os.path.exists(os.path.join(weights_dir, weight_name(algo, rep, seed, alpha) + ext))


def _save_seed(job: tuple, seed: int, config: ExperimentConfig,
               logger: RunLogger, results_dir: str) -> None:
    """Write one finished seed atomically (temp file + rename), so a kill
    mid-write never leaves a truncated file that --resume would trust."""
    algo, rep, _, tag = job
    path = seed_result_path(algo, rep, seed, results_dir, tag)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump({"config": config.to_dict(), "seed": seed, "run": logger.to_dict()},
                  f, separators=(",", ":"))
    os.replace(tmp, path)


def _load_seed(job: tuple, seed: int, config: ExperimentConfig,
               results_dir: str, weights_dir: str):
    """Return the saved RunLogger for a finished seed, or None if it must be (re)trained."""
    algo, rep, _, tag = job
    path = seed_result_path(algo, rep, seed, results_dir, tag)
    if not (os.path.exists(path) and _weights_exist(algo, rep, seed, weights_dir, tag)):
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    # JSON turns tuples into lists; compare both sides through a JSON round trip
    if json.loads(json.dumps(config.to_dict())) != data.get("config"):
        return None
    return RunLogger.from_dict(data["run"])


# Rough relative cost per seed, used only to start the slowest tasks first
def _task_cost(algo: str, rep: str) -> int:
    if algo in TORCH_ALGOS:
        return 6
    if algo == "tile_joint" and not _small(rep):
        return 4
    return 1


# ============================================================
# Worker  (must be module-level for macOS spawn)
# ============================================================

def _limit_threads() -> None:
    """One BLAS/PyTorch thread per process, so parallel workers don't oversubscribe."""
    if HAS_TORCH:
        import torch
        torch.set_num_threads(1)


def _train_one(job: tuple, config: ExperimentConfig, seed: int,
               progress_every: int = 0, weights_dir: str = WEIGHTS_DIR,
               results_dir: str = RESULTS_DIR) -> RunLogger:
    """Train one seed, save its weights and per-seed results, and return its logger."""
    algo, rep_name, _, tag = job
    env = make_env(seed + 1000)   # env seed offset so env seed != agent seed
    agent = make_agent(algo, REPRESENTATIONS[rep_name](), config, seed, env)

    label = weight_name(algo, rep_name, seed, tag)
    start = time.time()

    def _progress(episode, score, logger):
        if progress_every and (episode + 1) % progress_every == 0:
            recent = logger.scores[-progress_every:]
            print(f"  [{label}] episode {episode + 1:>6d}/{config.n_episodes} | "
                  f"avg score {np.mean(recent):6.2f} | eps {agent.epsilon:.3f} | "
                  f"{(time.time() - start) / 60:5.1f} min", flush=True)

    logger = train_sarsa(agent, env, config, print_every=0, callback=_progress)

    # Weights first, then the seed file: a seed file therefore implies complete weights
    os.makedirs(weights_dir, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        save_agent(agent, label, weights_dir)
    _save_seed(job, seed, config, logger, results_dir)
    return logger


def _seed_worker(args: tuple) -> tuple:
    """Train one seed in a subprocess. Returns (job, seed, logger_dict, seconds)."""
    job, config_dict, seed, progress_every, weights_dir, results_dir = args
    _limit_threads()
    config = ExperimentConfig.from_dict(config_dict)
    start = time.time()
    logger = _train_one(job, config, seed, progress_every, weights_dir, results_dir)
    return job, seed, logger.to_dict(), time.time() - start


# ============================================================
# Experiment execution
# ============================================================

def job_name(job: tuple) -> str:
    algo, rep, _, tag = job
    return run_name(algo, rep, tag)


def _finish_config(job: tuple, config: ExperimentConfig,
                   loggers: dict[int, RunLogger], results_dir: str) -> ExperimentResult:
    """Assemble seeds in seed order, save the result file and print a summary."""
    algo, rep, _, tag = job
    result = ExperimentResult(config)
    for seed in sorted(loggers):
        result.add_run(loggers[seed], seed)
    with contextlib.redirect_stdout(io.StringIO()):
        save_results(result, result_path(algo, rep, results_dir, tag))
    perf = result.final_performance()
    print(f"  >> {job_name(job)}: {perf['mean_score']:.2f} ± {perf['std_score']:.2f} "
          f"(per seed: {[round(m, 2) for m in perf['per_seed_means']]})", flush=True)
    return result


def _reuse_finished_seeds(job: tuple, config: ExperimentConfig, seeds: list[int],
                          results_dir: str, weights_dir: str) -> dict[int, RunLogger]:
    loggers = {}
    for seed in seeds:
        logger = _load_seed(job, seed, config, results_dir, weights_dir)
        if logger is not None:
            loggers[seed] = logger
    if loggers:
        print(f"  RESUMING {job_name(job)}: reusing finished seeds {sorted(loggers)}",
              flush=True)
    return loggers


def run_sequential(jobs: list[tuple], n_episodes: int, seeds: list[int],
                   results_dir: str, weights_dir: str, resume: bool = False) -> dict:
    results = {}
    for i, job in enumerate(jobs, 1):
        algo, rep, alpha, _ = job
        config = make_config(algo, rep, n_episodes, len(seeds), alpha)
        print(f"\n[{i}/{len(jobs)}] {job_name(job)}", flush=True)
        loggers = (_reuse_finished_seeds(job, config, seeds, results_dir, weights_dir)
                   if resume else {})
        for seed in seeds:
            if seed in loggers:
                continue
            start = time.time()
            loggers[seed] = _train_one(job, config, seed,
                                       progress_every=max(n_episodes // 10, 100),
                                       weights_dir=weights_dir, results_dir=results_dir)
            s = loggers[seed].summary()
            print(f"  seed={seed} done in {time.time() - start:.0f}s | "
                  f"final(last 100)={s['mean_score_final']:.2f} | max={s['max_score']}", flush=True)
        results[job] = _finish_config(job, config, loggers, results_dir)
    return results


def run_parallel(jobs: list[tuple], n_episodes: int, seeds: list[int], n_workers: int,
                 results_dir: str, weights_dir: str, resume: bool = False) -> dict:
    # Inherited by the spawned workers: keep NumPy/BLAS single-threaded too
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")

    configs = {job: make_config(job[0], job[1], n_episodes, len(seeds), job[2]) for job in jobs}
    progress_every = max(n_episodes // 10, 100)

    results, failures = {}, []
    pending = {}
    for job in jobs:
        pending[job] = (_reuse_finished_seeds(job, configs[job], seeds, results_dir, weights_dir)
                        if resume else {})
        if len(pending[job]) == len(seeds):   # every seed already finished
            results[job] = _finish_config(job, configs[job], pending.pop(job), results_dir)

    tasks = [
        (job, configs[job].to_dict(), seed, progress_every, weights_dir, results_dir)
        for job in pending
        for seed in seeds
        if seed not in pending[job]
    ]
    tasks.sort(key=lambda t: -_task_cost(t[0][0], t[0][1]))   # slowest first

    print(f"\n  {len(tasks)} tasks ({len(pending)} configs × up to {len(seeds)} seeds) "
          f"on {n_workers} worker processes", flush=True)

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_seed_worker, t): t for t in tasks}
        for n_done, future in enumerate(as_completed(futures), 1):
            job, seed = futures[future][0], futures[future][2]
            name = weight_name(job[0], job[1], seed, job[3])
            try:
                _, _, logger_dict, seconds = future.result()
            except Exception as e:  # keep the other runs going
                failures.append((name, repr(e)))
                print(f"  FAILED {name}: {e!r}", flush=True)
                continue
            logger = RunLogger.from_dict(logger_dict)
            s = logger.summary()
            print(f"  [{n_done}/{len(tasks)}] {name} done in "
                  f"{seconds / 60:.1f} min | final(last 100)={s['mean_score_final']:.2f} | "
                  f"max={s['max_score']}", flush=True)
            pending[job][seed] = logger
            if len(pending[job]) == len(seeds):
                results[job] = _finish_config(job, configs[job], pending.pop(job), results_dir)

    for name, err in failures:
        print(f"  FAILED: {name}: {err}")
    for job, done in pending.items():
        if done:
            print(f"  INCOMPLETE: {job_name(job)} — {len(done)}/{len(seeds)} seeds "
                  f"finished (saved per seed; rerun with --resume to finish)")
    return results


def load_tuned_alphas(path: str = TUNED_PATH) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def build_jobs(algos: list[str], reps: list[str], stage: str, alpha: float = None,
               default_alpha: bool = False, tuned_path: str = TUNED_PATH) -> list[tuple]:
    """Jobs are (algo, rep, alpha, tag); tag is the alpha for sweep runs, else None.

    Final-stage alphas come from --alpha, else the tuned file, else (with
    default_alpha) ALGO_CONFIGS; a missing tuned value is an error.
    """
    jobs = []
    tuned = load_tuned_alphas(tuned_path)
    for algo in algos:
        for rep in reps:
            if stage == "sweep":
                grid = [alpha] if alpha is not None else alpha_grid(algo, rep)
                jobs += [(algo, rep, a, a) for a in grid]
            else:
                if alpha is not None:
                    a = alpha
                elif rep in tuned.get(algo, {}):
                    a = tuned[algo][rep]
                elif default_alpha:
                    a = ALGO_CONFIGS[algo]["alpha"]
                else:
                    raise SystemExit(
                        f"No tuned step size for {algo} × {rep} in {tuned_path}. Run "
                        f"--stage sweep and --select first, or pass --alpha or --default-alpha.")
                jobs.append((algo, rep, a, None))
    return jobs


SELECT_EVAL_OFFSET = 20_000   # selection games: env seed 20000 + sweep seed
SELECT_EPISODES = 100


def _select_eval_worker(args: tuple) -> tuple:
    """Greedy score of one sweep seed's final weights (runs in a subprocess)."""
    algo, rep, alpha, seed, weights_dir, episodes = args
    _limit_threads()
    from evaluate import load_agent            # lazy: evaluate imports this module
    from snake_rl.agents.baselines import evaluate_agent
    agent = load_agent(algo, rep, seed, 0.0, weights_dir, alpha=alpha)
    r = evaluate_agent(agent, make_env(SELECT_EVAL_OFFSET + seed), n_episodes=episodes)
    return args, r["mean_score"]


def select_alphas(results_dir: str = SWEEP_RESULTS_DIR, out_path: str = TUNED_PATH,
                  weights_dir: str = SWEEP_WEIGHTS_DIR, jobs: int = None,
                  episodes: int = SELECT_EPISODES, last_n: int = 1000) -> dict:
    """Pick, per (algo, rep), the sweep step size whose final weights have the
    best mean greedy score, and save the choices with every score.

    Each sweep seed's final weights play `episodes` greedy games on env seed
    SELECT_EVAL_OFFSET + seed: games used by neither training nor the final
    evaluation (env seeds 10000+). This is the primary metric of the final
    comparison, so the sweep does not select on a different criterion. The
    mean training score over the last `last_n` episodes is recorded too.
    """
    found = []   # (algo, rep, alpha, result)
    for algo in ALGO_IDS:
        for rep in REPRESENTATIONS:
            for a in alpha_grid(algo, rep):
                fp = result_path(algo, rep, results_dir, a)
                if os.path.exists(fp):
                    found.append((algo, rep, a, load_results(fp)))
    if not found:
        raise SystemExit(f"No sweep results found in {results_dir}")

    tasks = [(algo, rep, a, seed, weights_dir, episodes)
             for algo, rep, a, res in found for seed in res.seeds
             if _weights_exist(algo, rep, seed, weights_dir, a)]
    n_workers = max(1, min(jobs or os.cpu_count() or 1, len(tasks)))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")
    print(f"Evaluating {len(tasks)} sweep weights greedily ({episodes} games each) "
          f"on {n_workers} workers...", flush=True)
    greedy = {}
    if n_workers == 1:
        outs = [_select_eval_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            outs = list(pool.map(_select_eval_worker, tasks))
    for (algo, rep, a, seed, _, _), score in outs:
        greedy.setdefault((algo, rep, a), []).append(score)

    scores, train = {}, {}
    for algo, rep, a, res in found:
        if (algo, rep, a) not in greedy:
            continue
        scores.setdefault(algo, {}).setdefault(rep, {})[a] = float(np.mean(greedy[(algo, rep, a)]))
        train.setdefault(algo, {}).setdefault(rep, {})[a] = res.final_performance(last_n)["mean_score"]

    # Highest mean greedy score; ties go to the smaller step size
    tuned = {algo: {rep: max(by_a, key=lambda a: (by_a[a], -a)) for rep, by_a in reps.items()}
             for algo, reps in scores.items()}
    fmt = lambda d: {algo: {rep: {f"{a:g}": round(v, 3) for a, v in by_a.items()}
                            for rep, by_a in reps.items()} for algo, reps in d.items()}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"_selection": (f"best mean greedy score of the final weights over "
                                  f"{episodes} games per sweep seed (env seed "
                                  f"{SELECT_EVAL_OFFSET} + seed), averaged over sweep seeds"),
                   **tuned,
                   "_greedy_scores": fmt(scores),
                   "_training_scores_last_1000": fmt(train)},
                  f, indent=2)

    print(f"Selected step sizes (written to {out_path}); greedy score per step size, * = chosen:")
    for algo, reps in scores.items():
        for rep, by_a in reps.items():
            row = "  ".join(f"{a:g}:{v:6.2f}" + ("*" if a == tuned[algo][rep] else " ")
                            for a, v in sorted(by_a.items()))
            missing = [a for a in alpha_grid(algo, rep) if a not in by_a]
            note = f"   (missing {missing})" if missing else ""
            print(f"  {ALGO_IDS[algo]:<18} {rep:<18} {row}{note}")
    return tuned


def run_all(
    algos: list[str],
    reps: list[str],
    n_episodes: int,
    n_seeds: int,
    resume: bool = False,
    jobs: int = 1,
    results_dir: str = RESULTS_DIR,
    weights_dir: str = WEIGHTS_DIR,
    stage: str = "final",
    alpha: float = None,
    default_alpha: bool = False,
    tuned_path: str = TUNED_PATH,
) -> None:
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(weights_dir, exist_ok=True)
    overall_start = time.time()

    seed_offset = SWEEP_SEED_OFFSET if stage == "sweep" else 0
    seeds = list(range(seed_offset, seed_offset + n_seeds))
    algos = [a for a in algos if HAS_TORCH or a not in TORCH_ALGOS]
    job_list = build_jobs(algos, reps, stage, alpha, default_alpha, tuned_path)

    print("=" * 70)
    print(f"SNAKE RL EXPERIMENTS — stage: {stage}")
    print(f"  max_steps_factor : {MAX_STEPS_FACTOR}  ({GRID_SIZE**2 * MAX_STEPS_FACTOR} steps max)")
    print(f"  reward shaping   : none")
    print(f"  episodes         : {n_episodes}  |  seeds: {seeds[0]}..{seeds[-1]}  |  jobs: {jobs}")
    print(f"  configurations   : {len(job_list)}  ({len(algos)} learners × {len(reps)} representations"
          + (", × step-size grid)" if stage == "sweep" else ")"))
    print("=" * 70, flush=True)

    all_results, todo = {}, []
    for job in job_list:
        fp = result_path(job[0], job[1], results_dir, job[3])
        if resume and os.path.exists(fp):
            existing = load_results(fp)
            if (existing.config.alpha == job[2]
                    and existing.config.n_episodes == n_episodes
                    and sorted(existing.seeds) == seeds):
                print(f"SKIPPING {job_name(job)} (results exist)")
                all_results[job] = existing
                continue
        todo.append(job)

    if jobs > 1:
        all_results.update(run_parallel(todo, n_episodes, seeds, jobs,
                                        results_dir, weights_dir, resume))
    else:
        all_results.update(run_sequential(todo, n_episodes, seeds,
                                          results_dir, weights_dir, resume))

    total_time = time.time() - overall_start

    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)
    print(f"Total time: {total_time / 60:.1f} minutes\n")
    print(f"{'Configuration':<44} {'Mean Score':>10} {'± Std':>7} {'Max':>5}")
    print("-" * 70)
    for job in job_list:
        if job in all_results:
            perf = all_results[job].final_performance()
            max_s = max(max(lg.scores) for lg in all_results[job].run_loggers)
            print(f"{job_name(job):<44} {perf['mean_score']:>10.2f} {perf['std_score']:>7.2f} {max_s:>5d}")

    print(f"\nResults saved to: {os.path.abspath(results_dir)}/")
    print(f"Weights saved to: {os.path.abspath(weights_dir)}/")


# ============================================================
# CLI
# ============================================================

def _detach(results_dir: str) -> None:
    """Relaunch this command in the background, in a new process session.

    A new session has no controlling terminal and its own process group, so
    closing the terminal, logging out of the shell or killing the launching
    process group does not stop the run. On macOS the run is wrapped in
    `caffeinate -i` so the machine does not idle-sleep. Output goes to
    <results_dir>/run.log; an existing log is renamed with its timestamp.
    """
    os.makedirs(results_dir, exist_ok=True)
    log_path = os.path.join(results_dir, "run.log")
    if os.path.exists(log_path):
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(os.path.getmtime(log_path)))
        os.replace(log_path, os.path.join(results_dir, f"run.{stamp}.log"))

    cmd = [sys.executable, "-u", os.path.abspath(__file__)] + [
        a for a in sys.argv[1:] if a != "--detach"
    ]
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        cmd = ["caffeinate", "-i"] + cmd
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True,
                                cwd=ROOT)
    progress = os.path.join(os.path.dirname(os.path.abspath(__file__)), "progress.py")
    print(f"Started in the background (pid {proc.pid}).")
    print(f"  log:      {log_path}")
    print(f"  progress: python3 {progress} --watch")
    print(f"  stop:     kill -- -{proc.pid}   (stops the whole run; finished seeds are kept, restart with --resume)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Snake RL Experiments")
    parser.add_argument("--algo", type=str, default=None, choices=list(ALGO_IDS))
    parser.add_argument("--rep", type=str, default=None, choices=list(REPRESENTATIONS))
    parser.add_argument("--stage", choices=("sweep", "final"), default="final",
                        help="sweep: step-size grid on sweep seeds; final: tuned step sizes "
                             "on seeds 0..N-1 (default)")
    parser.add_argument("--select", action="store_true",
                        help="Pick the best step size per configuration from the sweep "
                             "results, write results/tuned_alphas.json, and exit")
    parser.add_argument("--alpha", type=float, default=None,
                        help="Use this step size instead of the tuned one (final) or the grid (sweep)")
    parser.add_argument("--default-alpha", action="store_true",
                        help="Final stage: fall back to the defaults in ALGO_CONFIGS when "
                             "no tuned step size exists")
    parser.add_argument("--episodes", type=int, default=20_000,
                        help="Episodes per seed (default: 20000)")
    parser.add_argument("--seeds", type=int, default=None,
                        help="Number of random seeds (default: 10 final, 2 sweep)")
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: 2000 episodes, 2 seeds")
    parser.add_argument("--resume", action="store_true",
                        help="Skip finished configurations and reuse finished seeds")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Worker processes; every (config, seed) pair is one task (default: 1)")
    parser.add_argument("--parallel", action="store_true",
                        help="Shorthand for --jobs <number of CPU cores>")
    parser.add_argument("--results-dir", type=str, default=None,
                        help="Where to write results (default: <repo>/results, or "
                             "<repo>/results/sweep for the sweep)")
    parser.add_argument("--weights-dir", type=str, default=None,
                        help="Where to write weights (default: <repo>/weights, or "
                             "<repo>/weights/sweep for the sweep)")
    parser.add_argument("--select-episodes", type=int, default=SELECT_EPISODES,
                        help=f"Greedy games per sweep seed for --select (default: {SELECT_EPISODES})")
    parser.add_argument("--tuned-path", type=str, default=TUNED_PATH,
                        help="Tuned step sizes written by --select and read by the final "
                             "stage (default: <repo>/results/tuned_alphas.json)")
    parser.add_argument("--detach", action="store_true",
                        help="Run in the background in a new process session (survives "
                             "closing the terminal), logging to <results-dir>/run.log")
    args = parser.parse_args()

    sweep = args.stage == "sweep"
    results_dir = args.results_dir or (SWEEP_RESULTS_DIR if sweep else RESULTS_DIR)
    weights_dir = args.weights_dir or (SWEEP_WEIGHTS_DIR if sweep else WEIGHTS_DIR)

    if args.select:
        select_alphas(args.results_dir or SWEEP_RESULTS_DIR, args.tuned_path,
                      args.weights_dir or SWEEP_WEIGHTS_DIR,
                      jobs=os.cpu_count() if args.parallel else args.jobs,
                      episodes=args.select_episodes)
        return
    if args.detach:
        _detach(results_dir)
        return

    if args.seeds is None:
        args.seeds = 2 if sweep else 10
    if args.quick:
        args.episodes = 2_000
        args.seeds = 2
    if args.parallel:
        args.jobs = max(args.jobs, os.cpu_count() or 1)

    algos = [args.algo] if args.algo else list(ALGO_IDS)
    reps  = [args.rep]  if args.rep  else list(REPRESENTATIONS)

    run_all(algos, reps, args.episodes, args.seeds, resume=args.resume, jobs=args.jobs,
            results_dir=results_dir, weights_dir=weights_dir, stage=args.stage,
            alpha=args.alpha, default_alpha=args.default_alpha, tuned_path=args.tuned_path)

if __name__ == "__main__":
    main()
