"""
Experiment runner.

    1. DoubleDQNAgent — replay buffer (50k), Q-learning target, target network
    2. No reward shaping: every agent is trained on the same environment reward
       (+10 food, -10 death, -0.1 per step), so the comparison is not confounded
       by a denser reward signal for one algorithm
    3. max_steps_factor=3 (1,200 steps max)
    4. Larger tile hash table (262,144)
    5. Epsilon decay over 80% of training
    6. Default 20,000 episodes (DQN needs more steps to converge with replay)

Usage (from anywhere; outputs go to <repo>/results and <repo>/weights):
    python scripts/run_experiments.py                          # all configs, one process
    python scripts/run_experiments.py --jobs 10                # all configs, 10 workers
    python scripts/run_experiments.py --parallel               # one worker per CPU core
    python scripts/run_experiments.py --quick                  # 2k eps, 2 seeds
    python scripts/run_experiments.py --algo dqn --rep compact # single config
    python scripts/run_experiments.py --resume                 # skip configs with saved results
    python scripts/run_experiments.py --parallel --resume --detach
        # recommended for long runs: starts in the background in its own process
        # session (survives closing the terminal), keeps macOS awake, and logs to
        # results/run.log; watch it with scripts/progress.py --watch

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
import gzip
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
    LocalNeighborhoodRepresentation, ExtendedRepresentation,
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
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("WARNING: PyTorch not installed. DQN experiments will be skipped.")


# ============================================================
# Configuration
# ============================================================

RESULTS_DIR = os.path.join(ROOT, "results")
WEIGHTS_DIR = os.path.join(ROOT, "weights")
GRID_SIZE = 20
MAX_STEPS_FACTOR = 3   # 3 × 400 = 1,200 steps max

REPRESENTATIONS = {
    "compact":  CompactRepresentation,
    # Diagnostic: Compact with heading-relative food direction (same 11 dims)
    "compact_relative": CompactRelativeRepresentation,
    "local":    LocalNeighborhoodRepresentation,
    "extended": ExtendedRepresentation,
}

# CLI key -> algorithm identifier used in result files, weight files and plots
ALGO_IDS = {
    "linear": "linear_sarsa",
    "tile":   "tile_sarsa",
    "dqn":    "double_dqn",
}

ALGO_CONFIGS = {
    "linear": {
        "alpha": 0.01,
        "algo_params": {},
    },
    "tile": {
        "alpha": 0.05,
        "algo_params": {
            # 4 tilings for the 109/126-dim reps to save compute (the tile
            # coder loops over every dimension in Python per tiling/action).
            "n_tilings": {"compact": 8, "compact_relative": 8, "local": 4, "extended": 4},
            "n_tiles_per_dim": 4,
            "max_size": 262_144,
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


def make_env(seed: int) -> SnakeEnv:
    """Training environment, identical for every algorithm (no reward shaping)."""
    return SnakeEnv(
        grid_size=GRID_SIZE,
        max_steps_factor=MAX_STEPS_FACTOR,
        seed=seed,
    )


def make_config(algo: str, rep: str, n_episodes: int, n_seeds: int) -> ExperimentConfig:
    ac = ALGO_CONFIGS[algo]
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
        alpha=ac["alpha"],
        algo_params=ac["algo_params"],
    )


def make_agent(algo: str, rep_instance, config: ExperimentConfig, seed: int, env):
    if algo == "linear":
        return LinearSarsaAgent(
            representation=rep_instance,
            alpha=config.alpha, gamma=config.gamma, seed=seed,
        )
    elif algo == "tile":
        p = config.algo_params
        n_tilings_cfg = p.get("n_tilings", 8)
        rep_name = config.representation
        n_tilings = (
            n_tilings_cfg[rep_name]
            if isinstance(n_tilings_cfg, dict)
            else n_tilings_cfg
        )
        agent = TileCodingSarsaAgent(
            base_representation=rep_instance,
            n_tilings=n_tilings,
            n_tiles_per_dim=p.get("n_tiles_per_dim", 4),
            max_size=p.get("max_size", 262_144),
            alpha=config.alpha, gamma=config.gamma, seed=seed,
        )
        agent.initialize(env)
        return agent
    elif algo == "dqn":
        if not HAS_TORCH:
            raise ImportError("PyTorch required for DQN agent")
        p = config.algo_params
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


def run_name(algo: str, rep: str) -> str:
    return f"{ALGO_IDS[algo]}__{rep}"


def weight_name(algo: str, rep: str, seed: int) -> str:
    return f"{run_name(algo, rep)}_seed{seed}"


def result_path(algo: str, rep: str, results_dir: str = RESULTS_DIR) -> str:
    return os.path.join(results_dir, f"{run_name(algo, rep)}.json.gz")


def seed_result_path(algo: str, rep: str, seed: int, results_dir: str = RESULTS_DIR) -> str:
    return os.path.join(results_dir, "seeds", f"{weight_name(algo, rep, seed)}.json.gz")


def _weights_exist(algo: str, rep: str, seed: int, weights_dir: str) -> bool:
    ext = ".pt" if algo == "dqn" else ".npz"
    return os.path.exists(os.path.join(weights_dir, weight_name(algo, rep, seed) + ext))


def _save_seed(algo: str, rep: str, seed: int, config: ExperimentConfig,
               logger: RunLogger, results_dir: str) -> None:
    """Write one finished seed atomically (temp file + rename), so a kill
    mid-write never leaves a truncated file that --resume would trust."""
    path = seed_result_path(algo, rep, seed, results_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump({"config": config.to_dict(), "seed": seed, "run": logger.to_dict()},
                  f, separators=(",", ":"))
    os.replace(tmp, path)


def _load_seed(algo: str, rep: str, seed: int, config: ExperimentConfig,
               results_dir: str, weights_dir: str):
    """Return the saved RunLogger for a finished seed, or None if it must be (re)trained."""
    path = seed_result_path(algo, rep, seed, results_dir)
    if not (os.path.exists(path) and _weights_exist(algo, rep, seed, weights_dir)):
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
    if algo == "dqn":
        return 3
    if algo == "tile" and rep in ("local", "extended"):
        return 3
    return 1


# ============================================================
# Worker  (must be module-level for macOS spawn)
# ============================================================

def _limit_threads() -> None:
    """One BLAS/PyTorch thread per process, so parallel workers don't oversubscribe."""
    if HAS_TORCH:
        import torch
        torch.set_num_threads(1)


def _train_one(algo: str, rep_name: str, config: ExperimentConfig, seed: int,
               progress_every: int = 0, weights_dir: str = WEIGHTS_DIR,
               results_dir: str = RESULTS_DIR) -> RunLogger:
    """Train one seed, save its weights and per-seed results, and return its logger."""
    env = make_env(seed + 1000)   # env seed offset so env seed != agent seed
    agent = make_agent(algo, REPRESENTATIONS[rep_name](), config, seed, env)

    label = f"{weight_name(algo, rep_name, seed)}"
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
    save_agent(agent, weight_name(algo, rep_name, seed), weights_dir)
    _save_seed(algo, rep_name, seed, config, logger, results_dir)
    return logger


def _seed_worker(args: tuple) -> tuple:
    """Train one seed in a subprocess. Returns (algo, rep, seed, logger_dict, seconds)."""
    algo, rep_name, config_dict, seed, progress_every, weights_dir, results_dir = args
    _limit_threads()
    config = ExperimentConfig.from_dict(config_dict)
    start = time.time()
    logger = _train_one(algo, rep_name, config, seed, progress_every, weights_dir, results_dir)
    return algo, rep_name, seed, logger.to_dict(), time.time() - start


# ============================================================
# Experiment execution
# ============================================================

def _finish_config(algo: str, rep: str, config: ExperimentConfig,
                   loggers: dict[int, RunLogger], results_dir: str) -> ExperimentResult:
    """Assemble seeds in seed order, save the result file and print a summary."""
    result = ExperimentResult(config)
    for seed in sorted(loggers):
        result.add_run(loggers[seed], seed)
    save_results(result, result_path(algo, rep, results_dir))
    perf = result.final_performance()
    print(f"  >> {run_name(algo, rep)}: {perf['mean_score']:.2f} ± {perf['std_score']:.2f} "
          f"(per seed: {[round(m, 2) for m in perf['per_seed_means']]})", flush=True)
    return result


def _reuse_finished_seeds(algo: str, rep: str, config: ExperimentConfig, n_seeds: int,
                          results_dir: str, weights_dir: str) -> dict[int, RunLogger]:
    loggers = {}
    for seed in range(n_seeds):
        logger = _load_seed(algo, rep, seed, config, results_dir, weights_dir)
        if logger is not None:
            loggers[seed] = logger
    if loggers:
        print(f"  RESUMING {run_name(algo, rep)}: reusing finished seeds {sorted(loggers)}",
              flush=True)
    return loggers


def run_sequential(configs: list[tuple], n_episodes: int, n_seeds: int,
                   results_dir: str, weights_dir: str, resume: bool = False) -> dict:
    results = {}
    for i, (algo, rep) in enumerate(configs, 1):
        config = make_config(algo, rep, n_episodes, n_seeds)
        print(f"\n[{i}/{len(configs)}] {run_name(algo, rep)}", flush=True)
        loggers = (_reuse_finished_seeds(algo, rep, config, n_seeds, results_dir, weights_dir)
                   if resume else {})
        for seed in range(n_seeds):
            if seed in loggers:
                continue
            start = time.time()
            loggers[seed] = _train_one(algo, rep, config, seed,
                                       progress_every=max(n_episodes // 10, 100),
                                       weights_dir=weights_dir, results_dir=results_dir)
            s = loggers[seed].summary()
            print(f"  seed={seed} done in {time.time() - start:.0f}s | "
                  f"final(last 100)={s['mean_score_final']:.2f} | max={s['max_score']}", flush=True)
        results[(algo, rep)] = _finish_config(algo, rep, config, loggers, results_dir)
    return results


def run_parallel(configs: list[tuple], n_episodes: int, n_seeds: int, jobs: int,
                 results_dir: str, weights_dir: str, resume: bool = False) -> dict:
    # Inherited by the spawned workers: keep NumPy/BLAS single-threaded too
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")

    configs_by_key = {c: make_config(c[0], c[1], n_episodes, n_seeds) for c in configs}
    progress_every = max(n_episodes // 10, 100)

    results, failures = {}, []
    pending = {}
    for (algo, rep) in configs:
        pending[(algo, rep)] = (
            _reuse_finished_seeds(algo, rep, configs_by_key[(algo, rep)], n_seeds,
                                  results_dir, weights_dir)
            if resume else {}
        )
        if len(pending[(algo, rep)]) == n_seeds:   # every seed already finished
            results[(algo, rep)] = _finish_config(
                algo, rep, configs_by_key[(algo, rep)], pending.pop((algo, rep)), results_dir,
            )

    tasks = [
        (algo, rep, configs_by_key[(algo, rep)].to_dict(), seed, progress_every,
         weights_dir, results_dir)
        for (algo, rep) in pending
        for seed in range(n_seeds)
        if seed not in pending[(algo, rep)]
    ]
    tasks.sort(key=lambda t: -_task_cost(t[0], t[1]))   # slowest first

    print(f"\n  {len(tasks)} tasks ({len(pending)} configs × up to {n_seeds} seeds) "
          f"on {jobs} worker processes", flush=True)

    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(_seed_worker, t): t for t in tasks}
        for n_done, future in enumerate(as_completed(futures), 1):
            algo, rep, seed = futures[future][0], futures[future][1], futures[future][3]
            try:
                _, _, _, logger_dict, seconds = future.result()
            except Exception as e:  # keep the other runs going
                failures.append((weight_name(algo, rep, seed), repr(e)))
                print(f"  FAILED {weight_name(algo, rep, seed)}: {e!r}", flush=True)
                continue
            logger = RunLogger.from_dict(logger_dict)
            s = logger.summary()
            print(f"  [{n_done}/{len(tasks)}] {weight_name(algo, rep, seed)} done in "
                  f"{seconds / 60:.1f} min | final(last 100)={s['mean_score_final']:.2f} | "
                  f"max={s['max_score']}", flush=True)
            pending[(algo, rep)][seed] = logger
            if len(pending[(algo, rep)]) == n_seeds:
                results[(algo, rep)] = _finish_config(
                    algo, rep, configs_by_key[(algo, rep)], pending.pop((algo, rep)),
                    results_dir,
                )

    for name, err in failures:
        print(f"  FAILED: {name}: {err}")
    for (algo, rep), done in pending.items():
        if done:
            print(f"  INCOMPLETE: {run_name(algo, rep)} — {len(done)}/{n_seeds} seeds "
                  f"finished (saved per seed; rerun with --resume to finish)")
    return results


def run_all(
    algos: list[str],
    reps: list[str],
    n_episodes: int,
    n_seeds: int,
    resume: bool = False,
    jobs: int = 1,
    results_dir: str = RESULTS_DIR,
    weights_dir: str = WEIGHTS_DIR,
) -> None:
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(weights_dir, exist_ok=True)
    overall_start = time.time()

    print("=" * 70)
    print("SNAKE RL EXPERIMENTS")
    print(f"  max_steps_factor : {MAX_STEPS_FACTOR}  ({GRID_SIZE**2 * MAX_STEPS_FACTOR} steps max)")
    print(f"  reward shaping   : none")
    print(f"  tile hash size   : {ALGO_CONFIGS['tile']['algo_params']['max_size']:,}")
    print(f"  DQN architecture : {ALGO_CONFIGS['dqn']['algo_params']['hidden_dims']}")
    print(f"  replay buffer    : {ALGO_CONFIGS['dqn']['algo_params']['buffer_capacity']:,}")
    print(f"  episodes         : {n_episodes}  |  seeds: {n_seeds}  |  jobs: {jobs}")
    print("=" * 70, flush=True)

    all_results = {}
    configs = []
    for algo in algos:
        if algo == "dqn" and not HAS_TORCH:
            print(f"SKIPPING {algo} (PyTorch not installed)")
            continue
        for rep in reps:
            fp = result_path(algo, rep, results_dir)
            if resume and os.path.exists(fp):
                print(f"SKIPPING {run_name(algo, rep)} (results exist)")
                all_results[(algo, rep)] = load_results(fp)
                continue
            configs.append((algo, rep))

    if jobs > 1:
        all_results.update(run_parallel(configs, n_episodes, n_seeds, jobs,
                                        results_dir, weights_dir, resume))
    else:
        all_results.update(run_sequential(configs, n_episodes, n_seeds,
                                          results_dir, weights_dir, resume))

    total_time = time.time() - overall_start

    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)
    print(f"Total time: {total_time / 60:.1f} minutes\n")
    print(f"{'Configuration':<32} {'Mean Score':>12} {'± Std':>8} {'Max':>6}")
    print("-" * 62)
    for algo in algos:
        for rep in reps:
            key = (algo, rep)
            if key in all_results:
                perf = all_results[key].final_performance()
                max_s = max(max(lg.scores) for lg in all_results[key].run_loggers)
                print(f"{run_name(algo, rep):<32} "
                      f"{perf['mean_score']:>12.2f} {perf['std_score']:>8.2f} {max_s:>6d}")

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
    parser.add_argument("--episodes", type=int, default=20_000,
                        help="Episodes per seed (default: 20000)")
    parser.add_argument("--seeds", type=int, default=5,
                        help="Number of random seeds (default: 5)")
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: 2000 episodes, 2 seeds")
    parser.add_argument("--resume", action="store_true",
                        help="Skip configs with existing results")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Worker processes; every (config, seed) pair is one task (default: 1)")
    parser.add_argument("--parallel", action="store_true",
                        help="Shorthand for --jobs <number of CPU cores>")
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR,
                        help="Where to write results (default: <repo>/results)")
    parser.add_argument("--weights-dir", type=str, default=WEIGHTS_DIR,
                        help="Where to write weights (default: <repo>/weights)")
    parser.add_argument("--detach", action="store_true",
                        help="Run in the background in a new process session (survives "
                             "closing the terminal), logging to <results-dir>/run.log")
    args = parser.parse_args()

    if args.detach:
        _detach(args.results_dir)
        return

    if args.quick:
        args.episodes = 2_000
        args.seeds = 2
    if args.parallel:
        args.jobs = max(args.jobs, os.cpu_count() or 1)

    algos = [args.algo] if args.algo else list(ALGO_IDS)
    reps  = [args.rep]  if args.rep  else list(REPRESENTATIONS)

    run_all(algos, reps, args.episodes, args.seeds, resume=args.resume, jobs=args.jobs,
            results_dir=args.results_dir, weights_dir=args.weights_dir)


if __name__ == "__main__":
    main()
