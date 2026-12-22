"""
Run the final experiments with the vectorized (JAX) implementation.

Trains every learner x representation with its tuned step size
(results/tuned_alphas.json), all 10 seeds of a configuration at once, and
writes the outputs in the reference formats:

    <results-dir>/<algo_id>__<rep>.json.gz      per-episode logs (ExperimentResult,
                                                 with the reference configuration)
    <weights-dir>/<algo_id>__<rep>_seed<N>.*    weights loadable by the reference
                                                 agents (.npz linear/tile, .pt networks)

so scripts/evaluate.py, scripts/compare.py and scripts/generate_plots.py work
on them unchanged, e.g.

    python scripts/run_vec.py --jobs 10                        # everything, 10 configs at a time
    python scripts/run_vec.py --algo dqn --rep extended        # one configuration
    python scripts/evaluate.py --weights-dir weights_vec --save results_vec/evaluation_greedy.json
    python scripts/compare_vec.py                              # JAX vs reference

Needs JAX (see requirements-vec.txt).
"""

import argparse
import contextlib
import io
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

import snake_rl.vec  # noqa: F401  (enables 64-bit integers before any JAX array exists)
import jax

from run_experiments import (
    ALGO_IDS, REPRESENTATIONS, TUNED_PATH, load_tuned_alphas, make_config, result_path,
    weight_name,
)
from snake_rl.utils.experiment import ExperimentResult, RunLogger, get_epsilon, save_results
from snake_rl.vec import learners as L
from snake_rl.vec.env import CAUSE_NAMES
from snake_rl.vec.train import train

RESULTS_DIR = os.path.join(ROOT, "results_vec")
WEIGHTS_DIR = os.path.join(ROOT, "weights_vec")


def build(algo: str, rep: str, alpha: float, config, seeds):
    """(learner, per-seed constants or None, extra info for saving)."""
    dim = REPRESENTATIONS[rep]().state_dim
    p = config.algo_params
    if algo in ("linear", "linear_adam"):
        return L.linear(dim, alpha, optimizer=p["optimizer"])[0], None, {}
    if algo == "tile_subset":
        consts = [L.subset_tile_consts(rep, s, p["max_size"], p["n_tiles_per_dim"]) for s in seeds]
        n_tilings = consts[0]["subsets"].shape[0]
        lrn = L.tile_subset(dim, alpha, n_tilings, max_size=p["max_size"], n_tiles=p["n_tiles_per_dim"])[0]
        return lrn, consts, {"n_tilings": n_tilings, "consts": consts}
    if algo == "tile_joint":
        n_tilings = p["n_tilings"]
        lrn = L.tile_joint(rep, dim, alpha, n_tilings, max_size=p["max_size"], n_tiles=p["n_tiles_per_dim"])[0]
        return lrn, None, {"n_tilings": n_tilings}
    if algo == "nsarsa":
        return L.neural_sarsa(dim, alpha, hidden=tuple(p["hidden_dims"])), None, {}
    if algo == "dqn":
        return L.double_dqn(dim, alpha, hidden=tuple(p["hidden_dims"]),
                            capacity=p["buffer_capacity"], batch_size=p["batch_size"],
                            target_every=p["target_update_freq"]), None, {}
    raise ValueError(algo)


def save_weights(algo, rep, seeds, params, alpha, config, info, weights_dir):
    os.makedirs(weights_dir, exist_ok=True)
    gamma = config.gamma
    for i, seed in enumerate(seeds):
        path = os.path.join(weights_dir, weight_name(algo, rep, seed))
        if algo in ("linear", "linear_adam"):
            np.savez(path + ".npz", w=np.asarray(params["w"][i]).reshape(-1),
                     alpha=alpha, gamma=gamma)
        elif algo == "tile_subset":
            c = info["consts"][i]
            np.savez_compressed(path + ".npz", w=np.asarray(params["w"][i]),
                                alpha=np.array([alpha]), gamma=np.array([gamma]),
                                n_tilings=np.array([info["n_tilings"]]), coder=np.array(["subset"]),
                                feature_min=np.array([]), feature_max=np.array([]),
                                subsets=c["subsets"], subset_size=np.array([c["subsets"].shape[1]]),
                                n_tiles_per_dim=np.array([config.algo_params["n_tiles_per_dim"]]))
        elif algo == "tile_joint":
            np.savez_compressed(path + ".npz", w=np.asarray(params["w"][i]),
                                alpha=np.array([alpha]), gamma=np.array([gamma]),
                                n_tilings=np.array([info["n_tilings"]]), coder=np.array(["joint"]),
                                feature_min=np.asarray(params["fmin"][i]),
                                feature_max=np.asarray(params["fmax"][i]))
        else:   # networks: PyTorch checkpoint in the reference QNetwork layout
            import torch
            sd = {}
            for j, (w, b) in enumerate(params["net"]):
                sd[f"net.{2 * j}.weight"] = torch.tensor(np.asarray(w[i]))
                sd[f"net.{2 * j}.bias"] = torch.tensor(np.asarray(b[i]))
            torch.save({"q_net": sd, "alpha": alpha, "gamma": gamma,
                        "hidden_dims": tuple(config.algo_params["hidden_dims"])}, path + ".pt")


def to_result(carry, config, seeds) -> ExperimentResult:
    result = ExperimentResult(config)
    n = config.n_episodes
    eps = [get_epsilon(e, config) for e in range(n)]
    for i, seed in enumerate(seeds):
        lg = RunLogger()
        lg.scores = [int(x) for x in np.asarray(carry.scores[i])]
        lg.rewards = [float(x) for x in np.asarray(carry.rewards[i])]
        lg.steps = [int(x) for x in np.asarray(carry.steps[i])]
        lg.epsilons = list(eps)
        lg.causes = [CAUSE_NAMES.get(int(c), "unknown") for c in np.asarray(carry.causes[i])]
        lg.wall_times = []
        result.add_run(lg, seed)
    return result


def run_one(algo, rep, alpha, seeds, n_episodes, results_dir, weights_dir, chunk):
    config = make_config(algo, rep, n_episodes, len(seeds), alpha)
    learner, consts, info = build(algo, rep, alpha, config, seeds)
    start, last = time.time(), [0.0]

    def progress(done):
        if time.time() - last[0] > 60:
            last[0] = time.time()
            print(f"    {ALGO_IDS[algo]}__{rep}: episodes {int(done.min())}-{int(done.max())}"
                  f"/{n_episodes}  ({(time.time() - start) / 60:.1f} min)", flush=True)

    carry = train(rep, learner, seeds, n_episodes=n_episodes, chunk=chunk, consts=consts,
                  progress=progress)
    result = to_result(carry, config, seeds)
    with contextlib.redirect_stdout(io.StringIO()):
        save_results(result, result_path(algo, rep, results_dir))
    save_weights(algo, rep, seeds, carry.params, alpha, config, info, weights_dir)
    perf = result.final_performance()
    print(f"  >> {ALGO_IDS[algo]}__{rep}: {perf['mean_score']:.2f} ± {perf['std_score']:.2f} "
          f"in {(time.time() - start) / 60:.1f} min", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="Final runs with the JAX implementation")
    parser.add_argument("--algo", choices=list(ALGO_IDS), default=None)
    parser.add_argument("--rep", choices=list(REPRESENTATIONS), default=None)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=20_000)
    parser.add_argument("--tuned-path", default=TUNED_PATH)
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument("--weights-dir", default=WEIGHTS_DIR)
    parser.add_argument("--chunk", type=int, default=4096, help="Steps per compiled call")
    parser.add_argument("--resume", action="store_true", help="Skip configurations already written")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Configurations trained at once, each in its own single-threaded "
                             "process (default 1). Use the number of CPU cores.")
    args = parser.parse_args()

    tuned = load_tuned_alphas(args.tuned_path)
    seeds = list(range(args.seeds))
    algos = [args.algo] if args.algo else list(ALGO_IDS)
    reps = [args.rep] if args.rep else list(REPRESENTATIONS)
    print(f"JAX {jax.__version__} on {jax.devices()}; {len(algos) * len(reps)} configurations "
          f"x {len(seeds)} seeds, {args.episodes} episodes", flush=True)
    total = time.time()
    todo = []
    for algo in algos:
        for rep in reps:
            if args.resume and os.path.exists(result_path(algo, rep, args.results_dir)):
                print(f"  skipping {ALGO_IDS[algo]}__{rep} (exists)")
                continue
            todo.append((algo, rep, tuned[algo][rep], seeds, args.episodes,
                         args.results_dir, args.weights_dir, args.chunk))
    # Slowest first (networks, then the joint tile coder) so the pool stays busy
    cost = {"dqn": 6, "nsarsa": 5, "tile_joint": 3}
    todo.sort(key=lambda t: -cost.get(t[0], 1))
    if args.jobs <= 1:
        for t in todo:
            run_one(*t)
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        os.environ["XLA_FLAGS"] = ("--xla_cpu_multi_thread_eigen=false "
                                   "intra_op_parallelism_threads=1")
        os.environ["NPROC"] = "1"   # XLA's CPU thread pools; XLA_FLAGS alone no longer limit them
        with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("spawn")) as pool:
            futures = {pool.submit(_worker, t): t for t in todo}
            for f in as_completed(futures):
                f.result()   # re-raise worker errors
    print(f"Done in {(time.time() - total) / 60:.1f} min")


def _worker(task):
    run_one(*task)


if __name__ == "__main__":
    main()
