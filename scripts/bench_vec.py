"""
Time the reference and the vectorized (JAX) implementation on one configuration.

Both train with the configuration's tuned step size (results/tuned_alphas.json)
at a fixed epsilon (default 0.01, the floor of the schedule, where most of a
20,000-episode run's steps are taken), each on one CPU thread, as in the
parallel runs: scripts/run_experiments.py --parallel trains one seed per
single-threaded process, and scripts/run_vec.py --jobs trains all seeds of one
configuration in lockstep per single-threaded process.

    reference  one seed, --ref-steps environment steps, after a warm-up of
               --ref-warmup steps (the DQN starts learning after 1,000)
    JAX        --seeds seeds in lockstep, --vec-chunks compiled calls of
               --chunk steps per seed, after one call that compiles

Throughput is environment steps per second on one thread, and the ratio is
JAX over reference. With every core busy in both cases this is the speedup of
a full run. It is measured with untrained agents and one process at a time, so
it ignores the slower per-step cost of long snakes in the reference code and
the contention between ten processes in the real runs. Nothing is saved. The
default workload takes about a minute on an Apple M1 Max.

Usage:
    python scripts/bench_vec.py                                   # Double DQN, Extended-relative
    python scripts/bench_vec.py --algo linear --rep compact

Needs JAX (see requirements-vec.txt).
"""

import os

# One thread per process, set before NumPy, PyTorch and JAX are imported.
# NPROC sizes XLA's CPU thread pools; XLA_FLAGS alone no longer does in JAX 0.11.
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false "
                                   "intra_op_parallelism_threads=1")
for _var in ("NPROC", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import platform
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np
import torch

import snake_rl.vec  # noqa: F401  (enables 64-bit integers before any JAX array exists)
import jax
import jax.numpy as jnp

from run_experiments import (
    ALGO_IDS, REPRESENTATIONS, load_tuned_alphas, make_agent, make_config, make_env,
)
from run_vec import build
from snake_rl.agents.train import _run_episode
from snake_rl.vec.train import make_trainer, stack_consts

N_EPISODES = 20_000   # only sizes the JAX logs; no agent gets near it here


def bench_reference(algo, rep, alpha, eps, seed, steps, warmup):
    """(steps, wall seconds, CPU seconds) of the reference trainer, one seed."""
    torch.set_num_threads(1)
    config = make_config(algo, rep, N_EPISODES, 1, alpha)
    env = make_env(seed + 1000)
    agent = make_agent(algo, REPRESENTATIONS[rep](), config, seed, env)
    agent.epsilon = eps

    def run(n):   # whole episodes, as in snake_rl.agents.train.train_sarsa
        done = 0
        while done < n:
            done += _run_episode(agent, env, config)[2]
            if hasattr(agent, "on_episode_end"):
                agent.on_episode_end()
        return done

    run(warmup)
    wall, cpu = time.perf_counter(), time.process_time()
    n = run(steps)
    return n, time.perf_counter() - wall, time.process_time() - cpu


def bench_vec(algo, rep, alpha, eps, seeds, chunk, n_chunks):
    """(steps, wall seconds, CPU seconds, compile seconds) of the JAX trainer."""
    config = make_config(algo, rep, N_EPISODES, len(seeds), alpha)
    learner, consts, _ = build(algo, rep, alpha, config, seeds)
    init_fn, run_fn = make_trainer(rep, learner, N_EPISODES, chunk=chunk,
                                   eps_start=eps, eps_end=eps)
    keys = jnp.stack([jax.random.PRNGKey(s) for s in seeds])
    start = time.perf_counter()
    carry = init_fn(keys, stack_consts(consts) if consts else {})
    carry = jax.block_until_ready(run_fn(carry))   # compile, then one chunk
    compile_s = time.perf_counter() - start

    wall, cpu = time.perf_counter(), time.process_time()
    for _ in range(n_chunks):
        carry = run_fn(carry)
    carry = jax.block_until_ready(carry)
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    assert (np.asarray(carry.episode) < N_EPISODES).all()   # every agent stepped every time
    return n_chunks * chunk * len(seeds), wall, cpu, compile_s


def main():
    ap = argparse.ArgumentParser(description="Steps per second, reference vs JAX, one thread each")
    ap.add_argument("--algo", choices=list(ALGO_IDS), default="dqn")
    ap.add_argument("--rep", choices=list(REPRESENTATIONS), default="extended_relative")
    ap.add_argument("--epsilon", type=float, default=0.01)
    ap.add_argument("--ref-steps", type=int, default=20_000)
    ap.add_argument("--ref-warmup", type=int, default=1_500)
    ap.add_argument("--seeds", type=int, default=10, help="Seeds in lockstep (JAX)")
    ap.add_argument("--chunk", type=int, default=512, help="Steps per seed per compiled call")
    ap.add_argument("--vec-chunks", type=int, default=8, help="Timed compiled calls")
    args = ap.parse_args()

    alpha = load_tuned_alphas()[args.algo][args.rep]
    print(f"{ALGO_IDS[args.algo]} on {args.rep}, alpha {alpha:g}, epsilon {args.epsilon:g}, "
          f"one CPU thread each")
    print(f"{platform.platform()}, {platform.processor() or platform.machine()}, "
          f"{os.cpu_count()} cores; Python {platform.python_version()}, NumPy {np.__version__}, "
          f"PyTorch {torch.__version__}, JAX {jax.__version__}", flush=True)

    n, wall, cpu = bench_reference(args.algo, args.rep, alpha, args.epsilon, 0,
                                   args.ref_steps, args.ref_warmup)
    ref, busy = n / wall, [cpu / wall]
    print(f"  reference  {n:>7,} steps in {wall:5.1f} s  {ref:>9,.0f} steps/s   "
          f"(1 seed; {cpu / wall:.2f} CPU cores busy)", flush=True)

    n, wall, cpu, compile_s = bench_vec(args.algo, args.rep, alpha, args.epsilon,
                                        list(range(args.seeds)), args.chunk, args.vec_chunks)
    vec = n / wall
    busy.append(cpu / wall)
    print(f"  JAX        {n:>7,} steps in {wall:5.1f} s  {vec:>9,.0f} steps/s   "
          f"({args.seeds} seeds in lockstep; {cpu / wall:.2f} CPU cores busy; "
          f"compiling and the first call took {compile_s:.1f} s)")
    print(f"  ratio      {vec / ref:.1f}x  (JAX / reference)")
    if not all(0.9 <= b <= 1.1 for b in busy):
        print("  WARNING: a timed part did not use exactly one core (other load on the machine, "
              "or more than one thread), so the ratio is not a one-thread comparison")


if __name__ == "__main__":
    main()
