"""
Check that the JAX implementation reproduces the reference results.

For every configuration present in both result folders, compares the mean
training score (last 1,000 episodes per seed) of the reference run and the
JAX run. The two use independent random numbers, so seeds are not paired:
the 95% interval of the difference of means comes from bootstrapping each
group of seeds separately (10,000 resamples). A configuration is "consistent"
if the interval contains 0. With 36 configurations, one or two inconsistent
ones are expected by chance at the 95% level.

With --greedy, does the same for the greedy evaluation scores, given the
JSON files written by `scripts/evaluate.py --save` for both weight folders.

Usage:
    python scripts/compare_vec.py
    python scripts/compare_vec.py --ref results --vec results_vec \\
        --greedy results/evaluation_greedy.json results_vec/evaluation_greedy.json
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

from run_experiments import ALGO_IDS, REPRESENTATIONS, result_path
from snake_rl.utils.experiment import load_results

N_BOOT = 10_000


def diff_ci(a, b, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ia = rng.integers(0, len(a), (N_BOOT, len(a)))
    ib = rng.integers(0, len(b), (N_BOOT, len(b)))
    d = a[ia].mean(1) - b[ib].mean(1)
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def report(rows, title):
    print(f"\n{title}")
    print(f"  {'configuration':<34} {'reference':>16} {'JAX':>16} {'diff':>7}  95% CI          ")
    n_ok = 0
    for name, ref, vec, (d, lo, hi) in rows:
        ok = lo <= 0 <= hi
        n_ok += ok
        print(f"  {name:<34} {np.mean(ref):7.2f} ± {np.std(ref, ddof=1):5.2f}  "
              f"{np.mean(vec):7.2f} ± {np.std(vec, ddof=1):5.2f}  {d:+7.2f}  "
              f"[{lo:+6.2f}, {hi:+6.2f}]  {'consistent' if ok else 'DIFFERENT'}")
    print(f"  {n_ok}/{len(rows)} configurations consistent at the 95% level")
    return n_ok


def main():
    ap = argparse.ArgumentParser(description="Compare JAX results with the reference results")
    ap.add_argument("--ref", default=os.path.join(ROOT, "results"))
    ap.add_argument("--vec", default=os.path.join(ROOT, "results_vec"))
    ap.add_argument("--greedy", nargs=2, metavar=("REF_JSON", "VEC_JSON"), default=None)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    rows = []
    for algo in ALGO_IDS:
        for rep in REPRESENTATIONS:
            fr, fv = result_path(algo, rep, args.ref), result_path(algo, rep, args.vec)
            if not (os.path.exists(fr) and os.path.exists(fv)):
                continue
            a = load_results(fr).final_performance(1000)["per_seed_means"]
            b = load_results(fv).final_performance(1000)["per_seed_means"]
            rows.append((f"{ALGO_IDS[algo]}__{rep}", a, b, diff_ci(b, a, rng)))
    if rows:
        report(rows, "Training score (last 1,000 episodes), JAX minus reference")
    else:
        print("No configuration found in both result folders.")

    if args.greedy:
        with open(args.greedy[0]) as f:
            ref = json.load(f)["policies"]
        with open(args.greedy[1]) as f:
            vec = json.load(f)["policies"]
        grows = [(k, ref[k]["per_seed"], vec[k]["per_seed"],
                  diff_ci(vec[k]["per_seed"], ref[k]["per_seed"], rng))
                 for k in ref if "/" in k and k in vec]
        report(grows, "Greedy score (final weights), JAX minus reference")


if __name__ == "__main__":
    main()
