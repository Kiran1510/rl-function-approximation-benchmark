"""
Pre-registered comparisons (see PROTOCOL.md).

Reads the per-seed greedy scores written by `scripts/evaluate.py --save`.

Primary comparisons (four, one family, Holm-corrected):
    P1  linear SARSA: local_relative - local                frame effect, Local
    P2  linear SARSA: extended_relative - extended          frame effect, Extended
    P3  double_dqn - neural_sarsa, mean over the six reps   replay, target net, Double-Q, batch 64
    P4  tile_subset - tile_joint, mean over the six reps    tiling structure

Each is a per-seed difference. Its p-value comes from an exact sign-flip
permutation test (all 2^n sign patterns of the per-seed differences), and the
four p-values are adjusted with Holm's method. A primary difference is called
clear if its Holm-adjusted p < 0.05.

Exploratory comparisons (reported, not tested): every policy's mean; the frame
effect for every learner and representation pair; the learner contrasts on
every representation; every learned agent against the greedy heuristic and
against the planning player. These are summarized with intervals only, and a
CI that excludes 0 is described, not claimed.

Intervals are BCa bootstrap intervals (10,000 resamples of seeds, fixed RNG
seed), with a t-interval alongside as a check, since percentile intervals tend
to be too narrow with 10 seeds.

Pairing: for seed k every policy is evaluated on environment seed 10000 + k
and every learner trained on environment seed 1000 + k. These are the same
environment seeds, not the same games: food is drawn from the cells that are
empty at the time, so games diverge once the policies differ. Pairing by seed
is still valid for a bootstrap or permutation test of per-seed differences.

Usage:
    python scripts/compare.py results/evaluation_greedy.json
    python scripts/compare.py results/evaluation_greedy.json --save results/comparisons.json
"""

import argparse
import itertools
import json
from statistics import NormalDist

import numpy as np

N_BOOT = 10_000
BOOT_SEED = 0
ALPHA = 0.05

BASES = ("compact", "local", "extended")
REPS = ("compact", "compact_relative", "local", "local_relative", "extended", "extended_relative")

PRIMARY = [
    ("P1", "frame effect, linear SARSA, Local", [("linear/local_relative", "linear/local")]),
    ("P2", "frame effect, linear SARSA, Extended",
     [("linear/extended_relative", "linear/extended")]),
    ("P3", "double_dqn - neural_sarsa, mean over representations",
     [(f"dqn/{r}", f"nsarsa/{r}") for r in REPS]),
    ("P4", "tile_subset - tile_joint, mean over representations",
     [(f"tile_subset/{r}", f"tile_joint/{r}") for r in REPS]),
]
CONTRASTS = [
    ("dqn", "nsarsa", "replay, target network, Double-Q target, batch 64 vs 1"),
    ("nsarsa", "linear_adam", "the network (same online SARSA, Adam, Huber)"),
    ("linear_adam", "linear", "optimizer and loss (same linear model)"),
    ("tile_subset", "tile_joint", "tiling structure"),
]

# Two-sided 97.5% quantiles of Student's t, by degrees of freedom
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
         9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
         16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042}
_N = NormalDist()


# ------------------------------------------------------------------ statistics

def bca_ci(x: np.ndarray, rng: np.random.Generator, level: float = 0.95) -> tuple:
    """BCa bootstrap interval for the mean of x."""
    x = np.asarray(x, dtype=float)
    n, theta = len(x), float(np.mean(x))
    if n < 2 or np.allclose(x, x[0]):
        return theta, theta
    boot = x[rng.integers(0, n, size=(N_BOOT, n))].mean(axis=1)
    frac = np.clip(np.mean(boot < theta), 1 / (2 * N_BOOT), 1 - 1 / (2 * N_BOOT))
    z0 = _N.inv_cdf(frac)
    jack = (x.sum() - x) / (n - 1)
    d = jack.mean() - jack
    denom = 6 * (np.sum(d ** 2) ** 1.5)
    a = float(np.sum(d ** 3) / denom) if denom > 0 else 0.0
    out = []
    for q in ((1 - level) / 2, (1 + level) / 2):
        z = _N.inv_cdf(q)
        p = _N.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
        out.append(float(np.percentile(boot, 100 * p)))
    return out[0], out[1]


def t_ci(x: np.ndarray) -> tuple:
    """t-interval for the mean of x (95%)."""
    x = np.asarray(x, dtype=float)
    n, m = len(x), float(np.mean(x))
    if n < 2:
        return m, m
    df = n - 1
    t = _T975.get(df) or _T975[max(k for k in _T975 if k <= df)]
    half = t * float(np.std(x, ddof=1)) / np.sqrt(n)
    return m - half, m + half


def sign_flip_p(d: np.ndarray) -> float:
    """Two-sided exact sign-flip permutation p-value for mean(d) = 0."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n > 20:
        raise ValueError("exact sign-flip test limited to 20 seeds")
    observed = abs(d.mean())
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    stats = np.abs((signs * d).mean(axis=1))
    return float(np.mean(stats >= observed - 1e-12))


def holm(pvals: list) -> list:
    """Holm-adjusted p-values, in the original order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adjusted[i] = running
    return adjusted


# ------------------------------------------------------------------ comparisons

def per_seed_difference(policies: dict, pairs: list) -> tuple:
    """Per-seed mean over `pairs` of (a - b), on the seeds every policy shares."""
    keys = [k for pair in pairs for k in pair]
    common = sorted(set.intersection(*(set(policies[k]["seeds"]) for k in keys)))
    score = lambda k, s: policies[k]["per_seed"][policies[k]["seeds"].index(s)]
    d = np.array([np.mean([score(a, s) - score(b, s) for a, b in pairs]) for s in common])
    return d, common


def summarize(d: np.ndarray, rng) -> dict:
    lo, hi = bca_ci(d, rng)
    tlo, thi = t_ci(d)
    return {"n_seeds": len(d), "mean_diff": float(np.mean(d)),
            "bca95": [lo, hi], "t95": [tlo, thi], "ci_excludes_0": bool(lo > 0 or hi < 0)}


def paired(policies: dict, a: str, b: str, rng) -> dict:
    d, _ = per_seed_difference(policies, [(a, b)])
    return {"a": a, "b": b, **summarize(d, rng)}


def run(policies: dict) -> dict:
    rng = np.random.default_rng(BOOT_SEED)
    out = {"n_boot": N_BOOT, "primary": [], "per_policy": {}, "frame": [],
           "contrasts": [], "vs_baselines": []}

    primary = []
    for pid, what, pairs in PRIMARY:
        if not all(a in policies and b in policies for a, b in pairs):
            continue
        d, _ = per_seed_difference(policies, pairs)
        primary.append({"id": pid, "comparison": what, **summarize(d, rng),
                        "p": sign_flip_p(d)})
    for c, p_adj in zip(primary, holm([c["p"] for c in primary])):
        c["p_holm"] = p_adj
        c["clear"] = bool(p_adj < ALPHA)
    out["primary"] = primary

    for key, p in policies.items():
        x = np.array(p["per_seed"], dtype=float)
        lo, hi = bca_ci(x, rng)
        out["per_policy"][key] = {"mean": float(x.mean()), "bca95": [lo, hi],
                                  "t95": list(t_ci(x)), "n_seeds": len(x)}

    learners = sorted({k.split("/")[0] for k in policies if "/" in k})
    for algo in learners:
        for base in BASES:
            a, b = f"{algo}/{base}_relative", f"{algo}/{base}"
            if a in policies and b in policies:
                out["frame"].append(paired(policies, a, b, rng))
    for x, y, what in CONTRASTS:
        for rep in REPS:
            a, b = f"{x}/{rep}", f"{y}/{rep}"
            if a in policies and b in policies:
                out["contrasts"].append({**paired(policies, a, b, rng), "isolates": what})
    for key in policies:
        if "/" not in key:
            continue
        for base in ("heuristic", "planning"):
            if base in policies:
                out["vs_baselines"].append(paired(policies, key, base, rng))
    return out


# ------------------------------------------------------------------ output

def _iv(c: dict, k: str) -> str:
    lo, hi = c[k]
    return f"[{lo:+7.2f}, {hi:+7.2f}]"


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-registered comparisons (PROTOCOL.md)")
    parser.add_argument("evaluation", help="JSON written by scripts/evaluate.py --save")
    parser.add_argument("--save", type=str, default=None, help="Write all comparisons as JSON")
    args = parser.parse_args()

    with open(args.evaluation) as f:
        data = json.load(f)
    res = run(data["policies"])

    print(f"Greedy evaluation: {data['episodes']} games per seed, epsilon={data['epsilon']}.")
    print(f"Intervals: 95% BCa bootstrap ({N_BOOT} resamples) and 95% t-interval.\n")

    print("PRIMARY (exact sign-flip test, Holm-adjusted over the family):")
    for c in res["primary"]:
        print(f"  {c['id']}  {c['comparison']:<52} {c['mean_diff']:+7.2f}  BCa {_iv(c, 'bca95')}"
              f"  t {_iv(c, 't95')}  p={c['p']:.4f}  p_holm={c['p_holm']:.4f}"
              + ("  clear" if c["clear"] else ""))

    print("\nEXPLORATORY (intervals only; not tested)")
    print("Per policy: mean, BCa 95%")
    for key, r in res["per_policy"].items():
        print(f"  {key:<32} {r['mean']:7.2f}  [{r['bca95'][0]:6.2f}, {r['bca95'][1]:6.2f}]  n={r['n_seeds']}")
    for title, rows in (("Frame effect (relative - absolute)", res["frame"]),
                        ("Learner contrasts", res["contrasts"]),
                        ("Against baselines", res["vs_baselines"])):
        print(f"\n{title}: mean difference, BCa 95%, t 95%")
        for c in rows:
            print(f"  {c['a']:<32} - {c['b']:<28} {c['mean_diff']:+7.2f}  {_iv(c, 'bca95')}  "
                  f"{_iv(c, 't95')}" + (f"   ({c['isolates']})" if "isolates" in c else ""))
    if args.save:
        with open(args.save, "w") as f:
            json.dump(res, f, indent=1)
        print(f"\nWritten to {args.save}")


if __name__ == "__main__":
    main()
