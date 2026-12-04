"""
Tests for the pre-registered comparison script (scripts/compare.py).

Run with: python tests/test_compare.py
"""

import os
import sys
import time
import traceback

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

import compare


def _policies():
    seeds = list(range(10))
    rng = np.random.default_rng(0)
    base = rng.normal(20, 1, 10)
    return {
        "heuristic": {"seeds": seeds, "per_seed": list(np.full(10, 26.0))},
        "linear/compact": {"seeds": seeds, "per_seed": list(base)},
        "linear/compact_relative": {"seeds": seeds, "per_seed": list(base + 5.0)},
        "linear_adam/compact": {"seeds": seeds, "per_seed": list(base + rng.normal(0, 1, 10))},
        "linear_adam/compact_relative": {"seeds": seeds, "per_seed": list(base + 5.0)},
    }


class TestCompare:

    def test_paired_difference_is_exact_for_a_constant_shift(self):
        res = compare.paired(_policies(), "linear/compact_relative", "linear/compact",
                             np.random.default_rng(0))
        assert abs(res["mean_diff"] - 5.0) < 1e-9
        assert np.allclose(res["bca95"], [5.0, 5.0]) and res["ci_excludes_0"]

    def test_noisy_zero_difference_interval_covers_zero(self):
        res = compare.paired(_policies(), "linear_adam/compact", "linear/compact",
                             np.random.default_rng(0))
        assert res["bca95"][0] < 0 < res["bca95"][1]
        assert res["t95"][0] < 0 < res["t95"][1]

    def test_pairs_by_seed_not_by_position(self):
        p = _policies()
        p["linear/compact"] = {"seeds": list(range(9, -1, -1)),
                               "per_seed": list(reversed(p["linear/compact"]["per_seed"]))}
        res = compare.paired(p, "linear/compact_relative", "linear/compact",
                             np.random.default_rng(0))
        assert abs(res["mean_diff"] - 5.0) < 1e-9

    def test_bootstrap_is_deterministic(self):
        assert compare.run(_policies()) == compare.run(_policies())


class TestStatistics:

    def test_sign_flip_p_all_positive(self):
        # All 10 differences positive and equal: only the all-plus and all-minus
        # sign patterns reach the observed |mean|, so p = 2 / 2^10.
        assert abs(compare.sign_flip_p(np.ones(10)) - 2 / 1024) < 1e-12

    def test_sign_flip_p_symmetric_data_is_one(self):
        assert compare.sign_flip_p(np.array([1.0, -1.0, 2.0, -2.0])) == 1.0

    def test_holm(self):
        adj = compare.holm([0.01, 0.04, 0.03, 0.005])
        assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])

    def test_t_interval_known_value(self):
        x = np.arange(10, dtype=float)       # mean 4.5, sd 3.0277, df 9
        lo, hi = compare.t_ci(x)
        half = 2.262 * np.std(x, ddof=1) / np.sqrt(10)
        assert np.isclose(lo, 4.5 - half) and np.isclose(hi, 4.5 + half)

    def test_bca_close_to_t_for_normal_data(self):
        x = np.random.default_rng(1).normal(3.0, 1.0, 200)
        lo, hi = compare.bca_ci(x, np.random.default_rng(0))
        tlo, thi = compare.t_ci(x)
        assert abs(lo - tlo) < 0.05 and abs(hi - thi) < 0.05

    def test_bca_contains_mean(self):
        x = np.random.default_rng(2).exponential(1.0, 10)
        lo, hi = compare.bca_ci(x, np.random.default_rng(0))
        assert lo <= x.mean() <= hi


class TestPrimaryFamily:

    def _full(self, shift_linear=5.0, shift_dqn=0.0):
        rng = np.random.default_rng(0)
        seeds = list(range(10))
        p = {}
        for algo in ("linear", "linear_adam", "tile_joint", "tile_subset", "nsarsa", "dqn"):
            for rep in compare.REPS:
                base = rng.normal(10, 1, 10)
                if algo == "linear" and rep.endswith("_relative"):
                    base = p[f"linear/{rep[:-9]}"]["per_seed"] + shift_linear
                if algo == "dqn":
                    base = np.asarray(p[f"nsarsa/{rep}"]["per_seed"]) + shift_dqn + rng.normal(0, 1, 10)
                p[f"{algo}/{rep}"] = {"seeds": seeds, "per_seed": np.asarray(base)}
        return {k: {"seeds": v["seeds"], "per_seed": list(v["per_seed"])} for k, v in p.items()}

    def test_four_primary_comparisons_with_holm(self):
        out = compare.run(self._full())
        assert [c["id"] for c in out["primary"]] == ["P1", "P2", "P3", "P4"]
        assert all(c["p_holm"] >= c["p"] for c in out["primary"])

    def test_large_frame_effect_is_clear_after_holm(self):
        out = compare.run(self._full(shift_linear=5.0))
        by_id = {c["id"]: c for c in out["primary"]}
        assert by_id["P1"]["clear"] and by_id["P2"]["clear"]
        assert abs(by_id["P1"]["mean_diff"] - 5.0) < 1e-9

    def test_no_effect_is_not_clear(self):
        out = compare.run(self._full(shift_dqn=0.0))
        assert not {c["id"]: c for c in out["primary"]}["P3"]["clear"]

    def test_exploratory_families_present(self):
        out = compare.run(self._full())
        assert len(out["frame"]) == 6 * 3
        assert len(out["contrasts"]) == 4 * 6


def run_all_tests():
    test_classes = [obj for name, obj in globals().items()
                    if isinstance(obj, type) and name.startswith("Test")]
    total = passed = failed = 0
    start = time.time()
    for cls in test_classes:
        print(f"\n--- {cls.__name__} ---")
        for method_name in [m for m in dir(cls) if m.startswith("test_")]:
            total += 1
            try:
                getattr(cls(), method_name)()
                passed += 1
                print(f"  ✓ {method_name}")
            except Exception as e:
                failed += 1
                print(f"  ✗ {method_name} — {e!r}")
                traceback.print_exc()
    print(f"\nRESULTS: {passed} passed, {failed} failed, {total} total ({time.time() - start:.2f}s)")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)
