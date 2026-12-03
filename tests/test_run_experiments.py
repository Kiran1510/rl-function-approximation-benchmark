"""
Tests for the experiment runner's interruption handling (scripts/run_experiments.py).

Run with: python tests/test_run_experiments.py
"""

import glob
import os
import sys
import tempfile
import time
import traceback

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import run_experiments as rx
from snake_rl.utils.experiment import load_results


def _run(res, w, n_episodes=5, n_seeds=3, resume=False):
    rx.run_all(["linear"], ["compact"], n_episodes=n_episodes, n_seeds=n_seeds,
               resume=resume, jobs=1, results_dir=res, weights_dir=w)


def _train_calls(fn):
    """Run fn() while recording which seeds _train_one trains."""
    calls, orig = [], rx._train_one

    def spy(algo, rep, config, seed, *args, **kwargs):
        calls.append(seed)
        return orig(algo, rep, config, seed, *args, **kwargs)

    rx._train_one = spy
    try:
        fn()
    finally:
        rx._train_one = orig
    return calls


class TestResume:

    def test_every_seed_saved_with_weights(self):
        with tempfile.TemporaryDirectory() as d:
            res, w = os.path.join(d, "results"), os.path.join(d, "weights")
            _run(res, w)
            for seed in range(3):
                assert os.path.exists(rx.seed_result_path("linear", "compact", seed, res))
                assert os.path.exists(os.path.join(w, f"linear_sarsa__compact_seed{seed}.npz"))
            assert os.path.exists(rx.result_path("linear", "compact", res))
            assert not glob.glob(os.path.join(d, "**", "*.tmp*"), recursive=True)

    def test_resume_retrains_only_missing_seeds(self):
        with tempfile.TemporaryDirectory() as d:
            res, w = os.path.join(d, "results"), os.path.join(d, "weights")
            _run(res, w)
            final = rx.result_path("linear", "compact", res)
            before = load_results(final)
            # Simulate an interruption: combined file not written yet, seed 1 lost
            os.remove(final)
            os.remove(rx.seed_result_path("linear", "compact", 1, res))

            calls = _train_calls(lambda: _run(res, w, resume=True))
            assert calls == [1]
            after = load_results(final)
            assert after.seeds == [0, 1, 2]
            # Reused seeds are identical to the original run
            assert after.run_loggers[0].scores == before.run_loggers[0].scores
            assert after.run_loggers[2].scores == before.run_loggers[2].scores

    def test_seed_without_weights_is_retrained(self):
        with tempfile.TemporaryDirectory() as d:
            res, w = os.path.join(d, "results"), os.path.join(d, "weights")
            _run(res, w)
            os.remove(rx.result_path("linear", "compact", res))
            os.remove(os.path.join(w, "linear_sarsa__compact_seed2.npz"))
            assert _train_calls(lambda: _run(res, w, resume=True)) == [2]

    def test_seed_from_different_config_is_not_reused(self):
        with tempfile.TemporaryDirectory() as d:
            res, w = os.path.join(d, "results"), os.path.join(d, "weights")
            _run(res, w, n_episodes=5)
            os.remove(rx.result_path("linear", "compact", res))
            calls = _train_calls(lambda: _run(res, w, n_episodes=6, resume=True))
            assert calls == [0, 1, 2]

    def test_resume_skips_complete_config(self):
        with tempfile.TemporaryDirectory() as d:
            res, w = os.path.join(d, "results"), os.path.join(d, "weights")
            _run(res, w)
            assert _train_calls(lambda: _run(res, w, resume=True)) == []

    def test_without_resume_everything_is_retrained(self):
        with tempfile.TemporaryDirectory() as d:
            res, w = os.path.join(d, "results"), os.path.join(d, "weights")
            _run(res, w)
            assert _train_calls(lambda: _run(res, w)) == [0, 1, 2]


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
