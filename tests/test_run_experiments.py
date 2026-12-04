"""
Tests for the experiment runner (scripts/run_experiments.py): interruption
handling, the step-size sweep and selection, and agent construction.

Run with: python tests/test_run_experiments.py
"""

import glob
import json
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


def _run(res, w, n_episodes=5, n_seeds=3, resume=False, alpha=0.01):
    rx.run_all(["linear"], ["compact"], n_episodes=n_episodes, n_seeds=n_seeds,
               resume=resume, jobs=1, results_dir=res, weights_dir=w, alpha=alpha)


def _train_calls(fn):
    """Run fn() while recording which seeds _train_one trains."""
    calls, orig = [], rx._train_one

    def spy(job, config, seed, *args, **kwargs):
        calls.append(seed)
        return orig(job, config, seed, *args, **kwargs)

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


class TestSweepAndSelection:

    def test_sweep_runs_every_grid_value_on_sweep_seeds(self):
        with tempfile.TemporaryDirectory() as d:
            res, w = os.path.join(d, "sweep"), os.path.join(d, "wsweep")
            calls = _train_calls(lambda: rx.run_all(
                ["linear"], ["compact"], n_episodes=3, n_seeds=2, jobs=1,
                results_dir=res, weights_dir=w, stage="sweep"))
            grid = rx.alpha_grid("linear", "compact")
            assert sorted(calls) == sorted([100, 101] * len(grid))
            for a in grid:
                assert os.path.exists(rx.result_path("linear", "compact", res, a))
                assert load_results(rx.result_path("linear", "compact", res, a)).config.alpha == a

    def test_select_picks_best_greedy_alpha(self):
        with tempfile.TemporaryDirectory() as d:
            res, w = os.path.join(d, "sweep"), os.path.join(d, "w")
            out = os.path.join(d, "tuned.json")
            rx.run_all(["linear"], ["compact_relative"], n_episodes=30, n_seeds=1, jobs=1,
                       results_dir=res, weights_dir=w, stage="sweep")
            tuned = rx.select_alphas(res, out, w, jobs=1, episodes=3)
            saved = rx.load_tuned_alphas(out)
            greedy = saved["_greedy_scores"]["linear"]["compact_relative"]
            assert set(greedy) == {f"{a:g}" for a in rx.ALPHA_GRID["linear"]}
            best = max(greedy, key=greedy.get)
            assert f"{tuned['linear']['compact_relative']:g}" == best
            assert saved["linear"]["compact_relative"] == tuned["linear"]["compact_relative"]
            assert "_training_scores_last_1000" in saved

    def test_alpha_grid_includes_extensions(self):
        for algo, by_rep in rx.ALPHA_EXTENSIONS.items():
            for rep, extra in by_rep.items():
                grid = rx.alpha_grid(algo, rep)
                assert extra in grid and len(grid) == len(rx.ALPHA_GRID[algo]) + 1
                # one step past an edge, never inside the original grid
                assert extra < min(rx.ALPHA_GRID[algo]) or extra > max(rx.ALPHA_GRID[algo])
        assert rx.alpha_grid("linear", "local") == rx.ALPHA_GRID["linear"]

    def test_sweep_jobs_use_extended_grid(self):
        jobs = rx.build_jobs(["dqn"], ["extended"], "sweep")
        assert sorted(j[2] for j in jobs) == rx.alpha_grid("dqn", "extended")

    def test_final_stage_uses_tuned_alpha(self):
        with tempfile.TemporaryDirectory() as d:
            tuned = os.path.join(d, "tuned.json")
            with open(tuned, "w") as f:
                json.dump({"linear": {"compact": 0.003}}, f)
            jobs = rx.build_jobs(["linear"], ["compact"], "final", tuned_path=tuned)
            assert jobs == [("linear", "compact", 0.003, None)]

    def test_final_stage_without_tuned_alpha_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            missing = os.path.join(d, "none.json")
            try:
                rx.build_jobs(["linear"], ["compact"], "final", tuned_path=missing)
            except SystemExit:
                pass
            else:
                raise AssertionError("expected SystemExit")
            jobs = rx.build_jobs(["linear"], ["compact"], "final", default_alpha=True,
                                 tuned_path=missing)
            assert jobs[0][2] == rx.ALGO_CONFIGS["linear"]["alpha"]

    def test_changed_alpha_retrains(self):
        """A finished config is not reused when the step size changes."""
        with tempfile.TemporaryDirectory() as d:
            res, w = os.path.join(d, "results"), os.path.join(d, "weights")
            _run(res, w, alpha=0.01)
            calls = _train_calls(lambda: _run(res, w, alpha=0.003, resume=True))
            assert calls == [0, 1, 2]

    def test_tile_subset_uses_structured_subsets(self):
        env = rx.make_env(1000)
        config = rx.make_config("tile_subset", "local", 10, 1, 0.1)
        agent = rx.make_agent("tile_subset", rx.REPRESENTATIONS["local"](), config, 0, env)
        assert agent.n_tilings == 78 + 25 + 64   # global pairs + heading x cell + window triples

    def test_linear_adam_uses_adam(self):
        env = rx.make_env(1000)
        config = rx.make_config("linear_adam", "compact", 10, 1, 0.001)
        agent = rx.make_agent("linear_adam", rx.REPRESENTATIONS["compact"](), config, 0, env)
        assert agent.optimizer == "adam"

    def test_every_learner_and_representation_builds(self):
        env = rx.make_env(1000)
        for algo in rx.ALGO_IDS:
            for rep in rx.REPRESENTATIONS:
                config = rx.make_config(algo, rep, 10, 1, rx.ALGO_CONFIGS[algo]["alpha"])
                agent = rx.make_agent(algo, rx.REPRESENTATIONS[rep](), config, 0, env)
                obs, _ = env.reset()
                assert agent.act(obs) in (0, 1, 2)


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
