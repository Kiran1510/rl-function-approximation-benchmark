"""
Standalone test runner for the whole suite.

Works without pytest — uses plain asserts and introspection.
Run with: python tests/run_tests.py

Discovers every tests/test_*.py module and runs each Test* class's
test_* methods. Supports the two pytest fixtures the suite uses
(`env` and `small_env`). A test that raises unittest.SkipTest (the JAX
tests in test_vec.py, when JAX is not installed) counts as skipped.

With pytest installed you can instead run:
    pytest tests/ -v
"""

import glob
import importlib
import inspect
import os
import sys
import time
import traceback
import unittest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

# Project root (for `snake_rl`) and tests dir (for the test modules)
sys.path.insert(0, os.path.dirname(TESTS_DIR))
sys.path.insert(0, TESTS_DIR)

from snake_rl.env.snake_env import SnakeEnv

FIXTURES = {
    "env": lambda: SnakeEnv(grid_size=20, seed=42),
    "small_env": lambda: SnakeEnv(grid_size=6, seed=42),
}


def _module_names() -> list[str]:
    paths = sorted(glob.glob(os.path.join(TESTS_DIR, "test_*.py")))
    return [os.path.splitext(os.path.basename(p))[0] for p in paths]


def run_all_tests() -> bool:
    """Discover and run all test classes and methods in all test modules."""
    total = passed = failed = skipped = 0
    errors = []

    print("=" * 70)
    print("SNAKE RL TEST SUITE")
    print("=" * 70)

    start_time = time.time()

    for mod_name in _module_names():
        try:
            module = importlib.import_module(mod_name)
        except Exception as e:  # e.g. optional dependency missing
            failed += 1
            errors.append((mod_name, "<import>", e, traceback.format_exc()))
            print(f"\n=== {mod_name}: IMPORT FAILED — {e}")
            continue

        test_classes = [
            obj for name, obj in vars(module).items()
            if isinstance(obj, type) and name.startswith("Test")
            and obj.__module__ == module.__name__
        ]
        print(f"\n=== {mod_name} ===")

        for cls in test_classes:
            print(f"\n--- {cls.__name__} ---")
            for method_name in [m for m in dir(cls) if m.startswith("test_")]:
                total += 1
                method = getattr(cls(), method_name)
                params = inspect.signature(method).parameters
                kwargs = {p: FIXTURES[p]() for p in params if p in FIXTURES}
                try:
                    method(**kwargs)
                    passed += 1
                    print(f"  ✓ {method_name}")
                except unittest.SkipTest as e:
                    skipped += 1
                    print(f"  - {method_name} — skipped: {e}")
                except AssertionError as e:
                    failed += 1
                    errors.append((cls.__name__, method_name, e, traceback.format_exc()))
                    print(f"  ✗ {method_name} — ASSERTION FAILED")
                except Exception as e:
                    failed += 1
                    errors.append((cls.__name__, method_name, e, traceback.format_exc()))
                    print(f"  ✗ {method_name} — ERROR: {e}")

    elapsed = time.time() - start_time

    print("\n" + "=" * 70)
    print(f"RESULTS: {passed} passed, {failed} failed, {skipped} skipped, {total} total "
          f"({elapsed:.2f}s)")
    print("=" * 70)

    if errors:
        print("\n--- FAILURES ---\n")
        for cls_name, method_name, err, tb in errors:
            print(f"{cls_name}.{method_name}:")
            print(f"  {err}")
            print()

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
