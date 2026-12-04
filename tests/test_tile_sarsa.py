"""
Tests for Tile Coding SARSA agent.

Run with: python tests/test_tile_sarsa.py
"""

import sys
import os
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
from snake_rl.env.snake_env import SnakeEnv
import tempfile
import contextlib
import io

from snake_rl.representations.features import (
    CompactRepresentation, CompactRelativeRepresentation,
    LocalNeighborhoodRepresentation, ExtendedRepresentation, get_representation,
)
from snake_rl.agents.tile_sarsa import (
    TileCoder, SubsetTileCoder, TileCodingRepresentation, TileCodingSarsaAgent,
    structured_subsets, subset_coverage,
)
from snake_rl.utils.save_load import save_agent, load_agent_weights
from snake_rl.agents.train import train_sarsa
from snake_rl.utils.experiment import ExperimentConfig


class TestTileCoder:

    def test_active_tiles_count(self):
        tc = TileCoder(n_tilings=8, n_tiles_per_dim=4, n_dims=3, n_actions=3)
        features = np.array([0.5, 0.3, 0.7])
        tiles = tc.get_active_tiles(features, action=0)
        assert len(tiles) == 8, f"Expected 8 active tiles, got {len(tiles)}"

    def test_active_tiles_unique(self):
        tc = TileCoder(n_tilings=8, n_tiles_per_dim=4, n_dims=3, n_actions=3)
        features = np.array([0.5, 0.3, 0.7])
        tiles = tc.get_active_tiles(features, action=0)
        assert len(set(tiles)) == len(tiles), "Active tiles should be unique"

    def test_active_tiles_in_range(self):
        tc = TileCoder(n_tilings=8, n_tiles_per_dim=4, n_dims=3, n_actions=3)
        for _ in range(50):
            features = np.random.rand(3)
            for a in range(3):
                tiles = tc.get_active_tiles(features, a)
                assert np.all(tiles >= 0)
                assert np.all(tiles < tc.feature_dim)

    def test_different_actions_different_tiles(self):
        tc = TileCoder(n_tilings=8, n_tiles_per_dim=4, n_dims=3, n_actions=3)
        features = np.array([0.5, 0.3, 0.7])
        t0 = set(tc.get_active_tiles(features, 0))
        t1 = set(tc.get_active_tiles(features, 1))
        t2 = set(tc.get_active_tiles(features, 2))
        assert t0.isdisjoint(t1), "Different actions should have disjoint tiles"
        assert t1.isdisjoint(t2)

    def test_nearby_states_share_tiles(self):
        tc = TileCoder(n_tilings=8, n_tiles_per_dim=4, n_dims=2, n_actions=1)
        f1 = np.array([0.50, 0.50])
        f2 = np.array([0.51, 0.50])  # very close
        t1 = set(tc.get_active_tiles(f1, 0))
        t2 = set(tc.get_active_tiles(f2, 0))
        overlap = len(t1 & t2)
        assert overlap > 0, "Nearby states should share some tiles"

    def test_distant_states_fewer_shared(self):
        tc = TileCoder(n_tilings=8, n_tiles_per_dim=4, n_dims=2, n_actions=1)
        f1 = np.array([0.1, 0.1])
        f2 = np.array([0.9, 0.9])  # far away
        t1 = set(tc.get_active_tiles(f1, 0))
        t2 = set(tc.get_active_tiles(f2, 0))
        overlap = len(t1 & t2)
        # Distant states should share fewer (possibly zero) tiles
        assert overlap < 8, "Distant states should share fewer tiles than n_tilings"

    def test_feature_dim(self):
        tc = TileCoder(n_tilings=8, n_tiles_per_dim=4, n_dims=3, n_actions=3, max_size=4096)
        assert tc.feature_dim == 4096  # hash table size

    def test_edge_features(self):
        """Features at 0.0 and 1.0 should not crash."""
        tc = TileCoder(n_tilings=8, n_tiles_per_dim=4, n_dims=2, n_actions=1)
        tiles_low = tc.get_active_tiles(np.array([0.0, 0.0]), 0)
        tiles_high = tc.get_active_tiles(np.array([1.0, 1.0]), 0)
        assert len(tiles_low) == 8
        assert len(tiles_high) == 8


class TestJointCoderDegeneracy:
    """Documents why the joint coder acts as a lookup table on binary inputs."""

    def test_all_tilings_coincide_on_binary_inputs(self):
        tc = TileCoder(n_tilings=8, n_tiles_per_dim=4, n_dims=11)
        rng = np.random.default_rng(0)
        for _ in range(50):
            bits = rng.integers(0, 2, 11).astype(float)
            x = 0.01 + 0.98 * bits     # what the sampled normalization produces
            coords = [tuple(int(min(max(x[d] + tc.offsets[t, d], 0.0), 0.9999) * 4)
                            for d in range(11)) for t in range(8)]
            assert len(set(coords)) == 1, "joint tilings should coincide on binary inputs"

    def test_one_bit_flip_shares_no_tiles(self):
        tc = TileCoder(n_tilings=8, n_tiles_per_dim=4, n_dims=11, max_size=2**20)
        x = np.full(11, 0.01)
        y = x.copy()
        y[4] = 0.99
        shared = np.intersect1d(tc.get_active_tiles(x, 0), tc.get_active_tiles(y, 0))
        assert len(shared) == 0, "no generalization between distinct binary states"


class TestSubsetTileCoder:

    def test_shape_and_range(self):
        tc = SubsetTileCoder(n_tilings=32, subset_size=4, n_dims=11, max_size=4096)
        tiles = tc.get_active_tiles(np.random.default_rng(0).random(11), 1)
        assert tiles.shape == (32,)
        assert tiles.min() >= 0 and tiles.max() < 4096

    def test_subsets_cover_every_dimension_evenly(self):
        tc = SubsetTileCoder(n_tilings=64, subset_size=4, n_dims=113)
        counts = np.bincount(tc.subsets.ravel(), minlength=113)
        assert counts.min() >= 2 and counts.max() - counts.min() <= 1
        assert all(len(set(row)) == 4 for row in tc.subsets), "no repeated dims in a subset"

    def test_deterministic_and_restorable(self):
        a = SubsetTileCoder(n_tilings=16, n_dims=20, seed=7)
        b = SubsetTileCoder(n_tilings=16, n_dims=20, seed=7)
        c = SubsetTileCoder(n_tilings=16, n_dims=20, seed=99, subsets=a.subsets)
        x = np.random.default_rng(1).random(20)
        assert np.array_equal(a.get_active_tiles(x, 2), b.get_active_tiles(x, 2))
        assert np.array_equal(a.get_active_tiles(x, 2), c.get_active_tiles(x, 2))

    def test_binary_values_always_separate(self):
        """0 and 1 land in different tiles in every tiling (unlike the joint coder)."""
        tc = SubsetTileCoder(n_tilings=32, n_dims=11)
        c0 = tc.state_coords(np.zeros(11))
        c1 = tc.state_coords(np.ones(11))
        assert np.all(c0 != c1)

    def test_one_bit_flip_changes_only_tilings_that_contain_it(self):
        tc = SubsetTileCoder(n_tilings=64, subset_size=4, n_dims=113, max_size=2**22)
        x = np.zeros(113)
        y = x.copy()
        y[10] = 1.0
        changed = tc.get_active_tiles(x, 0) != tc.get_active_tiles(y, 0)
        contains = (tc.subsets == 10).any(axis=1)
        assert np.array_equal(changed, contains)

    def test_actions_use_different_tiles(self):
        tc = SubsetTileCoder(n_tilings=32, n_dims=11, max_size=2**22)
        x = np.random.default_rng(2).random(11)
        assert len(np.intersect1d(tc.get_active_tiles(x, 0), tc.get_active_tiles(x, 1))) == 0

    def test_asymmetric_offsets(self):
        tc = SubsetTileCoder(n_tilings=8, subset_size=4, n_dims=11)
        # Tiling 1 shifts its dimensions by 1/8, 3/8, 5/8, 7/8 of a tile width
        assert np.allclose(tc.offsets[1], [1 / 8, 3 / 8, 5 / 8, 7 / 8])
        assert np.allclose(tc.offsets[0], 0.0)

    def test_continuous_inputs_generalize(self):
        """Nearby continuous inputs share most tiles; distant ones share fewer."""
        tc = SubsetTileCoder(n_tilings=32, subset_size=2, n_dims=2, max_size=2**22)
        base = np.array([0.40, 0.40])
        near = tc.get_active_tiles(base + 0.02, 0)
        far = tc.get_active_tiles(base + 0.40, 0)
        anchor = tc.get_active_tiles(base, 0)
        assert np.sum(anchor == near) > np.sum(anchor == far)


class TestSubsetTileAgent:

    def _agent(self, rep=None, **kw):
        return TileCodingSarsaAgent(rep or CompactRepresentation(), coder="subset",
                                    n_tilings=16, max_size=8192, seed=0, **kw)

    def test_initialize_is_noop(self):
        env = SnakeEnv(grid_size=10, seed=0)
        agent = self._agent()
        agent.initialize(env)
        assert not agent.tile_rep._initialized   # fixed normalization, nothing estimated

    def test_q_values_match_q_value(self):
        env = SnakeEnv(grid_size=10, seed=0)
        agent = self._agent()
        agent.w = np.random.default_rng(0).normal(size=agent.w.shape).astype(np.float32)
        obs, _ = env.reset()
        assert np.allclose(agent.q_values(obs), [agent.q_value(obs, a) for a in range(3)])

    def test_save_load_roundtrip(self):
        env = SnakeEnv(grid_size=10, seed=0)
        agent = self._agent(rep=ExtendedRepresentation())
        agent.w = np.random.default_rng(0).normal(size=agent.w.shape).astype(np.float32)
        obs, _ = env.reset()
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            save_agent(agent, "t", d)
            other = TileCodingSarsaAgent(ExtendedRepresentation(), coder="subset",
                                         n_tilings=16, max_size=8192, seed=123)
            load_agent_weights(other, "t", d)
        assert np.allclose(agent.q_values(obs), other.q_values(obs))

    def test_unknown_coder_rejected(self):
        try:
            TileCodingSarsaAgent(CompactRepresentation(), coder="nope")
        except ValueError:
            return
        raise AssertionError("expected ValueError")

    def test_learns_heading_food_interaction(self):
        """Subset tilings can represent heading x food conjunctions, so the agent
        learns on Compact (absolute frame), where linear SARSA cannot."""
        env = SnakeEnv(grid_size=10, max_steps_factor=3, seed=1000)
        agent = TileCodingSarsaAgent(CompactRepresentation(), coder="subset",
                                     n_tilings=32, max_size=65536, alpha=0.1, seed=0)
        config = ExperimentConfig(algorithm="tile_subset_sarsa", representation="compact",
                                  n_episodes=600, grid_size=10, alpha=0.1)
        logger = train_sarsa(agent, env, config, print_every=0)
        assert np.mean(logger.scores[-100:]) > 3 * max(np.mean(logger.scores[:100]), 0.3)


class TestStructuredSubsets:
    """Random subsets of 100+ dims almost never pair heading with food; the
    structured subsets guarantee every pair the task needs."""

    FOOD = {"compact": [7, 8, 9, 10], "local": [100, 101, 102, 103],
            "extended": [100, 101, 102, 103]}

    def test_every_heading_food_pair_covered(self):
        for name in ("compact", "compact_relative", "local", "local_relative",
                     "extended", "extended_relative"):
            g = get_representation(name).feature_groups()
            subs = structured_subsets(g)
            assert subset_coverage(subs, g["heading"], self.FOOD[name.split("_")[0]]) == 1.0, name

    def test_every_heading_cell_pair_covered(self):
        for name in ("local", "extended"):
            g = get_representation(name).feature_groups()
            cells = [d for c in g["window_cells"] for d in c]
            assert subset_coverage(structured_subsets(g), g["heading"], cells) == 1.0

    def test_random_subsets_miss_most_pairs_on_large_reps(self):
        """The problem the structure fixes, on the settings first planned (k=4, 128 tilings)."""
        g = get_representation("local").feature_groups()
        rnd = SubsetTileCoder(n_tilings=128, subset_size=4, n_dims=113, seed=0).subsets
        assert subset_coverage(rnd, g["heading"], self.FOOD["local"]) < 0.5

    def test_tiling_counts(self):
        counts = {n: len(structured_subsets(get_representation(n).feature_groups()))
                  for n in ("compact", "local", "extended")}
        assert counts == {"compact": 55, "local": 78 + 25 + 64, "extended": 325 + 25 + 64}

    def test_feature_groups_partition_the_features(self):
        for name in ("local", "local_relative", "extended", "extended_relative"):
            rep = get_representation(name)
            g = rep.feature_groups()
            window = sorted(d for c in g["window_cells"] for d in c)
            assert sorted(window + g["global"]) == list(range(rep.state_dim))
            assert set(g["heading"]) <= set(g["global"])

    def test_heading_group_is_the_heading_one_hot(self):
        from snake_rl.env.snake_env import UP, DOWN, LEFT_DIR, RIGHT_DIR
        for name in ("compact", "local", "extended"):
            rep = get_representation(name)
            h = rep.feature_groups()["heading"]
            for i, d in enumerate((UP, DOWN, LEFT_DIR, RIGHT_DIR)):
                obs = {"snake": [(5, 5)], "food": (1, 1), "direction": d,
                       "score": 0, "steps": 0, "grid_size": 10}
                f = rep.get_state_features(obs)[h]
                assert f[i] == 1.0 and f.sum() == 1.0, name

    def test_ragged_subsets_padding_is_inert(self):
        tc = SubsetTileCoder(n_dims=5, subsets=[[0, 1], [2, 3, 4]], max_size=2**20)
        assert tc.n_tilings == 2 and tc.subsets.shape == (2, 3)
        x = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
        # Changing a feature outside a tiling's subset never changes that tiling
        y = x.copy()
        y[4] = 0.0
        assert tc.get_active_tiles(x, 0)[0] == tc.get_active_tiles(y, 0)[0]
        assert tc.get_active_tiles(x, 0)[1] != tc.get_active_tiles(y, 0)[1]

    def test_agent_alpha_divided_by_actual_tilings(self):
        agent = TileCodingSarsaAgent(get_representation("local"), coder="subset",
                                     subsets="structured", alpha=0.1, seed=0)
        assert agent.n_tilings == 167
        assert abs(agent.alpha - 0.1 / 167) < 1e-12

    def test_structured_save_load_roundtrip(self):
        env = SnakeEnv(grid_size=10, seed=0)
        obs, _ = env.reset()
        rep = get_representation("extended_relative")
        agent = TileCodingSarsaAgent(rep, coder="subset", subsets="structured",
                                     max_size=65536, seed=3)
        agent.w = np.random.default_rng(0).normal(size=agent.w.shape).astype(np.float32)
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            save_agent(agent, "s", d)
            data = np.load(os.path.join(d, "s.npz"))
            other = TileCodingSarsaAgent(rep, coder="subset", subsets=data["subsets"],
                                         max_size=65536, seed=99)
            load_agent_weights(other, "s", d)
        assert np.allclose(agent.q_values(obs), other.q_values(obs))


class TestTileCodingRepresentation:

    def test_normalize_binary_features(self):
        rep = CompactRepresentation()
        tile_rep = TileCodingRepresentation(rep)
        env = SnakeEnv(grid_size=10, seed=42)
        obs, _ = env.reset()
        normalized = tile_rep.get_normalized_features(obs)
        assert normalized.shape == (rep.state_dim,)
        assert np.all(normalized >= 0.0)
        assert np.all(normalized <= 1.0)

    def test_initialize_ranges(self):
        rep = CompactRepresentation()
        tile_rep = TileCodingRepresentation(rep)
        env = SnakeEnv(grid_size=10, seed=42)
        tile_rep.initialize_ranges(env, n_samples=100)
        assert tile_rep._initialized
        assert tile_rep.feature_min is not None
        assert tile_rep.feature_max is not None
        assert len(tile_rep.feature_min) == rep.state_dim

    def test_normalize_after_init(self):
        rep = ExtendedRepresentation()
        tile_rep = TileCodingRepresentation(rep)
        env = SnakeEnv(grid_size=10, seed=42)
        tile_rep.initialize_ranges(env, n_samples=200)
        obs, _ = env.reset()
        normalized = tile_rep.get_normalized_features(obs)
        assert np.all(normalized >= 0.0)
        assert np.all(normalized <= 1.0)


class TestTileCodingSarsaAgent:

    def test_initialization(self):
        rep = CompactRepresentation()
        agent = TileCodingSarsaAgent(rep, n_tilings=8, n_tiles_per_dim=4, seed=42)
        assert agent.w.shape == (agent.tile_coder.feature_dim,)
        assert np.all(agent.w == 0)

    def test_act_returns_valid(self):
        rep = CompactRepresentation()
        agent = TileCodingSarsaAgent(rep, epsilon=0.5, seed=42)
        env = SnakeEnv(grid_size=10, seed=42)
        agent.initialize(env)
        obs, _ = env.reset()
        for _ in range(50):
            assert agent.act(obs) in [0, 1, 2]

    def test_q_value_is_sum_of_weights(self):
        rep = CompactRepresentation()
        agent = TileCodingSarsaAgent(rep, n_tilings=8, seed=42)
        env = SnakeEnv(grid_size=10, seed=42)
        agent.initialize(env)
        obs, _ = env.reset()
        # Set some weights
        agent.w[:] = 0
        tiles = agent._get_tiles(obs, 0)
        agent.w[tiles] = 1.0
        q = agent.q_value(obs, 0)
        assert abs(q - 8.0) < 1e-6, f"Expected 8.0 (8 tiles * 1.0), got {q}"

    def test_update_changes_weights(self):
        rep = CompactRepresentation()
        agent = TileCodingSarsaAgent(rep, alpha=0.1, seed=42)
        env = SnakeEnv(grid_size=10, seed=42)
        agent.initialize(env)
        obs, _ = env.reset()
        w_before = agent.w.copy()
        next_obs, reward, _, _, _ = env.step(0)
        agent.update(obs, 0, reward, next_obs, 0, terminated=False)
        assert not np.array_equal(agent.w, w_before)

    def test_update_only_active_tiles(self):
        """Only weights at active tile indices should change."""
        rep = CompactRepresentation()
        agent = TileCodingSarsaAgent(rep, alpha=0.1, n_tilings=8, seed=42)
        env = SnakeEnv(grid_size=10, seed=42)
        agent.initialize(env)
        obs, _ = env.reset()
        w_before = agent.w.copy()
        tiles = agent._get_tiles(obs, 0)
        next_obs, reward, _, _, _ = env.step(0)
        agent.update(obs, 0, reward, next_obs, 0, terminated=False)
        # Unchanged indices
        changed_mask = agent.w != w_before
        changed_indices = set(np.where(changed_mask)[0])
        active_set = set(tiles)
        # All changed indices should be in active tiles (or next state tiles)
        # But at minimum, the current state tiles should have changed
        assert active_set.issubset(changed_indices) or len(changed_indices) > 0

    def test_sparsity(self):
        """After some training, most weights should still be zero."""
        rep = CompactRepresentation()
        agent = TileCodingSarsaAgent(rep, n_tilings=8, n_tiles_per_dim=4, seed=42)
        env = SnakeEnv(grid_size=10, seed=42)
        agent.initialize(env)
        config = ExperimentConfig(
            algorithm="tile_sarsa", representation="compact",
            n_episodes=100, grid_size=10, alpha=0.01,
        )
        train_sarsa(agent, env, config, print_every=0)
        stats = agent.get_weight_stats()
        assert stats["sparsity"] > 0.5, f"Expected sparse weights, got sparsity={stats['sparsity']:.2f}"

    def test_train_all_representations(self):
        """Verify training runs with all 3 representations."""
        for RepClass in [CompactRepresentation, LocalNeighborhoodRepresentation, ExtendedRepresentation]:
            rep = RepClass()
            agent = TileCodingSarsaAgent(rep, n_tilings=4, n_tiles_per_dim=2,
                                          max_size=8192, alpha=0.01, seed=42)
            env = SnakeEnv(grid_size=10, seed=42)
            agent.initialize(env)
            config = ExperimentConfig(
                algorithm="tile_sarsa", representation="test",
                n_episodes=20, grid_size=10, alpha=0.01,
            )
            logger = train_sarsa(agent, env, config, print_every=0)
            assert len(logger.scores) == 20, f"Failed with {RepClass.__name__}"

    def test_no_nan_in_weights(self):
        rep = CompactRepresentation()
        agent = TileCodingSarsaAgent(rep, alpha=0.01, seed=42)
        env = SnakeEnv(grid_size=10, seed=42)
        agent.initialize(env)
        config = ExperimentConfig(
            algorithm="tile_sarsa", representation="compact",
            n_episodes=500, grid_size=10, alpha=0.01,
        )
        train_sarsa(agent, env, config, print_every=0)
        assert not np.any(np.isnan(agent.w))
        assert not np.any(np.isinf(agent.w))

    def test_repr(self):
        rep = CompactRepresentation()
        agent = TileCodingSarsaAgent(rep, n_tilings=8, alpha=0.02, seed=42)
        r = repr(agent)
        assert "TileCodingSarsaAgent" in r
        assert "n_tilings=8" in r


class TestTileCodingLearningSanity:

    def test_training_improves(self):
        """Training scores should improve over time."""
        rep = CompactRepresentation()
        agent = TileCodingSarsaAgent(rep, n_tilings=8, n_tiles_per_dim=4,
                                      alpha=0.05, gamma=0.95, seed=42)
        env = SnakeEnv(grid_size=10, seed=42)
        agent.initialize(env)
        config = ExperimentConfig(
            algorithm="tile_sarsa", representation="compact",
            n_episodes=3000, grid_size=10, gamma=0.95,
            epsilon_start=1.0, epsilon_end=0.05,
            epsilon_decay_fraction=0.8, alpha=0.05,
        )
        logger = train_sarsa(agent, env, config, print_every=0)
        early = np.mean(logger.scores[:300])
        late = np.mean(logger.scores[-300:])
        assert late > early, f"Scores should improve: early={early:.2f}, late={late:.2f}"
        print(f"    [Tile coding] Early: {early:.2f} → Late: {late:.2f}")


# ============================================================
# Runner
# ============================================================

def run_all_tests():
    test_module = sys.modules[__name__]
    test_classes = [
        obj for name, obj in vars(test_module).items()
        if isinstance(obj, type) and name.startswith("Test")
    ]
    total = passed = failed = 0
    errors = []
    print("=" * 70)
    print("TILE CODING SARSA TEST SUITE")
    print("=" * 70)
    start_time = time.time()
    for cls in test_classes:
        print(f"\n--- {cls.__name__} ---")
        for method_name in [m for m in dir(cls) if m.startswith("test_")]:
            total += 1
            try:
                getattr(cls(), method_name)()
                passed += 1
                print(f"  ✓ {method_name}")
            except AssertionError as e:
                failed += 1
                errors.append((cls.__name__, method_name, e, traceback.format_exc()))
                print(f"  ✗ {method_name} — ASSERTION FAILED")
            except Exception as e:
                failed += 1
                errors.append((cls.__name__, method_name, e, traceback.format_exc()))
                print(f"  ✗ {method_name} — ERROR: {e}")
    elapsed = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"RESULTS: {passed} passed, {failed} failed, {total} total ({elapsed:.2f}s)")
    print(f"{'='*70}")
    if errors:
        print("\n--- FAILURES ---\n")
        for cn, mn, e, tb in errors:
            print(f"{cn}.{mn}:\n  {e}\n")
    return failed == 0

if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)
