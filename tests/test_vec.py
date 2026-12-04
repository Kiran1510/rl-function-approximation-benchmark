"""
Equivalence tests for the vectorized (JAX) implementation in snake_rl.vec.

The JAX environment and features must reproduce the reference implementation
exactly, apart from where new food appears (a different random generator).
Skipped when JAX is not installed.

Run with: python tests/test_vec.py   (or pytest)
"""

import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
except ImportError:
    HAS_JAX = False

from snake_rl.env.snake_env import SnakeEnv
from snake_rl.agents.baselines import GreedyHeuristicAgent
from snake_rl.representations.features import REPRESENTATIONS

from snake_rl.agents.linear_sarsa import LinearSarsaAgent
from snake_rl.utils.experiment import ExperimentConfig, get_epsilon

if HAS_JAX:
    from snake_rl.vec import env as venv
    from snake_rl.vec.features import FEATURES
    from snake_rl.vec.train import Learner, epsilon, linear_learner, make_trainer

REP_NAMES = ("compact", "compact_relative", "local", "local_relative",
             "extended", "extended_relative")


def _policy(rng):
    """Half greedy heuristic, half random: eats often (long snakes) and still dies."""
    greedy = GreedyHeuristicAgent()
    return lambda obs: int(greedy.act(obs)) if rng.random() < 0.5 else int(rng.integers(3))


def _states(n_episodes=12, grid_size=12, seed=5, policy_seed=0):
    """Observations and actions from reference games, including long snakes."""
    env = SnakeEnv(grid_size=grid_size, max_steps_factor=3, seed=seed)
    act = _policy(np.random.default_rng(policy_seed))
    out = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        while not env.done:
            a = act(obs)
            out.append((obs, a))
            obs, _, _, _, _ = env.step(a)
    return out


def _skip():
    if not HAS_JAX:
        print("    (JAX not installed: skipped)")
        return True
    return False


class TestVecFeatures:

    def test_features_match_reference_exactly(self):
        if _skip():
            return
        states = _states()
        jitted = {n: jax.jit(FEATURES[n][0]) for n in REP_NAMES}
        for name in REP_NAMES:
            ref = REPRESENTATIONS[name]()
            assert FEATURES[name][1] == ref.state_dim
            for obs, _ in states:
                a = ref.get_state_features(obs)
                b = np.asarray(jitted[name](venv.from_obs(obs)))
                assert a.shape == b.shape, name
                assert np.allclose(a, b, atol=1e-6), (name, np.nonzero(~np.isclose(a, b))[0])

    def test_features_on_full_size_grid(self):
        if _skip():
            return
        for obs, _ in _states(n_episodes=4, grid_size=20, seed=9):
            for name in REP_NAMES:
                a = REPRESENTATIONS[name]().get_state_features(obs)
                b = np.asarray(FEATURES[name][0](venv.from_obs(obs)))
                assert np.allclose(a, b, atol=1e-6), name


class TestVecEnv:

    def test_reset_matches_reference_start(self):
        if _skip():
            return
        s = venv.reset(jax.random.PRNGKey(0), 20)
        ref_env = SnakeEnv(grid_size=20, seed=0)
        obs, _ = ref_env.reset()
        assert venv.to_snake_set(s) == set(map(tuple, obs["snake"]))
        assert tuple(np.asarray(s.head)) == obs["snake"][0]
        assert tuple(np.asarray(s.direction)) == obs["direction"]
        assert int(s.grid[tuple(np.asarray(s.food))]) == 0        # food on an empty cell

    def test_step_matches_reference(self):
        """From every reference state, one JAX step gives the same snake, heading,
        reward, termination, truncation and cause as the reference step."""
        if _skip():
            return
        step = jax.jit(venv.step, static_argnames="max_steps")
        env = SnakeEnv(grid_size=12, max_steps_factor=3, seed=5)
        act = _policy(np.random.default_rng(1))
        key = jax.random.PRNGKey(0)
        checked = ate = died = 0
        for _ in range(12):
            obs, _ = env.reset()
            while not env.done:
                a = act(obs)
                s = venv.from_obs(obs)
                key, k = jax.random.split(key)
                ns, r, term, trunc, cause = step(s, a, k, max_steps=env.max_steps)
                obs2, r_ref, term_ref, trunc_ref, info = env.step(a)
                assert np.isclose(float(r), r_ref)
                assert bool(term) == term_ref and bool(trunc) == trunc_ref
                if term_ref or trunc_ref:
                    assert venv.CAUSE_NAMES[int(cause)] == info["cause"]
                assert venv.to_snake_set(ns) == set(map(tuple, obs2["snake"]))
                assert tuple(np.asarray(ns.head)) == tuple(obs2["snake"][0])
                assert tuple(np.asarray(ns.direction)) == tuple(obs2["direction"])
                assert int(ns.length) == len(obs2["snake"])
                assert int(ns.steps) == obs2["steps"] and int(ns.score) == obs2["score"]
                # body timers: head holds the length, tail holds 1
                assert int(ns.grid[tuple(np.asarray(ns.head))]) == len(obs2["snake"])
                if r_ref == 10.0:   # new food: random, but must be on an empty cell
                    ate += 1
                    assert tuple(np.asarray(ns.food)) not in venv.to_snake_set(ns)
                else:
                    assert tuple(np.asarray(ns.food)) == tuple(obs2["food"])
                died += term_ref
                checked += 1
                obs = obs2
        assert checked > 300 and ate > 20 and died > 5, (checked, ate, died)

    def test_food_is_uniform_over_empty_cells(self):
        if _skip():
            return
        s = venv.reset(jax.random.PRNGKey(0), 6)
        keys = jax.random.split(jax.random.PRNGKey(1), 6000)
        foods = np.asarray(jax.vmap(lambda k: venv._place_food(k, s.grid))(keys))
        cells, counts = np.unique(foods, axis=0, return_counts=True)
        assert len(cells) == 36 - 3                            # every empty cell, no body cell
        assert counts.min() > 0.6 * 6000 / 33 and counts.max() < 1.4 * 6000 / 33

    def test_truncation(self):
        if _skip():
            return
        s = venv.reset(jax.random.PRNGKey(0), 20)._replace(steps=jnp.array(9, jnp.int32))
        s = s._replace(food=jnp.array([0, 0], jnp.int32))
        _, r, term, trunc, cause = venv.step(s, 0, jax.random.PRNGKey(1), max_steps=10)
        assert bool(trunc) and not bool(term) and int(cause) == venv.CAUSE_MAX_STEPS


class TestVecLinearUpdates:
    """The JAX linear learners make exactly the reference agents' updates.

    Each update starts from the reference agent's exact state (weights, and Adam
    moments), so the comparison is per step. Comparing after many accumulated
    updates is not meaningful for Adam: on an entry's first non-zero gradient it
    moves by a full step size in the gradient's direction, so a near-zero TD error
    whose sign differs by float rounding moves that weight by +-alpha. PyTorch's
    Adam behaves the same way.
    """

    def _compare(self, rep_name, optimizer, alpha):
        ref_rep = REPRESENTATIONS[rep_name]()
        ref = LinearSarsaAgent(ref_rep, alpha=alpha, gamma=0.95, seed=0, optimizer=optimizer)
        d = ref_rep.state_dim
        lrn = linear_learner(d, alpha, optimizer)
        upd = jax.jit(lrn.update)
        feat = FEATURES[rep_name][0]
        env = SnakeEnv(grid_size=12, max_steps_factor=3, seed=3)
        act = _policy(np.random.default_rng(2))
        n = 0
        for _ in range(8):
            obs, _ = env.reset()
            a = act(obs)
            while not env.done:
                obs2, r, term, trunc, _ = env.step(a)
                a2 = 0 if term else act(obs2)
                p = {"w": jnp.asarray(ref.w.reshape(3, d)), "m": jnp.asarray(ref._m.reshape(3, d)),
                     "v": jnp.asarray(ref._v.reshape(3, d)), "t": jnp.array(ref._t, jnp.int32)}
                q2 = float(lrn.qvals(p, feat(venv.from_obs(obs2)))[a2])
                target = r + (0.0 if term else 0.95 * q2)
                p = upd(p, feat(venv.from_obs(obs)), a, target)
                ref.update(obs, a, r, obs2, a2, term)
                assert np.allclose(ref.w.reshape(3, d), np.asarray(p["w"]), atol=1e-6, rtol=1e-5)
                if optimizer == "adam":
                    assert np.allclose(ref._v.reshape(3, d), np.asarray(p["v"]), atol=1e-9, rtol=1e-4)
                obs, a, n = obs2, a2, n + 1
        assert n > 100

    def test_sgd_matches_reference(self):
        if _skip():
            return
        for rep in ("compact_relative", "extended"):
            self._compare(rep, "sgd", 0.01)

    def test_adam_matches_reference(self):
        if _skip():
            return
        for rep in ("compact", "local_relative"):
            self._compare(rep, "adam", 0.001)

    def test_sgd_matches_reference_over_many_updates(self):
        """Plain SGD has no such sign sensitivity: weights stay equal over a whole run."""
        if _skip():
            return
        ref_rep = REPRESENTATIONS["extended"]()
        ref = LinearSarsaAgent(ref_rep, alpha=0.01, seed=0)
        lrn = linear_learner(126, 0.01)
        p = {**lrn.init(jax.random.PRNGKey(0)), "w": jnp.asarray(ref.w.reshape(3, 126))}
        upd, feat = jax.jit(lrn.update), FEATURES["extended"][0]
        env = SnakeEnv(grid_size=12, max_steps_factor=3, seed=3)
        act = _policy(np.random.default_rng(2))
        for _ in range(8):
            obs, _ = env.reset()
            a = act(obs)
            while not env.done:
                obs2, r, term, trunc, _ = env.step(a)
                a2 = 0 if term else act(obs2)
                q2 = float(lrn.qvals(p, feat(venv.from_obs(obs2)))[a2])
                p = upd(p, feat(venv.from_obs(obs)), a, r + (0.0 if term else 0.95 * q2))
                ref.update(obs, a, r, obs2, a2, term)
                obs, a = obs2, a2
        assert np.allclose(ref.w.reshape(3, 126), np.asarray(p["w"]), atol=1e-5, rtol=1e-4)


def _probe_learner(values=(1.0, 5.0, 3.0)):
    """Action values are fixed numbers (ignoring the features). An update records
    the target and action it received and then makes action 2 the best."""
    def init(key):
        return {"b": jnp.asarray(values, jnp.float32), "target": jnp.array(jnp.nan),
                "action": jnp.array(-1, jnp.int32)}

    def qvals(p, phi):
        return p["b"]

    def update(p, phi, a, target):
        return {"b": p["b"].at[2].add(100.0), "target": target, "action": a}

    return Learner(init, qvals, update) if HAS_JAX else None


class TestVecLoopSemantics:
    """The training loop follows the reference loop (snake_rl.agents.train)."""

    def _setup(self, **state_kw):
        init_one, step_one = make_trainer("compact", _probe_learner(), n_episodes=5,
                                          eps_start=0.0, eps_end=0.0, single=True)
        c = init_one(jax.random.PRNGKey(0))
        st = c.state._replace(**{k: jnp.asarray(v, jnp.int32) for k, v in state_kw.items()})
        return c._replace(state=st, action=jnp.array(0, jnp.int32)), step_one

    def test_epsilon_schedule_matches_reference(self):
        if _skip():
            return
        cfg = ExperimentConfig(algorithm="x", representation="compact", n_episodes=20_000)
        for ep in (0, 1, 500, 7999, 15999, 16000, 19999):
            assert abs(float(epsilon(ep, 20_000)) - get_epsilon(ep, cfg)) < 1e-6

    def test_next_action_uses_pre_update_values(self):
        """Mid-episode, A' is chosen before the update: best action 1, not 2."""
        if _skip():
            return
        c, step = self._setup(food=[0, 0])
        c2, _ = step(c, None)
        assert int(c2.action) == 1 and int(c2.params["action"]) == 0
        assert np.isclose(float(c2.params["target"]), -0.1 + 0.95 * 5.0)   # R + gamma q(S', A')
        assert int(c2.episode) == 0

    def test_truncation_bootstraps(self):
        if _skip():
            return
        c, step = self._setup(food=[0, 0], steps=1199)
        c2, _ = step(c, None)
        assert np.isclose(float(c2.params["target"]), -0.1 + 0.95 * 5.0)
        assert int(c2.episode) == 1
        assert int(c2.causes[0]) == venv.CAUSE_MAX_STEPS and int(c2.steps[0]) == 1200

    def test_death_does_not_bootstrap(self):
        if _skip():
            return
        # Head at the right edge, facing right: going straight hits the wall
        grid = np.zeros((20, 20), np.int32)
        grid[19, 10], grid[18, 10], grid[17, 10] = 3, 2, 1
        c, step = self._setup(grid=grid, head=[19, 10], food=[0, 0])
        c2, _ = step(c, None)
        assert np.isclose(float(c2.params["target"]), -10.0)
        assert int(c2.causes[0]) == venv.CAUSE_WALL and int(c2.episode) == 1

    def test_next_episode_starts_with_updated_values(self):
        """After an episode ends, the first action uses the updated values (action 2)."""
        if _skip():
            return
        c, step = self._setup(food=[0, 0], steps=1199)
        c2, _ = step(c, None)
        assert int(c2.action) == 2
        assert int(c2.state.steps) == 0 and int(c2.state.length) == 3     # fresh game
        assert float(c2.ep_reward) == 0.0

    def test_episode_log(self):
        if _skip():
            return
        c, step = self._setup(food=[0, 0], steps=1199, score=7)
        c = c._replace(ep_reward=jnp.array(12.5, jnp.float32))
        c2, _ = step(c, None)
        assert int(c2.scores[0]) == 7 and np.isclose(float(c2.rewards[0]), 12.4)

    def test_finished_agent_is_frozen(self):
        if _skip():
            return
        c, step = self._setup(food=[0, 0])
        c = c._replace(episode=jnp.array(5, jnp.int32))
        c2, _ = step(c, None)
        same = jax.tree.map(lambda a, b: bool(jnp.all(a == b) | jnp.all(jnp.isnan(a) & jnp.isnan(b))),
                            c2._replace(key=c.key), c)
        assert all(jax.tree.leaves(same))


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
