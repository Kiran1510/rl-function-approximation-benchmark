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
    import torch
    from snake_rl.agents.tile_sarsa import TileCodingSarsaAgent
    from snake_rl.agents.neural_sarsa import NeuralSarsaAgent
    from snake_rl.agents.double_dqn import DoubleDQNAgent
    from snake_rl.vec import learners as L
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
        p = {**lrn.init(jax.random.PRNGKey(0), {}), "w": jnp.asarray(ref.w.reshape(3, 126))}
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
    def init(key, const):
        return {"b": jnp.asarray(values, jnp.float32), "target": jnp.array(jnp.nan, jnp.float32),
                "action": jnp.array(-1, jnp.int32), "ends": jnp.array(0, jnp.int32)}

    def qvals(p, phi):
        return p["b"]

    def update(p, phi, a, r, phi2, a2, term, key, active=True):
        target = r + 0.95 * p["b"][a2] * (1.0 - term.astype(jnp.float32))
        new = {**p, "b": p["b"].at[2].add(100.0), "target": target, "action": a}
        return jax.tree.map(lambda x, y: jnp.where(active, x, y), new, p)

    def episode_end(p, end=True):
        return {**p, "ends": p["ends"] + jnp.asarray(end, jnp.int32)}

    return Learner(init, qvals, update, episode_end) if HAS_JAX else None


class TestVecLoopSemantics:
    """The training loop follows the reference loop (snake_rl.agents.train)."""

    def _setup(self, **state_kw):
        init_one, step_one = make_trainer("compact", _probe_learner(), n_episodes=5,
                                          eps_start=0.0, eps_end=0.0, single=True)
        c = init_one(jax.random.PRNGKey(0), {})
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
        assert int(c2.params["ends"]) == 1                                # episode_end called once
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

    def test_finished_agents_frozen_for_every_learner(self):
        """A finished agent's parameters (incl. the DQN buffer) do not change."""
        if _skip():
            return
        for name, lrn in (("linear", L.linear(11, 0.01)[0]), ("nsarsa", L.neural_sarsa(11, 1e-3)),
                          ("dqn", L.double_dqn(11, 1e-3, min_buffer=1)),
                          ("subset", L.tile_subset(11, 0.1, 55)[0])):
            const = L.subset_tile_consts("compact", 0) if name == "subset" else {}
            init_one, step_one = make_trainer("compact", lrn, n_episodes=3, single=True)
            c = init_one(jax.random.PRNGKey(0), const)
            c = c._replace(episode=jnp.array(3, jnp.int32))
            c2, _ = step_one(c, None)
            same = jax.tree.map(lambda a, b: bool(jnp.all(a == b)), c2.params, c.params)
            assert all(jax.tree.leaves(same)), name


def _transitions(n_episodes=6, grid_size=12, seed=3):
    """(obs, a, r, obs2, a2, term) from reference games."""
    env = SnakeEnv(grid_size=grid_size, max_steps_factor=3, seed=seed)
    act = _policy(np.random.default_rng(7))
    out = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        a = act(obs)
        while not env.done:
            obs2, r, term, trunc, _ = env.step(a)
            a2 = 0 if term else act(obs2)
            out.append((obs, a, r, obs2, a2, term))
            obs, a = obs2, a2
    return out


def _jx(obs, rep):
    return FEATURES[rep][0](venv.from_obs(obs))


class TestVecTileCoders:

    def test_subset_tiles_and_updates_match_reference(self):
        if _skip():
            return
        for rep in ("compact_relative", "local", "extended_relative"):
            ref = TileCodingSarsaAgent(REPRESENTATIONS[rep](), coder="subset", subsets="structured",
                                       max_size=262_144, alpha=0.1, seed=4)
            lrn, tiles = L.tile_subset(REPRESENTATIONS[rep]().state_dim, 0.1, ref.n_tilings)
            p = lrn.init(jax.random.PRNGKey(0), L.subset_tile_consts(rep, seed=4))
            ref.w = np.random.default_rng(0).normal(0, 0.1, ref.w.shape).astype(np.float32)
            upd, tl = jax.jit(lrn.update), jax.jit(tiles)
            for obs, a, r, obs2, a2, term in _transitions(n_episodes=3):
                p = {**p, "w": jnp.asarray(ref.w)}
                phi = _jx(obs, rep)
                for b in range(3):
                    assert np.array_equal(np.asarray(tl(p, phi, b)), ref._get_tiles(obs, b))
                p = upd(p, phi, a, r, _jx(obs2, rep), a2, jnp.asarray(term), None)
                ref.update(obs, a, r, obs2, a2, term)
                assert np.allclose(np.asarray(p["w"]), ref.w, atol=1e-5)

    def test_numpy_style_duplicate_index_update(self):
        if _skip():
            return
        w = jnp.zeros(4, jnp.float32)
        out = L._tile_update(w, jnp.array([1, 1, 2]), 0.5, 2.0)
        ref = np.zeros(4, np.float32)
        ref[[1, 1, 2]] += 0.5 * 2.0
        assert np.allclose(np.asarray(out), ref)          # index 1 incremented once

    def test_python_tuple_hash_replicated(self):
        if _skip():
            return
        rng = np.random.default_rng(0)
        items = rng.integers(0, 5, size=(500, 130))
        got = np.asarray(L.py_tuple_hash_mod(jnp.asarray(items), 262_144))
        want = np.array([hash(tuple(int(v) for v in row)) % 262_144 for row in items])
        assert np.array_equal(got, want)

    def test_joint_tiles_and_updates_match_reference(self):
        if _skip():
            return
        for rep, n_tilings in (("compact", 8), ("extended", 4)):
            ref = TileCodingSarsaAgent(REPRESENTATIONS[rep](), coder="joint", n_tilings=n_tilings,
                                       max_size=262_144, alpha=0.05, seed=1)
            ref.initialize(SnakeEnv(grid_size=20, max_steps_factor=3, seed=1001))
            lrn, tiles = L.tile_joint(rep, REPRESENTATIONS[rep]().state_dim, 0.05, n_tilings)
            p = {"w": jnp.zeros(262_144, jnp.float32),
                 "fmin": jnp.asarray(ref.tile_rep.feature_min, jnp.float32),
                 "fmax": jnp.asarray(ref.tile_rep.feature_max, jnp.float32)}
            ref.w = np.random.default_rng(0).normal(0, 0.1, ref.w.shape).astype(np.float32)
            upd, tl = jax.jit(lrn.update), jax.jit(tiles)
            for obs, a, r, obs2, a2, term in _transitions(n_episodes=2):
                p = {**p, "w": jnp.asarray(ref.w)}
                phi = _jx(obs, rep)
                for b in range(3):
                    assert np.array_equal(np.asarray(tl(p, phi, b)), ref._get_tiles(obs, b))
                p = upd(p, phi, a, r, _jx(obs2, rep), a2, jnp.asarray(term), None)
                ref.update(obs, a, r, obs2, a2, term)
                assert np.allclose(np.asarray(p["w"]), ref.w, atol=1e-5)

    def test_sampled_normalization_like_reference(self):
        """Same sampling procedure as the reference initialize_ranges.

        Compact's features are binary and all observed, so its ranges are exact.
        For extended, the range ends are extremes of rare states (e.g. one window
        cell being a wall shows up in ~1% of walks), so they differ between seeds
        in the reference itself; the test compares the random walks instead.
        """
        if _skip():
            return
        ref = TileCodingSarsaAgent(REPRESENTATIONS["compact"](), coder="joint", n_tilings=4, seed=0)
        ref.initialize(SnakeEnv(grid_size=20, max_steps_factor=3, seed=1000))
        fmin, fmax = jax.jit(lambda k: L.sample_normalization(k, FEATURES["compact"][0]))(
            jax.random.PRNGKey(0))
        assert np.allclose(np.asarray(fmin), ref.tile_rep.feature_min)
        assert np.allclose(np.asarray(fmax), ref.tile_rep.feature_max)

        # Extended: walk extents (max distance of the head from the centre)
        env = SnakeEnv(grid_size=20, max_steps_factor=3, seed=1000)
        ref_d = []
        for _ in range(1000):
            obs, _ = env.reset()
            d = 0
            for _ in range(10):
                if env.done:
                    break
                obs, _, _, _, _ = env.step(env.rng.integers(3))
                d = max(d, abs(obs["snake"][0][0] - 10), abs(obs["snake"][0][1] - 10))
            ref_d.append(d)
        f_ext = FEATURES["extended"][0]

        def walk(k):
            kr, kk = jax.random.split(k)
            s = venv.reset(kr, 20)

            def stp(c, kk):
                s, done, d = c
                ka, ke = jax.random.split(kk)
                ns, _, t, tr, _ = venv.step(s, jax.random.randint(ka, (), 0, 3), ke, 1200)
                ok = ~done
                s = jax.tree.map(lambda x, y: jnp.where(ok, x, y), ns, s)
                d = jnp.where(ok, jnp.maximum(d, jnp.abs(ns.head - 10).max()), d)
                return (s, done | t | tr, d), None

            (_, _, d), _ = jax.lax.scan(stp, (s, jnp.array(False), jnp.array(0)),
                                        jax.random.split(kk, 10))
            return d

        jd = np.asarray(jax.jit(jax.vmap(walk))(jax.random.split(jax.random.PRNGKey(0), 1000)))
        assert abs(jd.mean() - np.mean(ref_d)) < 0.15
        assert abs((jd >= 7).mean() - np.mean(np.array(ref_d) >= 7)) < 0.03
        fmin, fmax = jax.jit(lambda k: L.sample_normalization(k, f_ext))(jax.random.PRNGKey(0))
        assert np.all(np.asarray(fmax) > np.asarray(fmin))


def _net_to_jax(qnet):
    layers = [m for m in qnet.net if isinstance(m, torch.nn.Linear)]
    return [(jnp.asarray(l.weight.detach().numpy()), jnp.asarray(l.bias.detach().numpy()))
            for l in layers]


def _opt_to_jax(optimizer, qnet):
    layers = [m for m in qnet.net if isinstance(m, torch.nn.Linear)]
    st = optimizer.state
    if not st:
        z = [(jnp.zeros_like(jnp.asarray(l.weight.detach().numpy())),
              jnp.zeros_like(jnp.asarray(l.bias.detach().numpy()))) for l in layers]
        return {"m": z, "v": z, "t": jnp.array(0, jnp.int32)}
    m = [(jnp.asarray(st[l.weight]["exp_avg"].numpy()), jnp.asarray(st[l.bias]["exp_avg"].numpy()))
         for l in layers]
    v = [(jnp.asarray(st[l.weight]["exp_avg_sq"].numpy()),
          jnp.asarray(st[l.bias]["exp_avg_sq"].numpy())) for l in layers]
    t = int(st[layers[0].weight]["step"])
    return {"m": m, "v": v, "t": jnp.array(t, jnp.int32)}


def _close(jnet, qnet, atol=1e-5):
    return all(np.allclose(np.asarray(w), tw, atol=atol) and np.allclose(np.asarray(b), tb, atol=atol)
               for (w, b), (tw, tb) in zip(jnet, [(x[0].numpy(), x[1].numpy()) for x in
                                                  [(l.weight.detach(), l.bias.detach()) for l in
                                                   qnet.net if isinstance(l, torch.nn.Linear)]]))


class TestVecNeural:

    def test_init_distribution_like_torch(self):
        if _skip():
            return
        net = L.mlp_init(jax.random.PRNGKey(0), (126, 256, 128, 3))
        for (w, b), fan_in in zip(net, (126, 256, 128)):
            bound = 1 / np.sqrt(fan_in)
            assert float(jnp.abs(w).max()) <= bound and float(jnp.abs(w).max()) > 0.95 * bound
            assert abs(float(w.std()) - bound / np.sqrt(3)) < 0.1 * bound

    def test_neural_sarsa_updates_match_reference(self):
        if _skip():
            return
        rep = "local_relative"
        ref = NeuralSarsaAgent(REPRESENTATIONS[rep](), alpha=3e-4, seed=0)
        lrn = L.neural_sarsa(113, 3e-4)
        upd = jax.jit(lrn.update)
        n = 0
        for obs, a, r, obs2, a2, term in _transitions(n_episodes=3):
            p = {"net": _net_to_jax(ref.q_net), "opt": _opt_to_jax(ref.optimizer, ref.q_net)}
            p = upd(p, _jx(obs, rep), a, r, _jx(obs2, rep), a2, jnp.asarray(term), None)
            ref.update(obs, a, r, obs2, a2, term)
            assert _close(p["net"], ref.q_net), f"step {n}"
            n += 1
        assert n > 50

    def test_double_dqn_batch_update_matches_reference(self):
        if _skip():
            return
        rep = "extended"
        trans = _transitions(n_episodes=10)[:200]
        ref = DoubleDQNAgent(REPRESENTATIONS[rep](), alpha=1e-3, seed=0, min_buffer_size=64)
        fixed = jnp.arange(64)
        lrn = L.double_dqn(126, 1e-3, min_buffer=64, sampler=lambda key, size: fixed)
        upd = jax.jit(lrn.update)
        p = lrn.init(jax.random.PRNGKey(0), {})
        p = {**p, "net": _net_to_jax(ref.q_net), "target": _net_to_jax(ref.target_net)}
        # The reference samples randomly; make it use the first 64 transitions, in order
        orig = ref.replay_buffer.sample
        ref.replay_buffer.sample = lambda bs: _first(ref.replay_buffer, bs)
        for k, (obs, a, r, obs2, a2, term) in enumerate(trans[:100]):
            p = {**p, "opt": _opt_to_jax(ref.optimizer, ref.q_net), "net": _net_to_jax(ref.q_net)}
            p = upd(p, _jx(obs, rep), a, r, _jx(obs2, rep), a2, jnp.asarray(term), None)
            ref.update(obs, a, r, obs2, a2, term)
            assert _close(p["net"], ref.q_net), f"transition {k}"
        ref.replay_buffer.sample = orig

    def test_double_dqn_target_sync_every_100_episodes(self):
        if _skip():
            return
        lrn = L.double_dqn(11, 1e-3)
        p = lrn.init(jax.random.PRNGKey(0), {})
        p = {**p, "net": jax.tree.map(lambda x: x + 1.0, p["net"])}
        end = jax.jit(lrn.episode_end)
        for i in range(1, 101):
            p = end(p)
            synced = all(bool(jnp.all(a == b)) for a, b in
                         zip(jax.tree.leaves(p["target"]), jax.tree.leaves(p["net"])))
            assert synced == (i == 100), i


def _first(buf, bs):
    items = list(buf.buffer)[:bs]
    s, a, r, s2, d = zip(*items)
    return (np.array(s, np.float32), np.array(a, np.int64), np.array(r, np.float32),
            np.array(s2, np.float32), np.array(d, np.float32))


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
