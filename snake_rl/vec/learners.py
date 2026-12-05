"""
The six learners of the study in JAX, matching the reference agents.

Interface (pure functions for one agent; the trainer vmaps them):
    init(key, const) -> params        const: per-agent constants (or {})
    qvals(params, phi) -> (3,)        action values from state features
    update(params, phi, a, r, phi2, a2, term, key, active=True) -> params
    episode_end(params, end=True) -> params   end: an episode just finished

`active` and `end` let the trainer freeze finished agents and run episode-end
logic without selecting between whole copies of an agent's parameters (which
for the DQN would copy its 50,000-transition replay buffer every step): each
learner masks only the entries it changes.

Reference behaviour reproduced (checked in tests/test_vec.py):
    - linear SARSA, SGD or Adam on a Huber loss
    - tile coding with the reference coders, including their exact hash
      functions (the joint coder hashes with CPython's tuple hash), so that
      trained weights load into the reference agents
    - "w[tiles] += x" adds once per distinct index, as NumPy does
    - neural SARSA and Double DQN with PyTorch's default initialisation, Adam,
      Huber (smooth L1) loss and gradient clipping to norm 5
Differences, all statistical rather than functional:
    - random numbers come from JAX, not NumPy/PyTorch
    - the DQN samples its mini-batch of 64 with replacement (the reference
      samples without replacement); with a 50,000-transition buffer this rarely
      matters, and early in training at most a handful of duplicates occur
"""

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from snake_rl.vec import env as venv
from snake_rl.vec.features import FEATURES

F32 = jnp.float32
U64 = jnp.uint64


class Learner(NamedTuple):
    init: Callable
    qvals: Callable
    update: Callable
    episode_end: Callable


def _identity(p, end=True):
    return p


def _select(cond, new, old):
    return jax.tree.map(lambda x, y: jnp.where(cond, x, y), new, old)


def _sarsa_target(qvals, p, r, phi2, a2, term, gamma):
    return r + gamma * qvals(p, phi2)[a2] * (1.0 - term.astype(F32))


# ------------------------------------------------------------------ linear

def linear(dim: int, alpha: float, gamma: float = 0.95, optimizer: str = "sgd") -> Learner:
    """Linear SARSA (reference LinearSarsaAgent). Weights (3, dim); row a is
    action a's block of the reference one-hot-stacked weight vector."""
    b1, b2, eps = 0.9, 0.999, 1e-8

    def init(key, const):
        w = 0.01 * jax.random.normal(key, (3, dim), F32)
        z = jnp.zeros_like(w)
        return {"w": w, "m": z, "v": z, "t": jnp.array(0, jnp.int32)}

    def qvals(p, phi):
        return p["w"] @ phi

    def step(p, phi, a, target):
        delta = target - p["w"][a] @ phi
        if optimizer == "sgd":
            return {**p, "w": p["w"].at[a].add((alpha * delta * phi).astype(F32))}
        g = jnp.zeros_like(p["w"]).at[a].set(-jnp.clip(delta, -1.0, 1.0) * phi)
        t = p["t"] + 1
        m = (b1 * p["m"] + (1 - b1) * g).astype(F32)
        v = (b2 * p["v"] + (1 - b2) * g * g).astype(F32)
        m_hat = m / (1 - b1 ** t)
        v_hat = v / (1 - b2 ** t)
        w = (p["w"] - alpha * m_hat / (jnp.sqrt(v_hat) + eps)).astype(F32)
        return {"w": w, "m": m, "v": v, "t": t}

    def update(p, phi, a, r, phi2, a2, term, key, active=True):
        return _select(active, step(p, phi, a, _sarsa_target(qvals, p, r, phi2, a2, term, gamma)), p)

    return Learner(init, qvals, update, _identity), step


def linear_learner(dim: int, alpha: float, optimizer: str = "sgd"):
    """Linear SARSA exposing update(params, phi, a, target), as used by the tests."""
    lrn, step = linear(dim, alpha, optimizer=optimizer)
    return Learner(lrn.init, lrn.qvals, step, _identity)


# ------------------------------------------------------------------ tile coding

def _tile_update(w, idx, alpha_eff, delta):
    # NumPy's w[idx] += x adds once per distinct index; .set reproduces that
    return w.at[idx].set(w[idx] + jnp.asarray(alpha_eff * delta, F32))


def subset_tile_consts(rep_name: str, seed: int, max_size: int = 262_144, n_tiles: int = 4) -> dict:
    """Per-agent constants of the reference SubsetTileCoder with structured subsets."""
    from snake_rl.agents.tile_sarsa import SubsetTileCoder, structured_subsets
    from snake_rl.representations.features import REPRESENTATIONS
    rep = REPRESENTATIONS[rep_name]()
    tc = SubsetTileCoder(n_dims=rep.state_dim, n_tiles_per_dim=n_tiles, max_size=max_size,
                         subsets=structured_subsets(rep.feature_groups(), seed=seed))
    return {"subsets": tc.subsets.astype(np.int64), "offsets": tc.offsets.astype(np.float64),
            "coord_mult": tc._coord_mult, "tiling_salt": tc._tiling_salt,
            "action_salt": tc._action_salt}


def tile_subset(dim: int, alpha: float, n_tilings: int, gamma: float = 0.95,
                max_size: int = 262_144, n_tiles: int = 4) -> Learner:
    """Reference TileCodingSarsaAgent(coder="subset"): fixed [0, 1] normalisation,
    the reference SubsetTileCoder's coordinates and 64-bit hash."""
    alpha_eff = alpha / n_tilings
    mix = U64(0x9E3779B97F4A7C15)

    def init(key, const):
        return {"w": jnp.zeros(max_size, F32), **const}

    def tiles(p, phi, a):
        x = jnp.clip(jnp.append(phi, F32(0.0))[p["subsets"]], 0.0, 1.0).astype(jnp.float64)
        coords = jnp.floor(x * n_tiles + p["offsets"]).astype(jnp.int64)
        h = (coords.astype(U64) + U64(1)) * p["coord_mult"]
        acc = h[:, 0]
        for j in range(1, h.shape[1]):
            acc = acc ^ h[:, j]
        acc = acc ^ p["tiling_salt"] ^ p["action_salt"][a]
        acc = (acc ^ (acc >> U64(31))) * mix
        acc = acc ^ (acc >> U64(29))
        return (acc % U64(max_size)).astype(jnp.int64)

    def qvals(p, phi):
        return jnp.stack([p["w"][tiles(p, phi, a)].sum() for a in range(3)])

    def update(p, phi, a, r, phi2, a2, term, key, active=True):
        target = _sarsa_target(qvals, p, r, phi2, a2, term, gamma)
        idx = tiles(p, phi, a)
        delta = jnp.where(active, target - p["w"][idx].sum(), 0.0)
        return {**p, "w": _tile_update(p["w"], idx, alpha_eff, delta)}

    learner = Learner(init, qvals, update, _identity)
    return learner, tiles


# CPython's tuple hash (Objects/tupleobject.c, xxHash-based since 3.8)
_XX1 = 11400714785074694791
_XX2 = 14029467366897019727
_XX5 = 2870177450012600261


def py_tuple_hash_mod(items, max_size: int):
    """hash(tuple(items)) % max_size for non-negative ints, as CPython computes it.
    items: (..., n) int64 array; the hash runs along the last axis."""
    n = items.shape[-1]
    acc = jnp.full(items.shape[:-1], _XX5, U64)
    for i in range(n):
        acc = acc + items[..., i].astype(U64) * U64(_XX2)
        acc = (acc << U64(31)) | (acc >> U64(33))
        acc = acc * U64(_XX1)
    acc = acc + U64(n ^ (_XX5 ^ 3527539))
    signed = jax.lax.bitcast_convert_type(acc, jnp.int64)
    signed = jnp.where(acc == U64((1 << 64) - 1), jnp.int64(1546275796), signed)
    return jnp.mod(signed, max_size)


def sample_normalization(key, feat, grid_size: int = 20, max_steps: int = 1200,
                         n_samples: int = 1000, n_steps: int = 10):
    """Reference TileCodingRepresentation.initialize_ranges: feature ranges from
    1,000 resets, each followed by up to 10 random steps (stopping at death)."""
    def one(k):
        k_reset, k_run = jax.random.split(k)
        s = venv.reset(k_reset, grid_size)

        def stp(carry, kk):
            s, done = carry
            k_a, k_env = jax.random.split(kk)
            a = jax.random.randint(k_a, (), 0, 3)
            ns, _, term, trunc, _ = venv.step(s, a, k_env, max_steps)
            valid = ~done
            s = jax.tree.map(lambda x, y: jnp.where(valid, x, y), ns, s)
            return (s, done | term | trunc), (feat(ns), valid)

        _, (fs, valid) = jax.lax.scan(stp, (s, jnp.array(False)), jax.random.split(k_run, n_steps))
        return feat(s), fs, valid

    f0, fs, valid = jax.vmap(one)(jax.random.split(key, n_samples))
    big = jnp.float32(np.inf)
    fmin = jnp.minimum(f0.min(0), jnp.where(valid[..., None], fs, big).min((0, 1)))
    fmax = jnp.maximum(f0.max(0), jnp.where(valid[..., None], fs, -big).max((0, 1)))
    fmin = (fmin - F32(0.01)).astype(F32)
    fmax = (fmax + F32(0.01)).astype(F32)
    ranges = fmax - fmin
    ranges = jnp.where(ranges < 1e-6, F32(1.0), ranges)
    return fmin, (fmin + ranges).astype(F32)


def tile_joint(rep_name: str, dim: int, alpha: float, n_tilings: int, gamma: float = 0.95,
               max_size: int = 262_144, n_tiles: int = 4) -> Learner:
    """Reference TileCodingSarsaAgent(coder="joint"): sampled normalisation, one
    joint tiling over all dimensions with uniform offsets, CPython tuple hash."""
    alpha_eff = alpha / n_tilings
    feat = FEATURES[rep_name][0]
    offsets = np.array([[t / n_tilings / n_tiles] * dim for t in range(n_tilings)], np.float64)

    def init(key, const):
        fmin, fmax = sample_normalization(key, feat)
        return {"w": jnp.zeros(max_size, F32), "fmin": fmin, "fmax": fmax}

    def tiles(p, phi, a):
        x = jnp.clip((phi - p["fmin"]) / (p["fmax"] - p["fmin"]), 0.0, 1.0).astype(jnp.float64)
        shifted = jnp.clip(x[None, :] + offsets, 0.0, 0.9999)
        coords = (shifted * n_tiles).astype(jnp.int64)                     # (n_tilings, dim)
        head = jnp.stack([jnp.arange(n_tilings), jnp.full(n_tilings, a)], axis=1)
        return py_tuple_hash_mod(jnp.concatenate([head, coords], axis=1), max_size)

    def qvals(p, phi):
        return jnp.stack([p["w"][tiles(p, phi, a)].sum() for a in range(3)])

    def update(p, phi, a, r, phi2, a2, term, key, active=True):
        target = _sarsa_target(qvals, p, r, phi2, a2, term, gamma)
        idx = tiles(p, phi, a)
        delta = jnp.where(active, target - p["w"][idx].sum(), 0.0)
        return {**p, "w": _tile_update(p["w"], idx, alpha_eff, delta)}

    return Learner(init, qvals, update, _identity), tiles


# ------------------------------------------------------------------ neural networks

def mlp_init(key, dims):
    """PyTorch nn.Linear default init: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for W and b."""
    params = []
    for fan_in, fan_out in zip(dims[:-1], dims[1:]):
        key, kw, kb = jax.random.split(key, 3)
        bound = 1.0 / np.sqrt(fan_in)
        params.append((jax.random.uniform(kw, (fan_out, fan_in), F32, -bound, bound),
                       jax.random.uniform(kb, (fan_out,), F32, -bound, bound)))
    return params


def mlp(params, x):
    for i, (w, b) in enumerate(params):
        x = x @ w.T + b
        if i < len(params) - 1:
            x = jax.nn.relu(x)
    return x


def huber(x):
    """torch smooth_l1_loss with beta = 1 (elementwise)."""
    ax = jnp.abs(x)
    return jnp.where(ax < 1.0, 0.5 * x * x, ax - 0.5)


def clip_by_global_norm(grads, max_norm=5.0):
    """torch.nn.utils.clip_grad_norm_."""
    leaves = jax.tree.leaves(grads)
    total = jnp.sqrt(sum(jnp.sum(g.astype(F32) ** 2) for g in leaves))
    coef = jnp.minimum(max_norm / (total + 1e-6), 1.0)
    return jax.tree.map(lambda g: (g * coef).astype(F32), grads)


def adam_init(params):
    z = jax.tree.map(jnp.zeros_like, params)
    return {"m": z, "v": z, "t": jnp.array(0, jnp.int32)}


def adam_step(params, grads, state, lr, b1=0.9, b2=0.999, eps=1e-8):
    """torch.optim.Adam with default settings."""
    t = state["t"] + 1
    m = jax.tree.map(lambda m, g: (b1 * m + (1 - b1) * g).astype(F32), state["m"], grads)
    v = jax.tree.map(lambda v, g: (b2 * v + (1 - b2) * g * g).astype(F32), state["v"], grads)
    bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
    new = jax.tree.map(
        lambda p, m, v: (p - (lr / bc1) * m / (jnp.sqrt(v) / jnp.sqrt(bc2) + eps)).astype(F32),
        params, m, v)
    return new, {"m": m, "v": v, "t": t}


def neural_sarsa(dim: int, alpha: float, gamma: float = 0.95, hidden=(256, 128)) -> Learner:
    """Reference NeuralSarsaAgent: one Adam step per transition on the Huber loss
    of q(S, A) against R + gamma q(S', A'), no replay, no target network."""
    dims = (dim, *hidden, 3)

    def init(key, const):
        net = mlp_init(key, dims)
        return {"net": net, "opt": adam_init(net)}

    def qvals(p, phi):
        return mlp(p["net"], phi)

    def update(p, phi, a, r, phi2, a2, term, key, active=True):
        target = jax.lax.stop_gradient(_sarsa_target(qvals, p, r, phi2, a2, term, gamma))
        grads = jax.grad(lambda net: huber(mlp(net, phi)[a] - target))(p["net"])
        net, opt = adam_step(p["net"], clip_by_global_norm(grads), p["opt"], alpha)
        return _select(active, {"net": net, "opt": opt}, p)

    return Learner(init, qvals, update, _identity)


def double_dqn(dim: int, alpha: float, gamma: float = 0.95, hidden=(256, 128),
               capacity: int = 50_000, batch_size: int = 64, min_buffer: int = 1_000,
               target_every: int = 100, sampler: Callable = None) -> Learner:
    """Reference DoubleDQNAgent: replay buffer, one mini-batch Adam step per
    environment step once the buffer holds min_buffer transitions, Double-Q
    target (online network chooses, target network scores), hard target copy
    every target_every episodes. sampler(key, size) -> batch indices; by default
    uniform with replacement (tests pass a fixed batch)."""
    dims = (dim, *hidden, 3)
    if sampler is None:
        sampler = lambda key, size: jax.random.randint(key, (batch_size,), 0, size)

    def init(key, const):
        net = mlp_init(key, dims)
        return {
            "net": net, "target": net, "opt": adam_init(net),
            "buf_s": jnp.zeros((capacity, dim), F32), "buf_s2": jnp.zeros((capacity, dim), F32),
            "buf_a": jnp.zeros(capacity, jnp.int32), "buf_r": jnp.zeros(capacity, F32),
            "buf_d": jnp.zeros(capacity, F32),
            "ptr": jnp.array(0, jnp.int32), "size": jnp.array(0, jnp.int32),
            "episodes": jnp.array(0, jnp.int32),
        }

    def qvals(p, phi):
        return mlp(p["net"], phi)

    def update(p, phi, a, r, phi2, a2, term, key, active=True):
        i = p["ptr"]
        put = lambda buf, x: buf.at[i].set(jnp.where(active, x, buf[i]))
        p = {**p, "buf_s": put(p["buf_s"], phi), "buf_s2": put(p["buf_s2"], phi2),
             "buf_a": put(p["buf_a"], a), "buf_r": put(p["buf_r"], r),
             "buf_d": put(p["buf_d"], term.astype(F32)),
             "ptr": jnp.where(active, (i + 1) % capacity, i),
             "size": jnp.where(active, jnp.minimum(p["size"] + 1, capacity), p["size"])}

        def learn(p):
            idx = sampler(key, p["size"])
            s, s2 = p["buf_s"][idx], p["buf_s2"][idx]
            acts, rews, dones = p["buf_a"][idx], p["buf_r"][idx], p["buf_d"][idx]
            next_a = jnp.argmax(mlp(p["net"], s2), axis=1)
            next_q = jnp.take_along_axis(mlp(p["target"], s2), next_a[:, None], 1)[:, 0]
            targets = jax.lax.stop_gradient(rews + gamma * next_q * (1.0 - dones))

            def loss(net):
                q = jnp.take_along_axis(mlp(net, s), acts[:, None], 1)[:, 0]
                return huber(q - targets).mean()

            net, opt = adam_step(p["net"], clip_by_global_norm(jax.grad(loss)(p["net"])),
                                 p["opt"], alpha)
            return net, opt

        # Only the network and optimizer state are selected (never the buffers)
        net, opt = learn(p)
        do = active & (p["size"] >= min_buffer)
        return {**p, "net": _select(do, net, p["net"]), "opt": _select(do, opt, p["opt"])}

    def episode_end(p, end=True):
        n = p["episodes"] + jnp.asarray(end, jnp.int32)
        sync = end & ((n % target_every) == 0)
        return {**p, "episodes": n, "target": _select(sync, p["net"], p["target"])}

    return Learner(init, qvals, update, episode_end)
