"""
Vectorized training of online SARSA agents in JAX.

Many independent agents (seeds, and optionally step sizes) are trained in
lockstep: each agent plays its own game and makes exactly the online SARSA
updates the reference trainer (snake_rl.agents.train) makes, in the same
order. Only the bookkeeping is batched, with jax.vmap over agents and
jax.lax.scan over steps, so no agent sees another agent's data.

Per step, for one agent (as in the reference loop):
    1. take A in S, observe R, S'
    2. choose A' epsilon-greedily in S' with the current weights
    3. update with target R + gamma * q(S', A'), or R if S' is terminal
       (truncation still bootstraps)
    4. at the end of an episode, log it, move to the next episode's epsilon,
       reset, and choose the first action with the updated weights

A learner is a set of pure functions for one agent:
    init(key) -> params
    qvals(params, phi) -> (3,) action values
    update(params, phi, action, target) -> params
"""

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from snake_rl.vec import env as venv
from snake_rl.vec.features import FEATURES


class Learner(NamedTuple):
    init: Callable
    qvals: Callable
    update: Callable


# ------------------------------------------------------------------ learners

def linear_learner(dim: int, alpha: float, optimizer: str = "sgd") -> Learner:
    """Linear SARSA. Weights (3, dim): row a is action a's block of the reference
    agent's one-hot-stacked weight vector. Initial weights ~ N(0, 0.01^2), as in
    the reference. optimizer="adam": Adam (PyTorch defaults) on a Huber loss."""
    b1, b2, eps = 0.9, 0.999, 1e-8

    def init(key):
        w = 0.01 * jax.random.normal(key, (3, dim), jnp.float32)
        z = jnp.zeros_like(w)
        return {"w": w, "m": z, "v": z, "t": jnp.array(0, jnp.int32)}

    def qvals(p, phi):
        return p["w"] @ phi

    def update(p, phi, a, target):
        delta = target - p["w"][a] @ phi
        if optimizer == "sgd":
            return {**p, "w": p["w"].at[a].add(alpha * delta * phi)}
        g = jnp.zeros_like(p["w"]).at[a].set(-jnp.clip(delta, -1.0, 1.0) * phi)
        t = p["t"] + 1
        m = b1 * p["m"] + (1 - b1) * g
        v = b2 * p["v"] + (1 - b2) * g * g
        m_hat = m / (1 - b1 ** t)
        v_hat = v / (1 - b2 ** t)
        return {"w": p["w"] - alpha * m_hat / (jnp.sqrt(v_hat) + eps), "m": m, "v": v, "t": t}

    return Learner(init, qvals, update)


# ------------------------------------------------------------------ training loop

class Carry(NamedTuple):
    state: venv.EnvState
    phi: jnp.ndarray
    action: jnp.ndarray
    params: dict
    key: jnp.ndarray
    episode: jnp.ndarray
    ep_reward: jnp.ndarray
    scores: jnp.ndarray
    steps: jnp.ndarray
    rewards: jnp.ndarray
    causes: jnp.ndarray


def epsilon(episode, n_episodes, start=1.0, end=0.01, decay_fraction=0.8):
    """Linear decay over the first decay_fraction of episodes, as get_epsilon."""
    decay = int(n_episodes * decay_fraction)
    frac = episode / decay
    return jnp.where(episode >= decay, end, start + frac * (end - start))


def act(learner, params, phi, eps, key):
    """Epsilon-greedy with random tie-breaking among maximal values."""
    k1, k2, k3 = jax.random.split(key, 3)
    q = learner.qvals(params, phi)
    best = jnp.abs(q - q.max()) < 1e-8
    greedy = jax.random.categorical(k1, jnp.where(best, 0.0, -jnp.inf))
    random = jax.random.randint(k2, (), 0, 3)
    return jnp.where(jax.random.uniform(k3) < eps, random, greedy).astype(jnp.int32)


def make_trainer(rep: str, learner: Learner, n_episodes: int, gamma: float = 0.95,
                 grid_size: int = 20, max_steps_factor: int = 3, chunk: int = 4096,
                 eps_start: float = 1.0, eps_end: float = 0.01, decay_fraction: float = 0.8,
                 single: bool = False):
    """Returns (init_fn, run_chunk_fn) for a batch of agents.

    init_fn(keys) -> Carry for len(keys) agents.
    run_chunk_fn(carry) -> carry after `chunk` more steps per agent (agents that
    have finished all episodes stay frozen).
    With single=True, returns the unbatched, unjitted (init_one, step_one) instead
    (used by the tests).
    """
    feat = FEATURES[rep][0]
    max_steps = max_steps_factor * grid_size * grid_size
    sched = lambda ep: epsilon(ep, n_episodes, eps_start, eps_end, decay_fraction)

    def init_one(key):
        k_env, k_par, k_act, k_run = jax.random.split(key, 4)
        state = venv.reset(k_env, grid_size)
        params = learner.init(k_par)
        phi = feat(state)
        a = act(learner, params, phi, sched(0), k_act)
        z = jnp.zeros(n_episodes)
        return Carry(state, phi, a, params, k_run, jnp.array(0, jnp.int32),
                     jnp.array(0.0, jnp.float32), z.astype(jnp.int32), z.astype(jnp.int32),
                     z.astype(jnp.float32), z.astype(jnp.int32))

    def step_one(c: Carry, _):
        active = c.episode < n_episodes
        key, k_env, k_act, k_reset, k_act0 = jax.random.split(c.key, 5)
        eps = sched(c.episode)

        ns, r, term, trunc, cause = venv.step(c.state, c.action, k_env, max_steps)
        phi2 = feat(ns)
        a2 = act(learner, c.params, phi2, eps, k_act)
        q_next = learner.qvals(c.params, phi2)[a2]
        target = r + gamma * q_next * (1.0 - term.astype(jnp.float32))
        params = learner.update(c.params, c.phi, c.action, target)
        ep_reward = c.ep_reward + r
        end = term | trunc

        # End of episode: log, reset, first action of the next episode.
        # Logs are written in place at this episode's index (O(1) per step).
        i = jnp.minimum(c.episode, n_episodes - 1)
        log = end & active
        scores = c.scores.at[i].set(jnp.where(log, ns.score, c.scores[i]))
        steps = c.steps.at[i].set(jnp.where(log, ns.steps, c.steps[i]))
        rewards = c.rewards.at[i].set(jnp.where(log, ep_reward, c.rewards[i]))
        causes = c.causes.at[i].set(jnp.where(log, cause, c.causes[i]))
        episode = c.episode + end.astype(jnp.int32)
        s0 = venv.reset(k_reset, grid_size)
        phi0 = feat(s0)
        a0 = act(learner, params, phi0, sched(episode), k_act0)

        pick = lambda new_ep, cont: jax.tree.map(lambda x, y: jnp.where(end, x, y), new_ep, cont)
        moving = (pick(s0, ns), pick(phi0, phi2), pick(a0, a2), params, key, episode,
                  jnp.where(end, 0.0, ep_reward))
        frozen = (c.state, c.phi, c.action, c.params, c.key, c.episode, c.ep_reward)
        # Agents that have finished every episode do not change
        kept = jax.tree.map(lambda x, y: jnp.where(active, x, y), moving, frozen)
        return Carry(*kept, scores=scores, steps=steps, rewards=rewards, causes=causes), None

    def run_chunk_one(c):
        c, _ = jax.lax.scan(step_one, c, None, length=chunk)
        return c

    if single:
        return init_one, step_one
    return jax.jit(jax.vmap(init_one)), jax.jit(jax.vmap(run_chunk_one))


def train(rep: str, learner: Learner, seeds, n_episodes: int = 20_000, chunk: int = 4096,
          progress: Callable = None, **kw):
    """Train one agent per seed in lockstep. Returns the final Carry (batched)."""
    init_fn, run_fn = make_trainer(rep, learner, n_episodes, chunk=chunk, **kw)
    carry = init_fn(jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds]))
    while True:
        carry = run_fn(carry)
        done = np.asarray(carry.episode)
        if progress is not None:
            progress(done)
        if (done >= n_episodes).all():
            return carry
