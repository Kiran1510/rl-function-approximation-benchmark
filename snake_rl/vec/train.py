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

A learner (snake_rl.vec.learners) is a set of pure functions for one agent:
    init(key, const) -> params
    qvals(params, phi) -> (3,) action values
    update(params, phi, a, r, phi2, a2, terminated, key) -> params
    episode_end(params) -> params   (after every finished episode, like the
                                     reference agents' on_episode_end)
"""

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from snake_rl.vec import env as venv
from snake_rl.vec.features import FEATURES


from snake_rl.vec.learners import Learner, linear_learner  # noqa: F401  (re-exported)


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

    def init_one(key, const):
        k_env, k_par, k_act, k_run = jax.random.split(key, 4)
        state = venv.reset(k_env, grid_size)
        params = learner.init(k_par, const)
        phi = feat(state)
        a = act(learner, params, phi, sched(0), k_act)
        z = jnp.zeros(n_episodes)
        return Carry(state, phi, a, params, k_run, jnp.array(0, jnp.int32),
                     jnp.array(0.0, jnp.float32), z.astype(jnp.int32), z.astype(jnp.int32),
                     z.astype(jnp.float32), z.astype(jnp.int32))

    def step_one(c: Carry, _):
        active = c.episode < n_episodes
        key, k_env, k_act, k_upd, k_reset, k_act0 = jax.random.split(c.key, 6)
        eps = sched(c.episode)

        ns, r, term, trunc, cause = venv.step(c.state, c.action, k_env, max_steps)
        phi2 = feat(ns)
        a2 = act(learner, c.params, phi2, eps, k_act)          # before the update, as the reference
        params = learner.update(c.params, c.phi, c.action, r, phi2, a2, term, k_upd, active)
        ep_reward = c.ep_reward + r
        end = term | trunc
        params = learner.episode_end(params, end & active)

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
        # Agents that have finished every episode do not change. Learners mask their own
        # parameters (cheaply) through `active`; the small per-agent fields are masked here.
        moving = (pick(s0, ns), pick(phi0, phi2), pick(a0, a2), key, episode,
                  jnp.where(end, 0.0, ep_reward))
        frozen = (c.state, c.phi, c.action, c.key, c.episode, c.ep_reward)
        st, ph, ac, ky, ep, er = jax.tree.map(lambda x, y: jnp.where(active, x, y), moving, frozen)
        return Carry(st, ph, ac, params, ky, ep, er, scores=scores, steps=steps,
                     rewards=rewards, causes=causes), None

    def run_chunk_one(c):
        c, _ = jax.lax.scan(step_one, c, None, length=chunk)
        return c

    if single:
        return init_one, step_one
    return jax.jit(jax.vmap(init_one)), jax.jit(jax.vmap(run_chunk_one))


def stack_consts(consts: list):
    """Stack a list of per-agent constant dicts into one batched pytree."""
    return jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs)), *consts) if consts[0] else {}


def train(rep: str, learner: Learner, seeds, n_episodes: int = 20_000, chunk: int = 4096,
          progress: Callable = None, consts: list = None, **kw):
    """Train one agent per seed in lockstep. Returns the final Carry (batched).

    consts: optional list of per-agent constant dicts (one per seed)."""
    seeds = list(seeds)
    init_fn, run_fn = make_trainer(rep, learner, n_episodes, chunk=chunk, **kw)
    keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds])
    batched = stack_consts(consts) if consts else {}
    carry = init_fn(keys, batched)
    while True:
        carry = run_fn(carry)
        done = np.asarray(carry.episode)
        if progress is not None:
            progress(done)
        if (done >= n_episodes).all():
            return carry
