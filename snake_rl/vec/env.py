"""
Snake environment in JAX, for vectorized training.

Same rules as snake_rl.env.SnakeEnv:
    - 20x20 grid (configurable), snake of length 3 at the centre facing right
    - relative actions 0 = straight, 1 = left, 2 = right
    - +10 for food, -10 for dying, -0.1 per other step
    - death on hitting a wall or any body cell, including the tail (it has
      not moved yet when the collision is checked); dying does not count a step
    - food is placed uniformly on an empty cell, after the snake has grown
    - truncation once `steps` reaches max_steps (counted over the episode)

The snake is stored as a grid of "timers": a body cell holds how many more
moves it stays occupied, so the head holds the length and the tail holds 1.
Moving without eating decrements every occupied cell (the tail empties) and
writes the length at the new head; eating writes length + 1 and decrements
nothing. This needs no variable-length list, so the whole step is a fixed
computation that jit and vmap can compile.

Food positions use JAX's random generator, so games are not the same as the
reference environment's for a given seed; they follow the same distribution.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

REWARD_FOOD = 10.0
REWARD_DEATH = -10.0
REWARD_STEP = -0.1

# Episode end causes, as in the reference environment's info["cause"]
CAUSE_NONE, CAUSE_WALL, CAUSE_SELF, CAUSE_MAX_STEPS = 0, 1, 2, 3
CAUSE_NAMES = {CAUSE_WALL: "wall_collision", CAUSE_SELF: "self_collision",
               CAUSE_MAX_STEPS: "max_steps"}


class EnvState(NamedTuple):
    grid: jnp.ndarray       # (G, G) int32, indexed [x, y]; body timers, 0 = empty
    head: jnp.ndarray       # (2,) int32, (x, y)
    direction: jnp.ndarray  # (2,) int32, (dx, dy); up is (0, -1)
    length: jnp.ndarray     # () int32
    food: jnp.ndarray       # (2,) int32, (-1, -1) if the board is full
    score: jnp.ndarray      # () int32
    steps: jnp.ndarray      # () int32


def _place_food(key, grid):
    """Uniform random empty cell, or (-1, -1) if there is none."""
    g = grid.shape[0]
    empty = (grid == 0).reshape(-1)
    n_empty = empty.sum()
    logits = jnp.where(empty, 0.0, -jnp.inf)
    idx = jax.random.categorical(key, logits)
    cell = jnp.stack([idx // g, idx % g]).astype(jnp.int32)
    return jnp.where(n_empty > 0, cell, jnp.array([-1, -1], jnp.int32))


def reset(key, grid_size: int = 20) -> EnvState:
    c = grid_size // 2
    grid = jnp.zeros((grid_size, grid_size), jnp.int32)
    grid = grid.at[c, c].set(3).at[c - 1, c].set(2).at[c - 2, c].set(1)
    return EnvState(
        grid=grid,
        head=jnp.array([c, c], jnp.int32),
        direction=jnp.array([1, 0], jnp.int32),
        length=jnp.array(3, jnp.int32),
        food=_place_food(key, grid),
        score=jnp.array(0, jnp.int32),
        steps=jnp.array(0, jnp.int32),
    )


def turn(direction, action):
    """New heading for a relative action (left of (dx, dy) is (dy, -dx))."""
    dx, dy = direction[0], direction[1]
    left = jnp.stack([dy, -dx])
    right = jnp.stack([-dy, dx])
    return jnp.where(action == 1, left, jnp.where(action == 2, right, direction))


def in_bounds(pos, grid_size):
    return (pos[0] >= 0) & (pos[0] < grid_size) & (pos[1] >= 0) & (pos[1] < grid_size)


def occupied(grid, pos):
    """True if pos is a body cell (False off the grid)."""
    g = grid.shape[0]
    p = jnp.clip(pos, 0, g - 1)
    return in_bounds(pos, g) & (grid[p[0], p[1]] > 0)


def step(state: EnvState, action, key, max_steps: int):
    """One step. Returns (next_state, reward, terminated, truncated, cause).

    On death the state is returned unchanged apart from the heading, as the
    reference environment does (the snake does not move and steps is not
    incremented).
    """
    g = state.grid.shape[0]
    d = turn(state.direction, action)
    new_head = state.head + d
    hit_wall = ~in_bounds(new_head, g)
    hit_self = occupied(state.grid, new_head)
    dead = hit_wall | hit_self

    ate = jnp.all(new_head == state.food) & ~dead
    p = jnp.clip(new_head, 0, g - 1)
    moved = jnp.where(ate, state.grid, jnp.maximum(state.grid - 1, 0))
    new_len = state.length + ate.astype(jnp.int32)
    moved = moved.at[p[0], p[1]].set(new_len)
    new_food = jnp.where(ate, _place_food(key, moved), state.food)
    new_steps = state.steps + 1

    alive_state = EnvState(grid=moved, head=new_head, direction=d, length=new_len,
                           food=new_food, score=state.score + ate.astype(jnp.int32),
                           steps=new_steps)
    dead_state = state._replace(direction=d)
    next_state = jax.tree.map(lambda a, b: jnp.where(dead, a, b), dead_state, alive_state)

    reward = jnp.where(dead, REWARD_DEATH, jnp.where(ate, REWARD_FOOD, REWARD_STEP))
    truncated = ~dead & (new_steps >= max_steps)
    cause = jnp.where(hit_wall, CAUSE_WALL,
                      jnp.where(hit_self, CAUSE_SELF,
                                jnp.where(truncated, CAUSE_MAX_STEPS, CAUSE_NONE)))
    return next_state, reward.astype(jnp.float32), dead, truncated, cause


# ------------------------------------------------------------------ conversion

def from_obs(obs: dict) -> EnvState:
    """Build an EnvState from a reference-environment observation (for tests)."""
    import numpy as np
    g = obs["grid_size"]
    grid = np.zeros((g, g), np.int32)
    snake = [tuple(p) for p in obs["snake"]]
    for i, (x, y) in enumerate(snake):
        grid[x, y] = len(snake) - i
    return EnvState(
        grid=jnp.asarray(grid), head=jnp.asarray(snake[0], jnp.int32),
        direction=jnp.asarray(obs["direction"], jnp.int32),
        length=jnp.asarray(len(snake), jnp.int32),
        food=jnp.asarray(obs["food"], jnp.int32),
        score=jnp.asarray(obs["score"], jnp.int32),
        steps=jnp.asarray(obs["steps"], jnp.int32),
    )


def to_snake_set(state: EnvState) -> set:
    """Occupied cells as a set of (x, y) tuples (for tests)."""
    import numpy as np
    xs, ys = np.nonzero(np.asarray(state.grid))
    return set(zip(xs.tolist(), ys.tolist()))
