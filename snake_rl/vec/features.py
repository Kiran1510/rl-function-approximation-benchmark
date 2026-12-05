"""
State representations in JAX, matching snake_rl.representations.features.

Each function maps an EnvState to the same feature vector, in the same order,
as the reference class of the same name, so trained weights are
interchangeable with the reference agents. Equality is checked in
tests/test_vec.py on states from real games.
"""

import jax.numpy as jnp

from snake_rl.vec.env import EnvState, in_bounds, occupied

WINDOW = 5
HALF = WINDOW // 2
ABS_DIRS = jnp.array([[0, -1], [0, 1], [-1, 0], [1, 0]], jnp.int32)   # up, down, left, right


def _frame_dirs(direction, relative: bool):
    """(4, 2): up/down/left/right, or ahead/behind/left/right of the heading."""
    if not relative:
        return ABS_DIRS
    dx, dy = direction[0], direction[1]
    return jnp.stack([jnp.stack([dx, dy]), jnp.stack([-dx, -dy]),
                      jnp.stack([dy, -dx]), jnp.stack([-dy, dx])])


def _heading(direction):
    return jnp.all(ABS_DIRS == direction[None, :], axis=1).astype(jnp.float32)


def _food_dir(state: EnvState, relative: bool):
    v = state.food - state.head
    return ((_frame_dirs(state.direction, relative) @ v) > 0).astype(jnp.float32)


def _danger(state: EnvState):
    """Danger straight, left, right (wall or any body cell)."""
    dx, dy = state.direction[0], state.direction[1]
    dirs = jnp.array([[0, 0]], jnp.int32) + jnp.stack(
        [jnp.stack([dx, dy]), jnp.stack([dy, -dx]), jnp.stack([-dy, dx])])
    g = state.grid.shape[0]
    pos = state.head[None, :] + dirs
    return jnp.array([(~in_bounds(p, g)) | occupied(state.grid, p) for p in pos],
                     jnp.float32)


def _window(state: EnvState, relative: bool):
    """5x5 window, each cell one-hot [empty, food, wall, body], flattened (100,)."""
    g = state.grid.shape[0]
    if relative:
        dx, dy = state.direction[0], state.direction[1]
        fwd = jnp.stack([dx, dy])
        left = jnp.stack([dy, -dx])
        rows = jnp.arange(HALF, -HALF - 1, -1)          # ahead -> behind
        cols = jnp.arange(HALF, -HALF - 1, -1)          # snake's left -> right
        offs = rows[:, None, None] * fwd + cols[None, :, None] * left
    else:
        wy = jnp.arange(-HALF, HALF + 1)                # up -> down
        wx = jnp.arange(-HALF, HALF + 1)                # left -> right
        offs = jnp.stack(jnp.meshgrid(wx, wy, indexing="xy"), axis=-1)  # [row=wy, col=wx]
    cells = (state.head + offs.reshape(-1, 2)).astype(jnp.int32)           # (25, 2)
    inb = (cells[:, 0] >= 0) & (cells[:, 0] < g) & (cells[:, 1] >= 0) & (cells[:, 1] < g)
    c = jnp.clip(cells, 0, g - 1)
    occ = state.grid[c[:, 0], c[:, 1]] > 0
    is_head = jnp.all(cells == state.head, axis=1)
    is_food = jnp.all(cells == state.food, axis=1)
    wall = ~inb
    food = inb & is_food
    body = inb & ~is_food & occ & ~is_head
    empty = inb & ~food & ~body
    return jnp.stack([empty, food, wall, body], axis=1).astype(jnp.float32).reshape(-1)


def _length_bucket(length):
    return jnp.array([length <= 5, (length >= 6) & (length <= 10),
                      (length >= 11) & (length <= 20), (length >= 21) & (length <= 50),
                      length > 50], jnp.float32)


def _body_distances(state: EnvState, dirs):
    """Distance to the nearest body cell along each direction / grid_size; 1.0 if none."""
    g = state.grid.shape[0]
    k = jnp.arange(1, g)                                   # 1 .. g-1
    pos = state.head[None, None, :] + k[None, :, None] * dirs[:, None, :]   # (4, g-1, 2)
    inb = (pos[..., 0] >= 0) & (pos[..., 0] < g) & (pos[..., 1] >= 0) & (pos[..., 1] < g)
    p = jnp.clip(pos, 0, g - 1)
    hit = inb & (state.grid[p[..., 0], p[..., 1]] > 0)
    first = jnp.argmax(hit, axis=1)                        # index of first hit
    found = hit.any(axis=1)
    return jnp.where(found, (first + 1) / g, 1.0).astype(jnp.float32)


def _wall_distances(state: EnvState, dirs):
    g = state.grid.shape[0]
    hx, hy = state.head[0], state.head[1]
    dx, dy = dirs[:, 0], dirs[:, 1]
    d = jnp.where(dx == 1, g - 1 - hx, jnp.where(dx == -1, hx,
                  jnp.where(dy == 1, g - 1 - hy, hy)))
    return (d / (g - 1)).astype(jnp.float32)


def compact(state, relative: bool = False):
    return jnp.concatenate([_danger(state), _heading(state.direction),
                            _food_dir(state, relative)])


def local(state, relative: bool = False):
    return jnp.concatenate([_window(state, relative), _food_dir(state, relative),
                            _length_bucket(state.length), _heading(state.direction)])


def extended(state, relative: bool = False):
    g = state.grid.shape[0]
    dirs = _frame_dirs(state.direction, relative)
    manhattan = jnp.abs(state.food - state.head).sum() / (2 * g)
    return jnp.concatenate([
        _window(state, relative), _food_dir(state, relative), _length_bucket(state.length),
        jnp.array([manhattan], jnp.float32), _body_distances(state, dirs),
        _wall_distances(state, dirs), jnp.array([state.length / (g * g)], jnp.float32),
        _heading(state.direction), _danger(state),
    ])


FEATURES = {
    "compact":           (lambda s: compact(s, False), 11),
    "compact_relative":  (lambda s: compact(s, True), 11),
    "local":             (lambda s: local(s, False), 113),
    "local_relative":    (lambda s: local(s, True), 113),
    "extended":          (lambda s: extended(s, False), 126),
    "extended_relative": (lambda s: extended(s, True), 126),
}
