"""
State representation extractors for the Snake environment.

Each extractor converts the raw observation dict from SnakeEnv into a
numerical feature vector. There are three base representations, each in two
frames: the absolute grid frame (up/down/left/right) and the snake's heading
frame (ahead/behind/left/right). The two versions of each pair carry the same
information and differ only in the frame of the frame-dependent features.

1.  CompactRepresentation (11) — binary danger/direction/food signals
1b. CompactRelativeRepresentation (11) — Compact, food direction in the heading frame
2.  LocalNeighborhoodRepresentation (113) — 5x5 grid window + food direction
    + length bucket + heading
2b. LocalRelativeRepresentation (113) — Local with the window and food
    direction rotated into the heading frame
3.  ExtendedRepresentation (126) — local window + continuous distances
3b. ExtendedRelativeRepresentation (126) — Extended with the window, food
    direction, body distances and wall distances in the heading frame

All extractors expose:
    - get_state_features(obs) -> np.ndarray  (state-only, for neural net)
    - get_features(obs, action) -> np.ndarray (state-action, for linear methods)
    - state_dim: int  (dimensionality of state features)
    - feature_dim: int (dimensionality of state-action features)

Every feature lies in [0, 1].
"""

import numpy as np
from abc import ABC, abstractmethod


class BaseRepresentation(ABC):
    """Abstract base class for state representations."""

    def __init__(self, n_actions: int = 3):
        self.n_actions = n_actions

    @abstractmethod
    def get_state_features(self, obs: dict) -> np.ndarray:
        """
        Extract state features from a raw observation.

        Parameters
        ----------
        obs : dict
            Raw observation from SnakeEnv (snake, food, direction, etc.)

        Returns
        -------
        np.ndarray of shape (state_dim,)
            Feature vector representing the state.
        """
        pass

    @property
    @abstractmethod
    def state_dim(self) -> int:
        """Dimensionality of state feature vector."""
        pass

    @property
    def feature_dim(self) -> int:
        """Dimensionality of state-action feature vector (for linear methods)."""
        return self.state_dim * self.n_actions

    def feature_groups(self) -> dict:
        """Index groups used to build structured tile-coding subsets.

        Returns a dict with
            "window_cells": list of index lists, one per window cell (empty if none)
            "heading":      indices of the absolute heading one-hot
            "global":       every index outside the window
        """
        return {"window_cells": [], "heading": [], "global": list(range(self.state_dim))}

    def get_features(self, obs: dict, action: int) -> np.ndarray:
        """
        Extract state-action features using one-hot action stacking.

        The feature vector is constructed by placing the state features
        in the block corresponding to the given action, with zeros elsewhere.
        This gives each action its own weight vector in a linear model:

            x(s, a=0) = [phi(s), 0, 0]
            x(s, a=1) = [0, phi(s), 0]
            x(s, a=2) = [0, 0, phi(s)]

        Parameters
        ----------
        obs : dict
            Raw observation from SnakeEnv.
        action : int
            Action index (0=STRAIGHT, 1=LEFT, 2=RIGHT).

        Returns
        -------
        np.ndarray of shape (feature_dim,)
            State-action feature vector.
        """
        state_feats = self.get_state_features(obs)
        sa_feats = np.zeros(self.feature_dim, dtype=np.float32)
        start = action * self.state_dim
        sa_feats[start:start + self.state_dim] = state_feats
        return sa_feats


# ============================================================
# Frame helpers shared by the representations
# ============================================================

ABSOLUTE_DIRS = ((0, -1), (0, 1), (-1, 0), (1, 0))   # up, down, left, right


def frame_dirs(direction: tuple, relative: bool) -> tuple:
    """The four scan directions of a frame, as unit vectors.

    Absolute frame: up, down, left, right.
    Heading frame:  ahead, behind, left, right of the current heading
    (left of (dx, dy) is (dy, -dx), as in snake_env._turn_left).
    When heading up, the two frames coincide.
    """
    if not relative:
        return ABSOLUTE_DIRS
    dx, dy = direction
    return ((dx, dy), (-dx, -dy), (dy, -dx), (-dy, dx))


def food_direction(head: tuple, food: tuple, direction: tuple, relative: bool) -> list:
    """Four binary food indicators in the chosen frame (up to two are active)."""
    vx, vy = food[0] - head[0], food[1] - head[1]
    return [1.0 if vx * fx + vy * fy > 0 else 0.0
            for fx, fy in frame_dirs(direction, relative)]


def heading_one_hot(direction: tuple) -> list:
    """Absolute heading as a one-hot over up, down, left, right."""
    return [1.0 if direction == d else 0.0 for d in ABSOLUTE_DIRS]


def window_features(head: tuple, food: tuple, direction: tuple, snake_set: set,
                    grid_size: int, half_w: int, relative: bool) -> list:
    """Square window around the head, each cell one-hot as [empty, food, wall, body].

    Absolute frame: rows run from up to down and columns from left to right.
    Heading frame: rows run from ahead to behind and columns from the snake's
    left to its right, so the window turns with the snake. When heading up,
    the two frames give identical windows.
    """
    hx, hy = head
    if relative:
        fx, fy = direction                  # ahead
        lx, ly = direction[1], -direction[0]  # left of the heading
        cells = [(hx + f * fx + l * lx, hy + f * fy + l * ly)
                 for f in range(half_w, -half_w - 1, -1)
                 for l in range(half_w, -half_w - 1, -1)]
    else:
        cells = [(hx + wx, hy + wy)
                 for wy in range(-half_w, half_w + 1)
                 for wx in range(-half_w, half_w + 1)]
    out = []
    for cx, cy in cells:
        if cx < 0 or cx >= grid_size or cy < 0 or cy >= grid_size:
            out.extend((0.0, 0.0, 1.0, 0.0))     # wall
        elif (cx, cy) == food:
            out.extend((0.0, 1.0, 0.0, 0.0))     # food
        elif (cx, cy) in snake_set and (cx, cy) != head:
            out.extend((0.0, 0.0, 0.0, 1.0))     # body
        else:
            out.extend((1.0, 0.0, 0.0, 0.0))     # empty
    return out


def length_bucket(length: int) -> list:
    """One-hot snake length over [1-5, 6-10, 11-20, 21-50, 51+]."""
    return [
        1.0 if length <= 5 else 0.0,
        1.0 if 6 <= length <= 10 else 0.0,
        1.0 if 11 <= length <= 20 else 0.0,
        1.0 if 21 <= length <= 50 else 0.0,
        1.0 if length > 50 else 0.0,
    ]


# ============================================================
# Representation 1: Compact Features (~11 dimensions)
# ============================================================

class CompactRepresentation(BaseRepresentation):
    """
    Compact binary/categorical feature representation.

    Features (11 total):
        - danger_straight, danger_left, danger_right  (3 binary)
        - direction: up, down, left, right             (4 binary, one-hot)
        - food: up, down, left, right                  (4 binary, can have 2 active)

    This matches the standard 11-feature design used in most Snake RL
    tutorials (Loeber 2020, Zhou 2023).
    """

    @property
    def state_dim(self) -> int:
        return 11

    def feature_groups(self) -> dict:
        return {"window_cells": [], "heading": [3, 4, 5, 6], "global": list(range(11))}

    def get_state_features(self, obs: dict) -> np.ndarray:
        snake = obs["snake"]
        food = obs["food"]
        direction = obs["direction"]
        grid_size = obs["grid_size"]

        head_x, head_y = snake[0]
        dx, dy = direction
        snake_set = set(map(tuple, snake))

        # Compute the three relative directions
        # Straight: continue in current direction
        straight = (head_x + dx, head_y + dy)
        # Left: turn left from current direction
        left_dx, left_dy = dy, -dx  # _turn_left
        left_pos = (head_x + left_dx, head_y + left_dy)
        # Right: turn right from current direction
        right_dx, right_dy = -dy, dx  # _turn_right
        right_pos = (head_x + right_dx, head_y + right_dy)

        def is_danger(pos):
            """Check if a position is a wall or snake body."""
            px, py = pos
            if px < 0 or px >= grid_size or py < 0 or py >= grid_size:
                return 1.0
            if pos in snake_set:
                return 1.0
            return 0.0

        # Danger signals
        danger_straight = is_danger(straight)
        danger_left = is_danger(left_pos)
        danger_right = is_danger(right_pos)

        # Direction one-hot
        dir_up = 1.0 if direction == (0, -1) else 0.0
        dir_down = 1.0 if direction == (0, 1) else 0.0
        dir_left = 1.0 if direction == (-1, 0) else 0.0
        dir_right = 1.0 if direction == (1, 0) else 0.0

        # Food direction (relative to head, not to heading)
        food_x, food_y = food
        food_up = 1.0 if food_y < head_y else 0.0
        food_down = 1.0 if food_y > head_y else 0.0
        food_left = 1.0 if food_x < head_x else 0.0
        food_right = 1.0 if food_x > head_x else 0.0

        features = np.array([
            danger_straight, danger_left, danger_right,
            dir_up, dir_down, dir_left, dir_right,
            food_up, food_down, food_left, food_right,
        ], dtype=np.float32)

        return features


# ============================================================
# Representation 1b: Compact, heading-relative food (11 dimensions)
# ============================================================

class CompactRelativeRepresentation(CompactRepresentation):
    """
    Compact features with the food direction expressed in the heading frame.

    Identical to CompactRepresentation except for the last 4 features:

        - danger_straight, danger_left, danger_right  (3 binary, as Compact)
        - direction: up, down, left, right             (4 binary, as Compact)
        - food: ahead, behind, left, right             (4 binary, relative
          to the current heading; can have 2 active)

    Compact gives food direction in the absolute grid frame (up/down/left/
    right) while actions are relative to the heading (STRAIGHT/LEFT/RIGHT).
    Mapping one to the other needs a heading x food interaction, which a
    linear model with one-hot action stacking cannot represent. This variant
    holds everything else fixed (same 11 dimensions, same information: the
    absolute food direction is recoverable from heading + relative food) and
    changes only the frame of the food features, so any difference from
    Compact isolates the effect of that frame.
    """

    def get_state_features(self, obs: dict) -> np.ndarray:
        features = super().get_state_features(obs)

        head_x, head_y = obs["snake"][0]
        food_x, food_y = obs["food"]
        dx, dy = obs["direction"]
        vx, vy = food_x - head_x, food_y - head_y

        # Projection of the head->food vector onto the heading and onto the
        # heading's left (left of (dx, dy) is (dy, -dx), as in _turn_left).
        ahead = vx * dx + vy * dy
        left = vx * dy - vy * dx

        features[7:11] = (
            1.0 if ahead > 0 else 0.0,   # food ahead
            1.0 if ahead < 0 else 0.0,   # food behind
            1.0 if left > 0 else 0.0,    # food to the left
            1.0 if left < 0 else 0.0,    # food to the right
        )
        return features


# ============================================================
# Representation 2: Local Neighborhood (113 dimensions)
# ============================================================

class LocalNeighborhoodRepresentation(BaseRepresentation):
    """
    Local grid window centered on the snake's head.

    Features (in order):
        - 5x5 window, each cell one-hot encoded as [empty, food, wall, body]
          → 5 * 5 * 4 = 100 features
        - Food direction (4 binary): up, down, left, right
        - Snake length bucket (5 binary): one-hot for length ranges
          [1-5, 6-10, 11-20, 21-50, 51+]
        - Heading (4 binary, one-hot): up, down, left, right

    Total: 100 + 4 + 5 + 4 = 113 features.

    The window and food direction are in absolute grid coordinates. The
    heading one-hot makes the frame explicit, so this representation and
    LocalRelativeRepresentation carry the same information.
    """

    relative = False

    def __init__(self, window_size: int = 5, n_actions: int = 3):
        super().__init__(n_actions)
        self.window_size = window_size
        self.half_w = window_size // 2
        # 4 categories per cell + 4 food direction + 5 length buckets + 4 heading
        self._state_dim = window_size * window_size * 4 + 4 + 5 + 4

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def feature_groups(self) -> dict:
        n_window = self.window_size * self.window_size * 4
        return {
            "window_cells": [list(range(c, c + 4)) for c in range(0, n_window, 4)],
            "heading": list(range(n_window + 9, n_window + 13)),
            "global": list(range(n_window, self._state_dim)),
        }

    def get_state_features(self, obs: dict) -> np.ndarray:
        snake = obs["snake"]
        head, food, direction = tuple(snake[0]), obs["food"], obs["direction"]
        snake_set = set(map(tuple, snake))

        features = window_features(head, food, direction, snake_set, obs["grid_size"],
                                   self.half_w, self.relative)
        features += food_direction(head, food, direction, self.relative)
        features += length_bucket(len(snake))
        features += heading_one_hot(direction)
        return np.array(features, dtype=np.float32)


class LocalRelativeRepresentation(LocalNeighborhoodRepresentation):
    """
    Local, with the window and food direction in the snake's heading frame.

    Same 113 features in the same order, except that the 5x5 window turns
    with the snake (rows ahead→behind, columns left→right of the heading) and
    the food bits are ahead/behind/left/right. The absolute heading one-hot
    is kept, so the information content matches LocalNeighborhoodRepresentation
    and only the frame differs.
    """

    relative = True


# ============================================================
# Representation 3: Extended Features (126 dimensions)
# ============================================================

class ExtendedRepresentation(BaseRepresentation):
    """
    Rich feature set combining local neighborhood with continuous features.

    Features (in order):
        - Local neighborhood (5x5 one-hot): 100 features
        - Food direction (4 binary): 4 features
        - Snake length bucket (5 one-hot): 5 features
        - Normalized Manhattan distance to food: 1 feature
        - Distance to nearest body segment in each of 4 directions,
          divided by grid_size; 1.0 if there is no body that way: 4 features
        - Distance to nearest wall in each of 4 directions (normalized): 4 features
        - Normalized snake length: 1 feature
        - Current direction (one-hot, absolute): 4 features
        - Danger signals (straight, left, right): 3 features
          (redundant with window, but explicit for linear model)

    Total: 100 + 4 + 5 + 1 + 4 + 4 + 1 + 4 + 3 = 126 features.

    The window, food direction and the 4-direction distances are in the
    absolute frame (up, down, left, right); ExtendedRelativeRepresentation
    gives the same features in the heading frame.

    Additionally, if polynomial interactions are desired, they can be
    added via the `include_interactions` flag, which adds degree-2
    interaction terms between the danger signals and food direction
    (up to 12 additional features).

    Total with interactions: 126 + 12 = 138 features.
    """

    relative = False

    def __init__(
        self,
        window_size: int = 5,
        n_actions: int = 3,
        include_interactions: bool = False,
    ):
        super().__init__(n_actions)
        self.window_size = window_size
        self.half_w = window_size // 2
        self.include_interactions = include_interactions

        base_dim = (window_size * window_size * 4) + 4 + 5 + 1 + 4 + 4 + 1 + 4 + 3
        interaction_dim = 12 if include_interactions else 0
        self._state_dim = base_dim + interaction_dim

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def feature_groups(self) -> dict:
        n_window = self.window_size * self.window_size * 4
        heading_start = n_window + 4 + 5 + 1 + 4 + 4 + 1
        return {
            "window_cells": [list(range(c, c + 4)) for c in range(0, n_window, 4)],
            "heading": list(range(heading_start, heading_start + 4)),
            "global": list(range(n_window, self._state_dim)),
        }

    def get_state_features(self, obs: dict) -> np.ndarray:
        snake = obs["snake"]
        food = obs["food"]
        direction = obs["direction"]
        grid_size = obs["grid_size"]

        head = tuple(snake[0])
        head_x, head_y = head
        dx, dy = direction
        snake_set = set(map(tuple, snake))
        max_dist = grid_size * 2  # max Manhattan distance for normalization
        dirs = frame_dirs(direction, self.relative)

        # --- Local neighborhood ---
        features = window_features(head, food, direction, snake_set, grid_size,
                                   self.half_w, self.relative)

        # --- Food direction (4 binary) ---
        foods = food_direction(head, food, direction, self.relative)
        features += foods

        # --- Snake length bucket (5 one-hot) ---
        length = len(snake)
        features += length_bucket(length)

        # --- Normalized Manhattan distance to food ---
        food_x, food_y = food
        manhattan = abs(food_x - head_x) + abs(food_y - head_y)
        features.append(manhattan / max_dist)

        # --- Distance to nearest body in each direction (1.0 if none) ---
        for scan_dx, scan_dy in dirs:
            dist = self._scan_for_body(
                head_x, head_y, scan_dx, scan_dy, snake_set, grid_size
            )
            features.append(dist / grid_size if dist > 0 else 1.0)

        # --- Distance to nearest wall in each direction ---
        for scan_dx, scan_dy in dirs:
            features.append(self._wall_distance(head_x, head_y, scan_dx, scan_dy, grid_size)
                            / (grid_size - 1))

        # --- Normalized snake length ---
        features.append(length / (grid_size * grid_size))

        # --- Current direction (one-hot, absolute) ---
        features += heading_one_hot(direction)

        # --- Danger signals (straight, left, right) ---
        straight_pos = (head_x + dx, head_y + dy)
        left_dx, left_dy = dy, -dx
        left_pos = (head_x + left_dx, head_y + left_dy)
        right_dx, right_dy = -dy, dx
        right_pos = (head_x + right_dx, head_y + right_dy)

        danger_straight = self._is_danger(straight_pos, snake_set, grid_size)
        danger_left = self._is_danger(left_pos, snake_set, grid_size)
        danger_right = self._is_danger(right_pos, snake_set, grid_size)
        features.extend([danger_straight, danger_left, danger_right])

        # --- Optional polynomial interactions ---
        if self.include_interactions:
            # Danger × food direction interactions (3 × 4 = 12 terms)
            dangers = [danger_straight, danger_left, danger_right]
            for d in dangers:
                for f in foods:
                    features.append(d * f)

        return np.array(features, dtype=np.float32)

    @staticmethod
    def _wall_distance(hx: int, hy: int, dx: int, dy: int, grid_size: int) -> int:
        """Cells between the head and the wall in direction (dx, dy)."""
        if dx == 1:
            return grid_size - 1 - hx
        if dx == -1:
            return hx
        if dy == 1:
            return grid_size - 1 - hy
        return hy

    @staticmethod
    def _scan_for_body(
        hx: int, hy: int, dx: int, dy: int,
        snake_set: set, grid_size: int
    ) -> int:
        """
        Scan from head in a direction until hitting body or going off-grid.

        Returns the distance to the nearest body segment, or 0 if none found.
        """
        x, y = hx + dx, hy + dy
        dist = 1
        while 0 <= x < grid_size and 0 <= y < grid_size:
            if (x, y) in snake_set:
                return dist
            x += dx
            y += dy
            dist += 1
        return 0  # no body found in this direction

    @staticmethod
    def _is_danger(pos: tuple, snake_set: set, grid_size: int) -> float:
        px, py = pos
        if px < 0 or px >= grid_size or py < 0 or py >= grid_size:
            return 1.0
        if pos in snake_set:
            return 1.0
        return 0.0


class ExtendedRelativeRepresentation(ExtendedRepresentation):
    """
    Extended, with the frame-dependent features in the snake's heading frame.

    Same 126 features in the same order. The 5x5 window turns with the snake,
    the food bits are ahead/behind/left/right, and the body and wall distances
    are measured ahead, behind, left and right of the heading. The absolute
    heading one-hot is kept, so the information content matches
    ExtendedRepresentation and only the frame differs.
    """

    relative = True


# ============================================================
# Registry for easy access
# ============================================================

REPRESENTATIONS = {
    "compact": CompactRepresentation,
    "compact_relative": CompactRelativeRepresentation,
    "local": LocalNeighborhoodRepresentation,
    "local_relative": LocalRelativeRepresentation,
    "extended": ExtendedRepresentation,
    "extended_relative": ExtendedRelativeRepresentation,
    "extended_interactions": lambda n_actions=3: ExtendedRepresentation(
        n_actions=n_actions, include_interactions=True
    ),
}


def get_representation(name: str, **kwargs) -> BaseRepresentation:
    """
    Get a representation by name.

    Parameters
    ----------
    name : str
        One of 'compact', 'compact_relative', 'local', 'local_relative',
        'extended', 'extended_relative', 'extended_interactions'.

    Returns
    -------
    BaseRepresentation
        Instantiated representation extractor.
    """
    if name not in REPRESENTATIONS:
        raise ValueError(
            f"Unknown representation: {name}. "
            f"Choose from: {list(REPRESENTATIONS.keys())}"
        )
    return REPRESENTATIONS[name](**kwargs)
