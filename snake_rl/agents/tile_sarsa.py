"""
Semi-gradient SARSA with tile coding function approximation.

Tile coding automatically constructs binary feature vectors from
continuous or discrete state variables using overlapping tilings.
The value function remains linear in these features:

    q_hat(s, a; w) = sum of w[i] for each active tile i

Each tiling partitions the state space into tiles. Multiple tilings
are offset from each other so that nearby states share most (but not
all) active tiles, providing smooth generalization.

The update rule is identical to linear FA:
    w[active_tiles] += alpha * td_error

With the standard convention that alpha is divided by the number
of tilings (Sutton & Barto, 2018, §9.5.4).

Two tile coders are provided:

    - TileCoder ("joint"): every tiling covers all input dimensions, and
      tiling t shifts every dimension by the same offset. On binary inputs
      the offsets never move a value across a tile boundary, so all tilings
      coincide and the coder acts as a hashed lookup table over the exact
      feature vector, with no generalization between distinct states.
    - SubsetTileCoder ("subset"): every tiling covers a small subset of the
      input dimensions, with asymmetric offsets (displacement vector 1, 3,
      5, ...). A tiling is then a conjunction of a few features, so states
      that agree on those features share its tile, and interactions between
      features within a subset can be represented. This is the standard way
      to apply tile coding to many input dimensions. The subsets are either
      random or structured (structured_subsets): random subsets of 100+
      dimensions almost never pair a given heading bit with a given food bit,
      so the structured version guarantees the pairs the task needs.

Reference:
    Sutton & Barto (2018), Section 9.5.4
    Sherstov & Stone (2005), "Function Approximation via Tile Coding"
"""

import numpy as np
from typing import Optional
from snake_rl.representations.features import BaseRepresentation


class TileCoder:
    """
    Tile coding with hashing for converting features into
    sparse binary feature vectors.

    Uses hashing to handle high-dimensional inputs that would
    create astronomically large tile indices. The hash maps
    (tiling, tile_coords, action) to a fixed-size weight table.

    Parameters
    ----------
    n_tilings : int
        Number of overlapping tilings (typically 8 or 16).
    n_tiles_per_dim : int
        Number of tiles per dimension in each tiling.
    n_dims : int
        Number of input dimensions.
    n_actions : int
        Number of actions (tiles are per-action).
    max_size : int
        Maximum hash table size (total weight vector length).
        Larger = fewer collisions, more memory.
    """

    def __init__(
        self,
        n_tilings: int = 8,
        n_tiles_per_dim: int = 4,
        n_dims: int = 11,
        n_actions: int = 3,
        max_size: int = 65536,
    ):
        self.n_tilings = n_tilings
        self.n_tiles_per_dim = n_tiles_per_dim
        self.n_actions = n_actions
        self.n_dims = n_dims
        self.max_size = max_size

        # Generate offsets for each tiling (deterministic)
        self.offsets = np.zeros((self.n_tilings, self.n_dims))
        for t in range(self.n_tilings):
            for d in range(self.n_dims):
                self.offsets[t, d] = t / self.n_tilings / self.n_tiles_per_dim

    @property
    def feature_dim(self) -> int:
        """Total weight vector size (hash table size)."""
        return self.max_size

    def get_active_tiles(self, features: np.ndarray, action: int) -> np.ndarray:
        """
        Get indices of active tiles for a (state, action) pair.

        Uses a hash function to map (tiling_id, tile_coordinates, action)
        to the fixed-size weight table.

        Parameters
        ----------
        features : np.ndarray
            State features normalized to [0, 1]. Shape: (n_dims,).
        action : int
            Action index.

        Returns
        -------
        np.ndarray of int
            Indices of active tiles (one per tiling).
        """
        active = np.zeros(self.n_tilings, dtype=np.int64)

        for t in range(self.n_tilings):
            # Compute integer tile coordinates for this tiling
            coords = []
            for d in range(self.n_dims):
                shifted = features[d] + self.offsets[t, d]
                shifted = min(max(shifted, 0.0), 0.9999)
                tile_d = int(shifted * self.n_tiles_per_dim)
                coords.append(tile_d)

            # Hash (tiling_id, action, tile_coords) to table index
            # Using a simple but effective hash
            h = hash((t, action) + tuple(coords)) % self.max_size
            active[t] = h

        return active


class SubsetTileCoder:
    """
    Tile coding over random subsets of the input dimensions.

    Each of the n_tilings tilings covers `subset_size` dimensions. The subsets
    are drawn by concatenating random permutations of all dimensions and
    cutting them into consecutive chunks, so every dimension is used about
    equally often. Inputs must lie in [0, 1]. Within a tiling, dimension j of
    the subset is shifted by ((2j + 1) * t mod n_tilings) / n_tilings of a
    tile width (asymmetric offsets, Sutton & Barto §9.5.4), and each
    dimension gets n_tiles_per_dim + 1 tiles so the shifted grid covers
    [0, 1]. A 0/1 input always lands in different tiles for 0 and 1.

    Tile coordinates are hashed with a fixed 64-bit mix (independent of
    Python's hash), together with the tiling index and action, into a table
    of max_size weights.

    Parameters
    ----------
    n_tilings, subset_size, n_tiles_per_dim, n_dims, n_actions, max_size
        See above.
    seed : int
        Seed for drawing the subsets.
    subsets : array, list of lists, or None
        Explicit dimension indices per tiling (rows may differ in length, e.g.
        from structured_subsets, or a saved padded array). Overrides
        n_tilings, subset_size and seed.
    """

    _MIX = np.uint64(0x9E3779B97F4A7C15)

    def __init__(
        self,
        n_tilings: int = 32,
        subset_size: int = 4,
        n_tiles_per_dim: int = 4,
        n_dims: int = 11,
        n_actions: int = 3,
        max_size: int = 262_144,
        seed: int = 0,
        subsets: Optional[np.ndarray] = None,
    ):
        self.n_tilings = n_tilings
        self.subset_size = min(subset_size, n_dims)
        self.n_tiles_per_dim = n_tiles_per_dim
        self.n_dims = n_dims
        self.n_actions = n_actions
        self.max_size = max_size

        if subsets is None:
            rng = np.random.default_rng(seed)
            need = n_tilings * self.subset_size
            pool = []
            while len(pool) < need:
                pool.extend(rng.permutation(n_dims).tolist())
            subsets = np.array(pool[:need]).reshape(n_tilings, self.subset_size)
            # A chunk that wraps across two permutations may repeat a dimension;
            # replace repeats with unused dimensions so each subset is distinct.
            for row in subsets:
                seen = set()
                for j, d in enumerate(row):
                    if d in seen:
                        row[j] = next(x for x in rng.permutation(n_dims) if x not in seen)
                    seen.add(int(row[j]))
        else:
            # Explicit subsets may differ in length: pad with index n_dims, which
            # state_coords maps to a constant 0, so padding never changes a tile.
            if not isinstance(subsets, np.ndarray):
                width = max(len(row) for row in subsets)
                subsets = [list(row) + [n_dims] * (width - len(row)) for row in subsets]
            subsets = np.asarray(subsets, dtype=np.int64)
            n_tilings, self.subset_size = subsets.shape
            self.n_tilings = n_tilings
        self.subsets = np.asarray(subsets, dtype=np.int64)

        t = np.arange(n_tilings)[:, None]
        j = np.arange(self.subset_size)[None, :]
        self.offsets = ((2 * j + 1) * t % n_tilings) / n_tilings   # in tile widths
        # Per-tiling, per-position multipliers for the hash
        rng_h = np.random.default_rng(12345)
        self._coord_mult = rng_h.integers(1, 2**62, size=(n_tilings, self.subset_size),
                                          dtype=np.int64).astype(np.uint64) | np.uint64(1)
        self._tiling_salt = rng_h.integers(1, 2**62, size=n_tilings,
                                           dtype=np.int64).astype(np.uint64)
        self._action_salt = rng_h.integers(1, 2**62, size=n_actions,
                                           dtype=np.int64).astype(np.uint64)

    @property
    def feature_dim(self) -> int:
        return self.max_size

    def state_coords(self, features: np.ndarray) -> np.ndarray:
        """Integer tile coordinates, shape (n_tilings, subset_size), for a state."""
        x = np.clip(np.append(features, 0.0)[self.subsets], 0.0, 1.0)
        return np.floor(x * self.n_tiles_per_dim + self.offsets).astype(np.int64)

    def tiles_from_coords(self, coords: np.ndarray, action: int) -> np.ndarray:
        """Hashed table indices (one per tiling) for given coordinates and action."""
        with np.errstate(over="ignore"):
            h = (coords.astype(np.uint64) + np.uint64(1)) * self._coord_mult
            h = np.bitwise_xor.reduce(h, axis=1) ^ self._tiling_salt ^ self._action_salt[action]
            h = (h ^ (h >> np.uint64(31))) * self._MIX
            h ^= h >> np.uint64(29)
        return (h % np.uint64(self.max_size)).astype(np.int64)

    def get_active_tiles(self, features: np.ndarray, action: int) -> np.ndarray:
        return self.tiles_from_coords(self.state_coords(features), action)


def structured_subsets(groups: dict, n_window_subsets: int = 64, cells_per_subset: int = 3,
                       seed: int = 0) -> list:
    """Tile-coding subsets built from a representation's feature groups.

    1. Every pair of non-window ("global") features. For the representations
       here that includes every heading x food pair, which a linear model
       lacks and random subsets of 100+ dimensions almost never contain.
    2. The heading one-hot together with each window cell (4 + 4 bits), so
       the coder can tell which cell is ahead in the absolute-frame window.
    3. n_window_subsets random groups of `cells_per_subset` window cells, for
       local spatial patterns.

    groups comes from BaseRepresentation.feature_groups().
    """
    subsets = []
    glob = groups["global"]
    subsets += [[a, b] for i, a in enumerate(glob) for b in glob[i + 1:]]
    cells, heading = groups["window_cells"], groups["heading"]
    if cells:
        if heading:
            subsets += [list(heading) + list(cell) for cell in cells]
        rng = np.random.default_rng(seed)
        k = min(cells_per_subset, len(cells))
        for _ in range(n_window_subsets):
            chosen = rng.choice(len(cells), size=k, replace=False)
            subsets.append([d for c in sorted(chosen) for d in cells[c]])
    return subsets


def subset_coverage(subsets, a: list, b: list) -> float:
    """Fraction of (i, j) pairs, i in a and j in b, that share at least one tiling."""
    sets = [set(int(d) for d in row) for row in subsets]
    pairs = [(i, j) for i in a for j in b]
    return sum(any(i in s and j in s for s in sets) for i, j in pairs) / len(pairs)


class TileCodingRepresentation:
    """
    Wrapper that converts raw observations into normalized features
    suitable for tile coding.

    Takes the state features from any BaseRepresentation and normalizes
    them to [0, 1] for the tile coder.
    """

    def __init__(self, base_rep: BaseRepresentation, n_actions: int = 3,
                 normalization: str = "sampled"):
        self.base_rep = base_rep
        self.n_actions = n_actions
        # "sampled": ranges estimated from short random rollouts (initialize_ranges)
        # "fixed":   features are used as they are, since every representation
        #            already lies in [0, 1]; no estimation, so nothing saturates
        if normalization not in ("sampled", "fixed"):
            raise ValueError(f"Unknown normalization: {normalization}")
        self.normalization = normalization
        # Track feature ranges for normalization
        self.feature_min = None
        self.feature_max = None
        self._initialized = False

    def initialize_ranges(self, env, n_samples: int = 1000):
        """
        Estimate feature ranges by sampling random states.

        Should be called before training to set up normalization.
        Does nothing with fixed normalization.
        """
        if self.normalization == "fixed":
            return
        samples = []
        for _ in range(n_samples):
            obs, _ = env.reset()
            samples.append(self.base_rep.get_state_features(obs))
            # Also step randomly to see diverse states
            for _ in range(10):
                if env.done:
                    break
                action = env.rng.integers(3)
                obs, _, _, _, _ = env.step(action)
                samples.append(self.base_rep.get_state_features(obs))

        samples = np.array(samples)
        self.feature_min = samples.min(axis=0) - 0.01
        self.feature_max = samples.max(axis=0) + 0.01
        # Avoid division by zero for constant features
        ranges = self.feature_max - self.feature_min
        ranges[ranges < 1e-6] = 1.0
        self.feature_max = self.feature_min + ranges
        self._initialized = True

    def normalize(self, features: np.ndarray) -> np.ndarray:
        """Normalize features to [0, 1]."""
        if self.normalization == "fixed" or not self._initialized:
            # Fallback: assume binary features in [0, 1]
            return np.clip(features, 0.0, 1.0)
        normalized = (features - self.feature_min) / (self.feature_max - self.feature_min)
        return np.clip(normalized, 0.0, 1.0)

    def get_normalized_features(self, obs: dict) -> np.ndarray:
        """Extract and normalize state features."""
        raw = self.base_rep.get_state_features(obs)
        return self.normalize(raw)


class TileCodingSarsaAgent:
    """
    Semi-gradient SARSA agent with tile coding function approximation.

    Parameters
    ----------
    base_representation : BaseRepresentation
        Underlying feature extractor.
    n_tilings : int
        Number of overlapping tilings.
    n_tiles_per_dim : int
        Tiles per dimension per tiling.
    max_size : int
        Hash table size (weight vector length).
    alpha : float
        Learning rate (will be divided by n_tilings internally).
    gamma : float
        Discount factor.
    epsilon : float
        Initial exploration rate.
    seed : int or None
        Random seed.
    """

    def __init__(
        self,
        base_representation: BaseRepresentation,
        n_tilings: int = 8,
        n_tiles_per_dim: int = 4,
        max_size: int = 65536,
        alpha: float = 0.01,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        seed: Optional[int] = None,
        coder: str = "joint",
        subset_size: int = 4,
        subsets=None,
    ):
        self.base_rep = base_representation
        self.n_tilings = n_tilings
        self.coder = coder
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

        self._raw_alpha = alpha

        # Tile coding setup. The joint coder keeps its original sampled
        # normalization; the subset coder uses the features as they are.
        if coder == "joint":
            self.tile_rep = TileCodingRepresentation(base_representation)
            self.tile_coder = TileCoder(
                n_tilings=n_tilings,
                n_tiles_per_dim=n_tiles_per_dim,
                n_dims=base_representation.state_dim,
                n_actions=3,
                max_size=max_size,
            )
        elif coder == "subset":
            self.tile_rep = TileCodingRepresentation(base_representation, normalization="fixed")
            if isinstance(subsets, str):
                if subsets != "structured":
                    raise ValueError(f"Unknown subsets: {subsets}")
                subsets = structured_subsets(base_representation.feature_groups(),
                                             seed=0 if seed is None else seed)
            self.tile_coder = SubsetTileCoder(
                n_tilings=n_tilings,
                subset_size=subset_size,
                n_tiles_per_dim=n_tiles_per_dim,
                n_dims=base_representation.state_dim,
                n_actions=3,
                max_size=max_size,
                seed=0 if seed is None else seed,
                subsets=subsets,
            )
        else:
            raise ValueError(f"Unknown tile coder: {coder}")

        # Alpha divided by the number of tilings (standard convention)
        self.n_tilings = self.tile_coder.n_tilings
        self.alpha = alpha / self.n_tilings

        # Weight vector (one weight per tile)
        self.w = np.zeros(self.tile_coder.feature_dim, dtype=np.float32)

        # Diagnostics
        self.td_errors: list[float] = []

    def initialize(self, env):
        """Initialize feature normalization ranges. Call before training."""
        self.tile_rep.initialize_ranges(env)

    def _get_tiles(self, obs: dict, action: int) -> np.ndarray:
        """Get active tile indices for a (state, action) pair."""
        normalized = self.tile_rep.get_normalized_features(obs)
        return self.tile_coder.get_active_tiles(normalized, action)

    def q_value(self, obs: dict, action: int) -> float:
        """Compute q_hat(s, a) = sum of weights at active tiles."""
        tiles = self._get_tiles(obs, action)
        return float(np.sum(self.w[tiles]))

    def q_values(self, obs: dict) -> np.ndarray:
        """Compute q_hat(s, a) for all actions."""
        if self.coder == "subset":
            coords = self.tile_coder.state_coords(self.tile_rep.get_normalized_features(obs))
            return np.array([float(np.sum(self.w[self.tile_coder.tiles_from_coords(coords, a)]))
                             for a in range(3)])
        return np.array([self.q_value(obs, a) for a in range(3)])

    def act(self, obs: dict) -> int:
        """Epsilon-greedy action selection."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(3))

        q_vals = self.q_values(obs)
        max_q = np.max(q_vals)
        best = np.where(np.abs(q_vals - max_q) < 1e-8)[0]
        return int(self.rng.choice(best))

    def update(
        self,
        obs: dict,
        action: int,
        reward: float,
        next_obs: dict,
        next_action: int,
        terminated: bool,
    ) -> float:
        """
        Semi-gradient SARSA update for tile coding.

        Only the weights at active tile indices are updated.
        """
        tiles = self._get_tiles(obs, action)
        q_current = float(np.sum(self.w[tiles]))

        if terminated:
            td_target = reward
        else:
            q_next = self.q_value(next_obs, next_action)
            td_target = reward + self.gamma * q_next

        td_error = td_target - q_current

        # Update only active tiles
        self.w[tiles] += self.alpha * td_error

        self.td_errors.append(abs(td_error))
        return td_error

    def get_weight_stats(self) -> dict:
        """Weight vector statistics."""
        nonzero = self.w[self.w != 0]
        return {
            "mean": float(np.mean(self.w)),
            "std": float(np.std(self.w)),
            "min": float(np.min(self.w)),
            "max": float(np.max(self.w)),
            "norm": float(np.linalg.norm(self.w)),
            "n_weights": len(self.w),
            "n_nonzero": len(nonzero),
            "sparsity": 1.0 - len(nonzero) / len(self.w),
        }

    def get_mean_td_error(self, last_n: int = 1000) -> float:
        """Mean absolute TD error over recent updates."""
        if not self.td_errors:
            return 0.0
        n = min(last_n, len(self.td_errors))
        return float(np.mean(self.td_errors[-n:]))

    def __repr__(self) -> str:
        return (
            f"TileCodingSarsaAgent(coder={self.coder}, n_tilings={self.n_tilings}, "
            f"alpha={self._raw_alpha}, gamma={self.gamma}, "
            f"epsilon={self.epsilon:.3f}, "
            f"total_tiles={self.tile_coder.feature_dim})"
        )
