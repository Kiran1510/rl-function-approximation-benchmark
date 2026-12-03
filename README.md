# Snake RL: Comparing Function Approximation Methods and State Representations

**CS 5180: Reinforcement Learning and Sequential Decision Making — Spring 2026**
**Northeastern University**

Kiran Sairam Bethi Balagangadaran (NEU ID: 002031062)

**Paper:** LaTeX source in [`paper/main.tex`](paper/main.tex). The PDF is rebuilt after the experiments are re-run (see [Building the paper](#building-the-paper)).

---

## Overview

This project investigates how different **state representations** interact with different **function approximation methods** in reinforcement learning, using the classic game Snake as a testbed.

The central research question:

> *Given state representations of varying complexity, how do hand-crafted linear features, automatically constructed tile-coded features, and neural network-learned features compare in their ability to learn effective control policies?*

The project compares **three function approximation approaches** — linear function approximation with hand-crafted features, tile coding, and a Double DQN neural network with experience replay — across **three state representations** of increasing complexity, plus a diagnostic fourth (Compact with heading-relative food) that isolates the effect of the food-feature frame. The linear and tile coding agents use on-policy semi-gradient SARSA; the neural network uses off-policy Double DQN with a target network to handle the instability of nonlinear function approximation.

> **Confounds.** The function approximator is *not* the only thing that differs between the agents. Compared with the two SARSA agents, the Double DQN agent also gets an off-policy (Q-learning) target, experience replay, a target network, Adam and a Huber loss. All agents now train on the same unshaped environment reward. (In the previous protocol, archived under [Results](#results), the DQN alone also received distance-based reward shaping.) Differences between the DQN and the SARSA agents cannot be attributed to the function approximator alone.

### Why This Matters

Most Snake RL work we found uses off-policy DQN with a single state representation, and we are not aware of prior work that compares function approximation methods across multiple representations in a common framework. The design is motivated by the deadly triad (Sutton & Barto, 2018) and by the convergence results for linear TD *prediction* (Tsitsiklis & Van Roy, 1997). Those results do not extend to control with an ε-greedy policy (see [Why On-Policy SARSA](#why-on-policy-sarsa)).

---

## Project Structure

```
rl-function-approximation-benchmark/
├── .github/workflows/tests.yml     # CI: pytest on Python 3.13
├── snake_rl/                       # Main package
│   ├── __init__.py
│   ├── env/                        # Game environment
│   │   ├── __init__.py
│   │   ├── snake_env.py            # Core Snake environment (Gymnasium-style)
│   │   └── renderer.py             # ASCII + Pygame rendering, human play mode
│   ├── representations/            # State feature extractors
│   │   ├── __init__.py
│   │   └── features.py             # Compact, Compact-relative, Local Neighborhood, Extended representations
│   ├── agents/                     # RL agents
│   │   ├── __init__.py
│   │   ├── baselines.py            # Random agent, Greedy heuristic, evaluation utility
│   │   ├── linear_sarsa.py         # Semi-gradient SARSA with linear function approximation
│   │   ├── tile_sarsa.py           # Semi-gradient SARSA with tile coding
│   │   ├── double_dqn.py           # Double DQN with experience replay + target network (PyTorch)
│   │   └── train.py                # Shared SARSA training loop
│   └── utils/                      # Experiment infrastructure
│       ├── __init__.py
│       ├── experiment.py           # RunLogger, ExperimentConfig, ExperimentResult, persistence
│       ├── plotting.py             # Learning curves, comparisons, heatmap, bar charts
│       └── save_load.py            # Save/load agent weights (.npz linear/tile, .pt Double DQN)
├── tests/                          # Test suite (224 tests)
│   ├── run_tests.py                # Standalone runner for all test files (no pytest dependency)
│   ├── test_env.py                 # 75 environment tests
│   ├── test_representations.py     # 41 representation tests
│   ├── test_baselines.py           # 11 baseline agent tests
│   ├── test_experiment.py          # 25 experiment infrastructure tests
│   ├── test_linear_sarsa.py        # 25 linear FA SARSA + training loop tests
│   ├── test_tile_sarsa.py          # 21 tile coding SARSA tests
│   ├── test_double_dqn.py          # 20 Double DQN tests (requires PyTorch)
│   └── test_run_experiments.py     # 6 interruption/resume tests for the experiment runner
├── scripts/                        # Entry points (run from anywhere; paths resolve to the repo root)
│   ├── run_experiments.py          # Main experiment runner (3 algos × 4 reps × 5 seeds, parallel with --jobs)
│   ├── evaluate.py                 # Evaluate baselines + saved weights under the training env (1,200-step limit)
│   ├── generate_plots.py           # results/ → figures/
│   ├── record_all_gifs.py          # weights/ → recordings/ (one GIF per configuration, seed 0)
│   ├── record_gameplay.py          # Watch one trained agent live, or record its GIF
│   ├── progress.py                 # Live progress bar for a running experiment (reads results/run.log)
│   └── run_tabular_demo.py         # Tabular Q-learning demo (motivates function approximation)
├── paper/                          # AAAI-style LaTeX paper
│   ├── main.tex                    # Paper source (figures are read from ../figures/)
│   ├── references.bib
│   ├── aaai.sty, aaai.bst          # AAAI style files
│   └── proposal.tex                # Original project proposal
├── requirements.txt                # Python dependencies
├── .gitignore
└── README.md
```

Generated by the scripts (not present until you run them):

```
├── results/      # One gzipped JSON of per-episode logs per algo×rep (meant to be committed); run logs are ignored
├── weights/      # One checkpoint per seed: <algo>__<rep>_seed<N>.npz (linear, tile) / .pt (Double DQN)
├── figures/      # Plots from scripts/generate_plots.py (also used by the paper)
└── recordings/   # GIFs from scripts/record_all_gifs.py
```

---

## Environment

### Snake Game (`snake_rl/env/snake_env.py`)

A clean, from-scratch implementation of Snake following the **Gymnasium-style interface** (`reset()`, `step()` returning the standard 5-tuple). The environment manages pure game logic and exposes raw state as a dictionary — state representation extraction is handled by separate modules.

#### MDP Formulation

| Component | Details |
|---|---|
| **Grid** | 20 × 20 (configurable) |
| **Actions** | `STRAIGHT (0)`, `LEFT (1)`, `RIGHT (2)` — relative to current heading |
| **Rewards** | +10 (food), -10 (death), -0.1 (per step) |
| **Discount** | γ = 0.95 |
| **Termination** | Wall collision or self-collision (terminated); step limit reached (truncated) |
| **Step limit** | `max_steps_factor × grid_size²` total steps per episode (not reset on eating). Default factor 1 (400 steps); the main experiments use factor 3 (1,200 steps) |
| **Episode** | Starts with snake of length 3 at grid center, facing right |

The action space uses **relative actions** (straight/left/right) rather than absolute directions (up/down/left/right). This avoids the "reverse into yourself" problem entirely — the environment converts relative actions to absolute directions using rotation.

#### Observation Dictionary

`reset()` and `step()` return a raw observation dict containing everything any representation extractor could need:

```python
{
    "snake": [(x, y), ...],   # list of positions, head first
    "food": (x, y),           # current food position
    "direction": (dx, dy),    # current heading as a unit vector
    "score": int,             # food eaten this episode
    "steps": int,             # steps taken this episode
    "grid_size": int          # grid dimension
}
```

#### Key Design Decisions

- **Relative actions over absolute:** Reduces action space from 4 to 3 and eliminates invalid actions (reversing). Direction resolution uses vector rotation (`_turn_left`, `_turn_right`).
- **Max step truncation:** Episodes are capped at `max_steps_factor × grid_size²` to prevent infinite loops where the agent avoids food indefinitely. Truncated episodes set `truncated=True` (distinct from `terminated=True` for deaths). The training loop bootstraps on truncation and drops the bootstrap only on `terminated`. (The previous protocol's results, archived under [Results](#results), were produced before this fix, when truncation was passed to the agents as terminal.)
- **Food placement:** Food spawns uniformly at random on empty cells. When the snake fills the entire grid, food is placed at an impossible location.
- **Configurable rewards:** `reward_food`, `reward_death`, and `reward_step` are constructor parameters for reward shaping experiments.
- **Reproducibility:** Full seeding support via `numpy.random.default_rng`. Same seed + same actions = identical trajectory.

### Rendering (`snake_rl/env/renderer.py`)

Two rendering backends:

- **`AsciiRenderer`**: Terminal-based, no dependencies. Outputs a character grid where `H` = head, `B` = body, `F` = food, `.` = empty. Useful for debugging and logging.
- **`PygameRenderer`**: GUI-based with colored cells, snake eyes that follow the heading direction, food with rounded corners, and a score bar. Lazy-imports pygame so the package works without it installed.

#### Human Play Mode

```bash
python -c "from snake_rl.env.renderer import play_human; play_human()"
```

Arrow keys to control. Auto-restarts on death. Close window to quit. Useful for sanity-checking the environment feels correct.

---

## State Representations

### Design Philosophy

The three representations form a spectrum from **minimal hand-crafted features** (where even tabular methods can work) to **rich high-dimensional features** (where function approximation is essential). This allows studying when and why approximation helps.

All representations are implemented as classes in `snake_rl/representations/features.py` with a common interface:

```python
rep = CompactRepresentation()
state_features = rep.get_state_features(obs)         # shape: (state_dim,)
sa_features = rep.get_features(obs, action)           # shape: (feature_dim,)
```

The `get_features(obs, action)` method constructs state-action features using **one-hot action stacking**: the state feature vector is placed in the block corresponding to the given action, with zeros elsewhere. This gives each action its own weight vector in a linear model.

### Representation 1: Compact Features (11 dimensions)

```python
rep = CompactRepresentation()    # state_dim=11, feature_dim=33
```

A small set of binary features encoding the most essential information:

| Features | Count | Description |
|---|---|---|
| Danger signals | 3 | Binary: danger straight, left, right (wall or body one step away) |
| Direction | 4 | One-hot: current heading (up, down, left, right) |
| Food direction | 4 | Binary: food is above, below, left of, right of head |

This matches the **standard 11-feature design** used in most Snake RL tutorials (Loeber 2020, Zhou 2023). It's highly compressed — the agent knows *what's immediately dangerous* and *where food is*, but nothing about the snake's body layout or spatial structure.

**Frame mismatch.** Food direction and heading are given in the **absolute** grid frame, but actions are **relative** to the heading. Whether "food is left of the head" means "turn LEFT" or "turn RIGHT" depends on the current heading. With one-hot action stacking, a linear model scores each action as a weighted *sum* of features, so it cannot represent this heading × food interaction. Nonlinear approximators (an MLP, or a lookup table such as tile coding on these binary features) can. This is the main reason linear FA fails on this representation (see Key Findings).

### Representation 1b: Compact, Heading-Relative Food (11 dimensions)

```python
rep = CompactRelativeRepresentation()    # state_dim=11, feature_dim=33
```

A **diagnostic** variant of Compact, added to test the frame-mismatch explanation above. It is identical to Compact except that the 4 food bits are expressed relative to the current heading:

| Features | Count | Description |
|---|---|---|
| Danger signals | 3 | Same as Compact |
| Direction | 4 | Same as Compact (one-hot absolute heading) |
| Food direction | 4 | Binary: food is **ahead, behind, left, right** of the head, relative to the heading |

Dimension, information content (absolute food direction can be recovered from heading + relative food) and every hyperparameter match Compact, so a difference in results can only come from the frame of the food features. Preliminary check (linear SARSA, 2 seeds, 3,000 episodes, not part of the reported results): mean score over the final 1,000 episodes rose from 0.65 on Compact to 20.4 on Compact-relative.

### Representation 2: Local Neighborhood (109 dimensions)

```python
rep = LocalNeighborhoodRepresentation()    # state_dim=109, feature_dim=327
```

A 5×5 grid window centered on the snake's head, providing local spatial awareness:

| Features | Count | Description |
|---|---|---|
| Window cells | 100 | 5×5 grid, each cell one-hot as [empty, food, wall, body] |
| Food direction | 4 | Binary: food is above, below, left of, right of head |
| Length bucket | 5 | One-hot: snake length in ranges [1-5, 6-10, 11-20, 21-50, 51+] |

The window uses absolute coordinates (not relative to heading) so spatial patterns are consistent regardless of direction. The window size is configurable.

### Representation 3: Extended Features (126 dimensions)

```python
rep = ExtendedRepresentation()    # state_dim=126, feature_dim=378
```

The richest representation, combining the local neighborhood with continuous-valued distance features:

| Features | Count | Description |
|---|---|---|
| Window cells | 100 | Same 5×5 one-hot grid as Local Neighborhood |
| Food direction | 4 | Binary food direction signals |
| Length bucket | 5 | One-hot length ranges |
| Manhattan distance to food | 1 | Divided by 2 × grid_size (so the maximum is 38/40 = 0.95 on a 20×20 grid) |
| Distance to body (4 dirs) | 4 | Nearest body segment in each cardinal direction, divided by grid_size; **0 if no body in that direction** (so "none" and "adjacent" both sit near 0) |
| Distance to wall (4 dirs) | 4 | Steps to wall in each direction, normalized |
| Normalized snake length | 1 | Length / grid_size² |
| Current direction | 4 | One-hot heading |
| Danger signals | 3 | Binary: same as Compact representation |

**Optional polynomial interactions** (enabled via `include_interactions=True`, adds 12 features for 138 total): degree-2 products between the 3 danger signals and 4 food direction signals. These let a linear model capture conjunctions like "danger ahead AND food up" without a neural network. **These interactions are off in all reported experiments** (`run_experiments.py` uses `ExtendedRepresentation()` with defaults), and they do not include the heading × food interaction that the frame mismatch above requires.

### Performance Benchmarks

Feature extraction speed on a 20×20 grid (machine-dependent; indicative only):

| Representation | Time per call | Feasibility |
|---|---|---|
| Compact | ~2 µs | No bottleneck |
| Local Neighborhood | ~10 µs | No bottleneck |
| Extended | ~18 µs | No bottleneck |

---

## Algorithms

The linear and tile coding agents use **semi-gradient SARSA**. The Double DQN agent uses an **off-policy Double Q-learning target** with experience replay; it accepts `next_action` but ignores it. All three share a common training loop (`snake_rl/agents/train.py`) and conform to the same interface: `.act(obs)`, `.update(obs, action, reward, next_obs, next_action, terminated)`, and `.epsilon`.

### Why On-Policy SARSA

Tsitsiklis and Van Roy (1997) proved that linear TD **prediction** (evaluating a *fixed* policy from on-policy samples) converges with probability 1. Off-policy methods with function approximation can diverge even in simple cases (Baird, 1995). This instability arises from the **deadly triad**: the combination of function approximation, bootstrapping, and off-policy learning (Sutton & Barto, 2018). Using on-policy SARSA removes the off-policy leg of the triad, so divergence of the Baird type is not expected.

It does **not** give a convergence guarantee here. The Tsitsiklis & Van Roy result covers prediction, not control: in semi-gradient SARSA the ε-greedy policy changes discontinuously as the weights change, and the weights can oscillate within a bounded region without converging (Gordon, 2000). Convergence results for linear SARSA need a sufficiently smooth policy-improvement operator (Perkins & Precup, 2003; Melo et al., 2008), which ε-greedy is not. Treat the linear agents as a non-divergent baseline, not a provably convergent one.

### Algorithm 1: Linear FA SARSA (`snake_rl/agents/linear_sarsa.py`)

The action-value function is approximated as a linear combination of features:

```
q̂(s, a; w) = wᵀ x(s, a)
```

The weight update follows the semi-gradient SARSA rule:

```
w ← w + α [R + γ q̂(S', A'; w) - q̂(S, A; w)] x(S, A)
```

For terminal transitions, the bootstrap term is dropped: `w ← w + α [R - q̂(S, A; w)] x(S, A)`.

```python
from snake_rl.agents.linear_sarsa import LinearSarsaAgent
from snake_rl.representations import CompactRepresentation

rep = CompactRepresentation()
agent = LinearSarsaAgent(
    representation=rep,
    alpha=0.01,       # learning rate
    gamma=0.95,       # discount factor
    epsilon=1.0,      # initial exploration rate
    seed=42,
)

# Single step interaction
action = agent.act(obs)
td_error = agent.update(obs, action, reward, next_obs, next_action, terminated)

# Inspect learned weights
stats = agent.get_weight_stats()    # mean, std, norm, etc.
q_vals = agent.q_values(obs)        # Q-values for all 3 actions
```

#### What the Weights Learn

In the previous protocol's run (seed 0 of the compact-representation weights, 20,000 episodes, α=0.01; in git history at commit `2275eb9`) the learned weights show a clear pattern. The danger signals dominate:

| Feature | STRAIGHT weight | LEFT weight | RIGHT weight |
|---|---|---|---|
| `danger_straight` | **-7.61** | +0.02 | -0.63 |
| `danger_left` | +0.04 | **-7.93** | +0.03 |
| `danger_right` | -0.08 | +0.08 | **-7.94** |

All five seeds show the same pattern, with diagonal weights between −7.6 and −8.0. The agent learns strongly negative weights for "danger in the direction of this action", i.e. it avoids walking into walls and its own body. The food-direction weights are smaller (up to about 3 in magnitude) and do not produce food-seeking. This is expected from the frame mismatch described under [Representation 1](#representation-1-compact-features-11-dimensions): the food features are absolute, the actions are relative, and the linear model cannot represent the heading × food interaction needed to map one onto the other.

#### Known Limitation

The linear agents fall into **deterministic action loops** under a greedy policy (ε=0). When the previous run's linear weights were re-evaluated greedily on the 1,200-step environment, 97–100% of episodes end by hitting the step limit rather than by dying. With a −0.1 step penalty and γ=0.95, looping (value ≈ −2) beats dying (−10), so looping is the best this model class can find when it cannot represent food-seeking.

### Algorithm 2: Tile Coding SARSA (`snake_rl/agents/tile_sarsa.py`)

Tile coding automatically constructs binary feature vectors from state features using **multiple overlapping tilings**. The value function remains linear in these tile features:

```
q̂(s, a; w) = Σ w[i]  for each active tile i
```

The implementation uses **hash-based tile coding** to handle high-dimensional inputs (the local and extended representations have 109+ dimensions, making naive tile indexing infeasible). The hash function maps `(tiling_id, tile_coordinates, action)` to a fixed-size weight table.

```python
from snake_rl.agents.tile_sarsa import TileCodingSarsaAgent
from snake_rl.representations import CompactRepresentation

rep = CompactRepresentation()
agent = TileCodingSarsaAgent(
    base_representation=rep,
    n_tilings=8,            # overlapping tilings (use 4 for local/extended)
    n_tiles_per_dim=4,      # tiles per dimension per tiling
    max_size=262_144,       # hash table size
    alpha=0.05,             # learning rate (divided by n_tilings internally)
    gamma=0.95,
    seed=42,
)

# IMPORTANT: initialize feature normalization before training
env = SnakeEnv(grid_size=20, seed=42)
agent.initialize(env)
```

#### Key Design Decisions

- **Alpha divided by n_tilings:** Following the standard convention (Sutton & Barto, 2018, §9.5.4), the learning rate is internally divided by the number of tilings. The user-facing `alpha` parameter is the "effective" rate.
- **Hash-based indexing:** Naive tile coding on 109+ dimensions would require astronomically large index tables. The hash function compresses this to a fixed-size table (default 262,144). Collisions are **not** rare at higher dimensions: after 20,000 training episodes in the previous protocol's run, the tables were about 2% full (compact), about 47% full (local) and about 91% full (extended). At 91% occupancy most new tiles collide.
- **One joint tiling over all dimensions, with uniform offsets:** Every tiling covers all input dimensions at once, and tiling *t* shifts every dimension by the same amount, *t* / (n_tilings × n_tiles_per_dim). That is the diagonal-offset pattern Sutton & Barto (§9.5.4) advise against; they recommend asymmetric offsets.
- **Consequence for binary features:** Inputs are normalized to about [0.01, 0.99], and the largest offset is 7/32 ≈ 0.22. That never moves a 0 or a 1 across a tile boundary, so **for the compact and local representations (all-binary) every tiling produces identical tile coordinates**. The tilings are redundant copies and there is no generalization between distinct feature vectors. Tile coding on these representations is equivalent to a hashed **tabular** lookup over the exact feature vector, with step size α = 0.05 per entry. Only the extended representation, which has continuous features, gets tilings that differ (in about 7 of 126 dimensions on average).
- **Feature normalization:** The `TileCodingRepresentation` wrapper normalizes all input features to [0, 1] before tiling. Ranges are estimated during `agent.initialize(env)` from 1,000 short random rollouts (up to 10 steps each from the start state). Those states are all near the centre with a length-3 snake, so several extended features get far too narrow a range and saturate in real play. Body distance is sampled only over [0, 0.05] (saturates beyond 1 cell), and normalized length only over [0.0075, 0.01] (saturates once the snake is longer than 4).
- **Sparse weight updates:** Only the weights at active tile indices (one per tiling) are updated each step, making updates very efficient.

#### Tile Coding Components

The tile coding system has three layers:

1. **`TileCoder`**: Low-level hash-based tile coder. Takes normalized [0,1] features and returns active tile indices.
2. **`TileCodingRepresentation`**: Wraps any `BaseRepresentation` and handles normalization. Estimates feature ranges from sampled states.
3. **`TileCodingSarsaAgent`**: The full agent combining tile coding with semi-gradient SARSA.

### Algorithm 3: Double DQN (`snake_rl/agents/double_dqn.py`)

The action-value function is approximated by a two-hidden-layer MLP:

```
q̂(s; θ) = W₃ · ReLU(W₂ · ReLU(W₁ · x(s) + b₁) + b₂) + b₃
```

The network takes state features as input and outputs Q-values for all 3 actions simultaneously. Rather than on-policy SARSA, this agent uses **Q-learning with experience replay and a target network** — a deliberate departure from the linear methods motivated by the instability of semi-gradient updates with nonlinear function approximation.

#### Key Design Decisions

- **Experience replay (50k buffer, batch size 64):** Transitions are stored at every step. Once the buffer holds 1,000 transitions, one random mini-batch of 64 is sampled for **one gradient update per environment step**. That is the same number of updates per step as online learning, but each update averages 64 transitions and every transition can be reused many times. Replay also breaks the temporal correlation between consecutive updates.
- **Double DQN target:** The online network selects the greedy next action; the target network scores it. Decoupling action selection from evaluation **reduces** (it does not eliminate) the systematic Q-value overestimation of standard DQN (van Hasselt et al., 2016).

```
target = R + γ · Q_target(S', argmax_a Q_online(S', a))
```

- **Target network:** Hard-copied from the online network every 100 **episodes**, not every fixed number of steps, so the number of gradient steps between syncs grows as episodes get longer (from a few thousand early on to tens of thousands later). It reduces the moving-target instability that comes from bootstrapping against a rapidly changing function approximator.
- **Huber loss (smooth L1):** Replaces MSE. Quadratic for small TD errors, linear for large ones — prevents early noisy TD spikes from dominating gradients.
- **Gradient clipping:** `max_norm=5.0`.
- **Adam optimizer:** Learning rate 0.001.
- **No reward shaping:** The DQN trains on the same environment reward as the SARSA agents (+10 food, −10 death, −0.1 per step). The previous protocol's DQN runs (archived under [Results](#results)) were trained with a distance-based shaping bonus, `0.5 × (prev_dist − curr_dist)` per step (skipped on the eat and death steps), applied to the DQN only. That bonus was not strictly potential-based (it omitted γ and skipped steps), so Ng et al.'s (1999) policy-invariance guarantee did not apply. It was removed to keep the comparison clean.

```python
from snake_rl.agents.double_dqn import DoubleDQNAgent
from snake_rl.representations import CompactRepresentation

rep = CompactRepresentation()
agent = DoubleDQNAgent(
    representation=rep,
    hidden_dims=(256, 128),   # two hidden layers
    alpha=0.001,              # Adam learning rate
    gamma=0.95,
    epsilon=1.0,
    buffer_capacity=50_000,
    batch_size=64,
    target_update_freq=100,
    seed=42,
)
```

#### Network Architecture

For the compact representation (11 input features):

```
Input (11) → Linear(11→256) → ReLU → Linear(256→128) → ReLU → Linear(128→3)
Total parameters: 36,355
```

For the extended representation (126 input features):

```
Input (126) → Linear(126→256) → ReLU → Linear(256→128) → ReLU → Linear(128→3)
Total parameters: 65,795
```

For the local representation (109 input features): 61,443 parameters.

#### Note on the Deadly Triad

Experience replay makes this agent off-policy, reintroducing the third leg of the deadly triad (function approximation + bootstrapping + off-policy learning). The target network and Double DQN mitigate the resulting instability empirically. This is a deliberate trade-off: replay lets each update average 64 decorrelated transitions and reuse past data, and empirically that outweighs the theoretical cost at this scale. No ablation in this repo isolates the contribution of replay or the target network.

---

## Training Loop (`snake_rl/agents/train.py`)

A generic SARSA-style training loop shared by all three algorithms. It handles the on-policy action selection pattern that SARSA requires. The Double DQN agent receives A' but ignores it and uses its own max-based target.

### SARSA Episode Flow

```
1. Observe S, choose A (ε-greedy)
2. Take A, observe R, S'
3. If S' is terminal (death): update with (S, A, R, terminated=True), end episode
4. Else: choose A' (ε-greedy), update with (S, A, R, S', A'), set S←S', A←A'
5. If the step limit was hit (truncated): end episode (the update in step 4 still bootstrapped); else go to 2
```

> Truncation bootstraps; only death drops the bootstrap term (Pardo et al., 2018). The previous protocol's results (archived under [Results](#results)) predate this fix, when truncation was treated as terminal.

The key difference from Q-learning: step 4 selects A' using the *current policy* (including exploration), not the greedy action. This makes SARSA on-policy — it learns the value of the policy it's actually following.

### Single Training Run

```python
from snake_rl.agents.train import train_sarsa
from snake_rl.utils.experiment import ExperimentConfig

config = ExperimentConfig(
    algorithm="linear_sarsa",
    representation="compact",
    n_episodes=10000,
    grid_size=20,
    gamma=0.95,
    epsilon_start=1.0,
    epsilon_end=0.01,
    epsilon_decay_fraction=0.8,
    alpha=0.01,
)

logger = train_sarsa(agent, env, config, print_every=1000)
```

Output during training (format only; scores, TD errors and times are illustrative and vary by seed and machine):

```
Episode   1000/10000 | Avg score:   0.17 | Max:   3 | Eps: 0.876 | TD err: 0.801 | Time: 1s
Episode   2000/10000 | Avg score:   0.24 | Max:   3 | Eps: 0.753 | TD err: 0.612 | Time: 4s
Episode   3000/10000 | Avg score:   0.39 | Max:   5 | Eps: 0.629 | TD err: 0.514 | Time: 7s
...
```

### Multi-Seed Experiment

```python
from snake_rl.agents.train import run_experiment

result = run_experiment(
    agent_factory=lambda seed: LinearSarsaAgent(rep, alpha=0.01, seed=seed),
    config=config,
    seeds=[0, 1, 2, 3, 4],
    print_every=1000,
)

perf = result.final_performance(last_n=1000)
print(f"Mean final score: {perf['mean_score']:.2f} ± {perf['std_score']:.2f}")
```

Note: `run_experiment` builds a plain `SnakeEnv` (400-step limit, no shaping). The reported results come from `scripts/run_experiments.py`, which uses a 1,200-step limit.

### Agent End-of-Episode Hook

The training loop calls `agent.on_episode_end()` after each episode if the method exists. The Double DQN agent uses this for target network updates. Linear and tile coding agents don't need it.

---

## Baseline Agents

### Random Agent

Uniform random action selection. Provides the **lower bound** — any learned policy should beat this convincingly.

### Greedy Heuristic Agent

A hand-coded policy that moves toward food while avoiding immediate danger. Represents what a simple rule-based agent can achieve **without any learning**.

### Baseline Results (200 episodes, 20×20 grid)

The step limit matters a lot for the greedy heuristic, so results are shown under both limits. **Compare RL agents against the 1,200-step row**, which matches the training environment.

| Agent | Step limit | Mean Score | Std | Max Score | Mean Steps | How episodes end |
|---|---|---|---|---|---|---|
| Random | 400 | 0.15 | 0.38 | 2 | 66.2 | Wall 89%, self 11% |
| Greedy Heuristic | 400 (default env) | 22.89 | 6.00 | 33 | 329.9 | Self-collision 52%, **step limit 48%** |
| Random | 1,200 | 0.15 | 0.38 | 2 | 66.2 | Wall 89%, self 11% |
| Greedy Heuristic | **1,200 (as in experiments)** | **27.32** | 10.84 | 70 | 413.8 | Self-collision 97%, wall 2.5%, step limit 0.5% |

Under the 400-step limit, almost half of the greedy heuristic's episodes are cut off while it is still alive, which caps its score. The 1,200-step rows were measured with env seed 0 and can be reproduced with `python scripts/evaluate.py --baselines-only --episodes 200`.

---

## Results

> **Pending re-run.** The experimental protocol has changed since the last results were produced:
> - reward shaping removed (it was applied to the Double DQN only)
> - time-limit truncation now bootstraps instead of being treated as death
> - the diagnostic Compact-relative representation added
> - the DQN identifier renamed to `double_dqn`
>
> The previous protocol's results therefore no longer describe this code. Its weights, figures, recordings and paper PDF have been removed from the working tree (they remain in git history, commit `2275eb9`). Re-run the matrix with the steps in [Running the Experiments](#running-the-experiments); this section, the figures and the paper will be updated from the new results.

<details>
<summary>Previous protocol's results (for reference only; superseded)</summary>

These were produced with DQN-only reward shaping and with truncation treated as terminal, on the original 3×3 matrix.

Full experimental matrix: 20,000 episodes × 5 random seeds, 20×20 grid, 1,200-step limit. Each cell is the mean score over the **final 1,000 training episodes** (ε = 0.01, not a separate greedy evaluation), averaged across seeds, ± the population std (`ddof=0`) of the 5 per-seed means. With n = 5 these std values are rough; they are not confidence intervals.

| | Compact (11d) | Local (109d) | Extended (126d) |
|---|---|---|---|
| **Linear FA** | 0.80 ± 0.07 | 0.67 ± 0.03 | 3.90 ± 0.98 |
| **Tile Coding** | 22.69 ± 0.54 | 3.21 ± 0.17 | 1.32 ± 0.03 |
| **Double DQN** | 24.26 ± 0.39 | 22.51 ± 0.38 | **29.05 ± 0.32** |
| *Greedy heuristic (no learning, 1,200-step limit)* | *27.32* | *27.32* | *27.32* |

#### Re-evaluation of that protocol's weights

That run's per-episode result files were never committed, so the table above cannot be regenerated. Re-evaluating that run's weights (40 episodes per seed, 1,200-step limit) gives the numbers below. Those weights are in git history (commit `2275eb9`).

| | Compact | Local | Extended |
|---|---|---|---|
| Linear FA, ε=0.01 / greedy | 0.41 / 0.17 | 0.60 / 0.18 | **0.25** / 0.14 |
| Tile Coding, ε=0.01 / greedy | 23.10 / 26.72 | 3.17 / 3.27 | 1.30 / 1.17 |
| Double DQN, ε=0.01 / greedy | 23.28 / 29.23 | 22.87 / 25.76 | 29.39 / 33.05 |

The tile and DQN rows agree with the table. **The linear row does not.** In particular, linear × extended scores 0.25 from that run's weights, against 3.90 in the table. Either those linear weights came from a different run, or the linear policy kept oscillating late in training (the table's ±0.98 across seeds suggests it was unstable). Treat the linear numbers, and especially 3.90, as unconfirmed.

### Key Findings

**Tile coding's performance degrades sharply with dimensionality, mainly because it stops generalizing.** Tile × compact (22.69) outperforms tile × local (3.21) by ~7× and tile × extended (1.32) by ~17×. On the all-binary compact and local representations every tiling is identical (see [Tile coding design](#key-design-decisions-1)), so the agent is effectively a lookup table.
- **Compact:** about 253 distinct states, so a table works well. This is the same regime as the tabular demo.
- **Local:** almost every 109-bit window pattern is its own entry, with nothing shared between similar states.
- **Extended:** hash collisions add to this (the table is about 91% full), and the continuous features saturate because their ranges were estimated only from states near the start.

Collisions are therefore a secondary cause, and the main cause is lack of generalization. Proper tile coding with subset tilings and asymmetric offsets would probably behave very differently.

**Double DQN is more robust to representation choice than tile coding.** Double DQN scores (24.26 / 22.51 / 29.05) stay competitive across all three representations, while tile coding's collapse with dimensionality (22.69 → 3.21 → 1.32). The gap is starkest on extended: 29.05 vs 1.32, a 22× difference on the same representation. In these runs the DQN also had reward shaping, replay and a target network, so this is not a pure comparison of function approximators.

**Double DQN vs the greedy heuristic.** Under the same 1,200-step limit the heuristic scores 27.32. DQN × extended (29.05) beats it by about 6% on the training metric (greedy policy vs greedy policy: 33.05 vs 27.32, about +21%). DQN × compact (24.26) and DQN × local (22.51) score **below** the heuristic on the training metric.

**Seed-to-seed variance.** The DQN's std across seeds is ±0.39 / ±0.38 / ±0.32. With 5 seeds these differences are well within sampling noise, so no trend in variance can be claimed.

**Linear FA fails because the features are in the wrong frame, not because linear FA can't learn.** The compact food features are absolute while actions are relative to the heading, and a per-action linear model cannot represent the heading × food interaction needed to connect them (see [Representation 1](#representation-1-compact-features-11-dimensions)). The local and extended representations share the same absolute-frame food features. Extended's reported advantage (3.90 vs 0.80) was **not** caused by interaction terms, because those are disabled in the experiments, and it does not reproduce from that run's weights (0.25). The [Compact-relative](#representation-1b-compact-heading-relative-food-11-dimensions) representation tests this directly by changing only the food frame. A preliminary 2-seed, 3,000-episode check took linear SARSA from 0.65 to 20.4; full 5-seed, 20,000-episode results are pending a re-run.

**Linear FA learns danger avoidance reliably.** The learned weights for "danger in this action's direction" are about −7.6 to −8.0 across seeds, so the agent strongly avoids collisions. Food-direction weights do not produce food-seeking, and under greedy evaluation (ε=0) the policy loops until the step limit in 97–100% of episodes on all three representations.

</details>

---

## Experiment Infrastructure

### Run Logging (`RunLogger`)

Tracks per-episode metrics during a single training run: scores, cumulative rewards, step counts, epsilon values, death causes, and wall-clock timestamps. Supports smoothed curves via moving average.

### Experiment Configuration (`ExperimentConfig`)

Dataclass holding all hyperparameters for one algorithm × representation pair. Fully serializable to/from JSON.

### Multi-Seed Results (`ExperimentResult`)

Aggregates `RunLogger` objects across multiple random seeds. Computes mean/std learning curves, final performance statistics, and convergence episode estimates.

### Persistence

JSON-based save/load for all experiment results:

```python
from snake_rl.utils.experiment import save_results, load_results

save_results(result, "results/linear_sarsa__compact.json.gz")   # .gz → compressed; .json → plain
loaded = load_results("results/linear_sarsa__compact.json.gz")
```

### Epsilon Schedule

Linear decay from `epsilon_start` to `epsilon_end` over a configurable fraction of total episodes.

### Plotting

Six plot functions, all save to file and return the matplotlib figure:

| Function | Description |
|---|---|
| `plot_learning_curve` | Single experiment with confidence band across seeds |
| `plot_reward_curve` | Same for cumulative reward |
| `plot_comparison` | Multiple experiments overlaid on one plot |
| `plot_comparison_by_representation` | 3-panel figure, one per representation |
| `plot_final_performance_table` | Bar chart of final scores across all configurations |
| `plot_performance_heatmap` | 3×3 heatmap of final scores (algorithm × representation) |

---

## Experimental Setup

Full 3×4 matrix: 20,000 episodes × 5 random seeds × 12 configurations (Compact-relative added as a diagnostic), 20×20 grid, 1,200-step limit (`max_steps_factor=3`), γ = 0.95, ε decayed linearly from 1.0 to 0.01 over the first 80% of episodes. No reward shaping is used for any agent. Also included: baselines (random, greedy heuristic) and a tabular Q-learning demonstration (10×10 grid, 100-step limit, 3,000 episodes) showing where tabular methods break down.

| | Compact (11d) | Compact-relative (11d) | Local (109d) | Extended (126d) |
|---|---|---|---|---|
| **Linear FA** | α=0.01 | α=0.01 | α=0.01 | α=0.01 |
| **Tile Coding** | α=0.05, 8 tilings | α=0.05, 8 tilings | α=0.05, 4 tilings | α=0.05, 4 tilings |
| **Double DQN** | α=0.001, (256,128) | α=0.001, (256,128) | α=0.001, (256,128) | α=0.001, (256,128) |

Tile coding uses fewer tilings for local/extended (4 vs 8) to save compute: the tile coder loops over every dimension in Python for every tiling and action. Because all tilings coincide on binary features (see the tile coding section), extra tilings add no resolution there anyway.

---

## Setup and Installation

### Requirements

- Python 3.10+
- NumPy
- Pygame (for visual rendering and human play)
- Matplotlib (for plotting)
- PyTorch (for Double DQN agent)
- Pillow (for GIF recording)

Exact pinned versions are in `requirements.txt`; CI runs on Python 3.13.

### Installation

```bash
git clone https://github.com/Kiran1510/rl-function-approximation-benchmark.git
cd rl-function-approximation-benchmark
pip install -r requirements.txt
```

### Quick Start

```bash
# Run all 224 tests
pytest tests/ -q

# Or without pytest: the standalone runner covers every test file,
# and each test file can also be run on its own
python tests/run_tests.py
python tests/test_representations.py
python tests/test_baselines.py
python tests/test_experiment.py
python tests/test_linear_sarsa.py
python tests/test_tile_sarsa.py
python tests/test_double_dqn.py

# Play Snake manually
python -c "from snake_rl.env.renderer import play_human; play_human()"

# Quick training demo (Tile Coding, 3k episodes)
python -c "
from snake_rl.env import SnakeEnv
from snake_rl.representations import CompactRepresentation
from snake_rl.agents.tile_sarsa import TileCodingSarsaAgent
from snake_rl.agents.train import train_sarsa
from snake_rl.utils.experiment import ExperimentConfig

config = ExperimentConfig(
    algorithm='tile_sarsa', representation='compact',
    n_episodes=3000, grid_size=10, alpha=0.05,
)
rep = CompactRepresentation()
agent = TileCodingSarsaAgent(rep, n_tilings=8, alpha=0.05, seed=42)
env = SnakeEnv(grid_size=10, seed=42)
agent.initialize(env)
logger = train_sarsa(agent, env, config, print_every=500)
print(f'Final avg score: {sum(logger.scores[-500:])/500:.2f}')
"
```

### Running the Experiments

Set up the environment once (any Python 3.10+; CI uses 3.13):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Recommended way to run the full matrix (3 algorithms × 4 representations × 5 seeds, 20,000 episodes each):

```bash
.venv/bin/python scripts/run_experiments.py --parallel --resume --detach
python3 scripts/progress.py --watch        # live progress bar; Ctrl-C only stops the viewer
```

- **`--detach`** starts the run in the background in its own process session, so closing the terminal (or the tool that launched it) does not stop it. On macOS it also keeps the machine from idle-sleeping (`caffeinate -i`). Output goes to `results/run.log`, and an older log is renamed `run.<timestamp>.log`. The launcher prints the run's PID and the command that stops it (`kill -- -<pid>`).
- **`--parallel`** runs every (configuration, seed) pair as its own task, with one worker per CPU core; `--jobs N` sets the count instead. Each worker is limited to one BLAS/PyTorch thread.
- **Interruptions:**
  - Every seed is saved the moment it finishes: its weights first, then `results/seeds/<algo>__<rep>_seed<N>.json.gz`, both written atomically.
  - Each configuration's combined `results/<algorithm>__<rep>.json.gz` (e.g. `double_dqn__compact.json.gz`) is written once all its seeds are in.
  - **`--resume`** skips finished configurations, reuses finished seeds whose configuration matches, and retrains only what is missing. An interruption (crash, reboot, kill) therefore loses at most the seeds that were mid-training.
  - It is safe to pass `--resume` on a fresh start.
- **Progress viewer:** it reports a run as **STOPPED** if no `run_experiments.py` process is alive and the run did not finish, and warns if a live run's log goes silent for 30 minutes.
- **No GPU needed:** the run is CPU-bound and takes a few hours on a 10-core laptop. The network is small, and each update waits on one step of the Python environment.

Other invocations:

```bash
.venv/bin/python scripts/run_experiments.py --algo dqn --rep compact --jobs 5   # one configuration, foreground
.venv/bin/python scripts/run_experiments.py --quick --parallel                  # 2,000 episodes, 2 seeds
```

Algorithm keys are `linear`, `tile` and `dqn`; representation keys are `compact`, `compact_relative`, `local` and `extended`.

After a run:

```bash
python scripts/generate_plots.py               # figures/ from results/
python scripts/evaluate.py                     # greedy evaluation of baselines + saved agents
python scripts/evaluate.py --epsilon 0.01      # same, at the training-time ε
python scripts/record_all_gifs.py              # recordings/ from weights/ (seed 0)
python scripts/record_gameplay.py --watch dqn extended --seed 2   # watch one agent live
```

### Building the paper

The paper reads its figures directly from `figures/`, so generate the plots first. You need a LaTeX distribution (e.g. MacTeX or BasicTeX); `tectonic main.tex` also works.

```bash
python scripts/generate_plots.py
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main   # → paper/main.pdf
```

---

## Testing

The project has **224 tests** organized across 8 test files:

| Test File | Count | Covers |
|---|---|---|
| `test_env.py` | 75 | Direction helpers, reset, step mechanics, food, collisions, truncation, observations, reproducibility, rendering, edge cases, statistical sanity |
| `test_representations.py` | 41 | All 4 representations: dimensions, shapes, binary features, one-hot structure, danger detection, food direction, wall distances, body scanning, normalization, cross-representation consistency, performance benchmarks |
| `test_baselines.py` | 11 | Random agent, greedy heuristic (wall avoidance, food seeking, beats random), evaluation utility |
| `test_experiment.py` | 25 | RunLogger, ExperimentConfig, ExperimentResult, serialization, persistence, epsilon schedule |
| `test_linear_sarsa.py` | 25 | Agent mechanics (Q-values, action selection, weight updates, terminal vs non-terminal), training loop (epsilon decay, logging, all representations, truncation bootstraps but death does not), learning sanity (score improvement, danger weight analysis) |
| `test_tile_sarsa.py` | 21 | Tile coder (active tiles, uniqueness, hashing, nearby/distant state sharing), normalization, agent mechanics, sparsity, all representations, learning sanity |
| `test_double_dqn.py` | 20 | QNetwork architecture (including the documented parameter counts), agent mechanics, gradient updates, target network init/sync, training with all representations, NaN safety, learning sanity. Requires PyTorch |
| `test_run_experiments.py` | 6 | Runner interruption handling: per-seed saving, `--resume` retrains only missing seeds, ignores seeds from a different config or without weights, skips finished configs, no leftover temp files |

All tests run under both **pytest** (`pytest tests/ -v`) and the **standalone runner** (`python tests/run_tests.py`), which discovers every `tests/test_*.py` file and needs no external testing framework. The other test files can also be run on their own (`python tests/test_<name>.py`); `test_env.py` needs pytest or the runner.

---

## References

- Sutton, R. S. & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Tsitsiklis, J. N. & Van Roy, B. (1997). An analysis of temporal-difference learning with function approximation. *IEEE Transactions on Automatic Control*, 42(5), 674–690.
- Baird, L. (1995). Residual algorithms: Reinforcement learning with function approximation. *ICML*.
- van Hasselt, H. et al. (2018). Deep reinforcement learning and the deadly triad. *arXiv:1812.02648*.
- Sherstov, A. A. & Stone, P. (2005). Function approximation via tile coding: Automating parameter choice. *SARA*, Springer LNAI 3607.
- Sammut Bonnici, R., Saliba, C., Caligari, G. E. & Bugeja, M. (2022). Exploring reinforcement learning: A case study applied to the popular Snake game. In *Disruptive Technologies in Media, Arts and Design*, Springer LNNS vol. 382, 169–192.
- van Hasselt, H., Guez, A. & Silver, D. (2016). Deep reinforcement learning with double Q-learning. *AAAI*, 2094–2100.
- Gordon, G. J. (2000). Reinforcement learning with function approximation converges to a region. *NIPS 13*.
- Perkins, T. J. & Precup, D. (2003). A convergent form of approximate policy iteration. *NIPS 15*.
- Melo, F. S., Meyn, S. P. & Ribeiro, M. I. (2008). An analysis of reinforcement learning with function approximation. *ICML*.
- Pardo, F., Tavakoli, A., Levdik, V. & Kormushev, P. (2018). Time limits in reinforcement learning. *ICML*.
- Liang, Y. et al. (2016). State of the art control of Atari games using shallow reinforcement learning. *AAMAS*.
- Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518(7540), 529–533.
- Tesauro, G. (1995). Temporal difference learning and TD-Gammon. *Communications of the ACM*, 38(3), 58–68.
- Ng, A. Y., Harada, D. & Russell, S. (1999). Policy invariance under reward transformations: Theory and application to reward shaping. *ICML*.

The paper's bibliography is in `paper/references.bib`. The original proposal (`paper/proposal.tex`) has a 25-item reference list.

---

## License

This project is part of coursework for CS 5180 at Northeastern University. Not intended for redistribution.
