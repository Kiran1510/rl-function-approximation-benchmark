# Snake RL: features vs. function approximators

This project trains six reinforcement learning agents (linear models, tile coding and neural networks) on six state representations of Snake, with 10 seeds each, and asks which matters more: the approximator or the features. The short answer is the features, specifically whether they are expressed relative to the snake's heading. With heading-relative features, a plain linear model scores 44, about 6 points behind the best neural network. With the same information in board coordinates it scores close to zero.

The full write-up is in the [paper](paper/main.pdf). The experimental plan was fixed in [PROTOCOL.md](PROTOCOL.md) before any of the runs below.

<table>
<tr>
<th>Linear SARSA, Local features (board frame)</th>
<th>Same model, Local features (heading frame)</th>
</tr>
<tr>
<td><img src="recordings/full/linear_sarsa__local.gif" width="360"></td>
<td><img src="recordings/full/linear_sarsa__local_relative.gif" width="360"></td>
</tr>
<tr>
<td align="center">Greedy score 0.4. It avoids walls, then loops until the episode times out.</td>
<td align="center">Greedy score 36.8. Same 339-weight model and training setup.</td>
</tr>
</table>

The two agents see the same information. The only difference is that on the right, the 5×5 window and the food direction turn with the snake, so "up" means "ahead of the snake". Each agent uses its own tuned step size.

## Summary

- The heading frame decides whether a linear model works at all. It adds 36 points on the Local features and 40 on Extended (greedy score, both clear in the pre-registered tests). The neural networks barely notice the frame, since they can learn the needed interaction themselves.
- Once the features are in the heading frame, the choice of approximator matters much less. On Extended-relative, linear SARSA (44.1), subset tile coding (47.8), online neural SARSA (47.1) and Double DQN (49.8) are all within 6 points of each other.
- Tile coding works on high-dimensional inputs when the tilings are built over small subsets of features. Joint tiling over all features collapses there (1.5 to 5), the subset version reaches 34 to 48. The difference is 25.7 points averaged over all six representations.
- Experience replay and a target network help less than I expected. Double DQN beats online neural SARSA (same network, no replay, no target network) by 2.7 points on average, mostly on the small Compact features. On the larger representations they are within about 1 point, except Extended-relative, where the DQN is 2.7 points ahead.
- No agent comes close to a simple planning player (62.9), which only searches for a shortest safe path to the food. The best agent beats the greedy heuristic (26.8) by 23 points.

## Setup

The environment is a 20×20 grid with 3 relative actions (straight, turn left, turn right). Rewards are +10 for food, −10 for dying and −0.1 per step, with no reward shaping, and episodes are capped at 1,200 steps. Every agent trains for 20,000 episodes, with ε decaying linearly from 1.0 to 0.01 over the first 16,000.

The six learners are built so that neighbouring ones differ in one thing at a time:

| Learner | What it is | Differs from the row above in |
|---|---|---|
| Linear SARSA | One weight per feature per action, semi-gradient SARSA, plain SGD | |
| Linear SARSA (Adam) | Same model, Adam on a Huber loss | optimizer and loss |
| Tile coding (joint) | Hashed tilings over all features jointly (8 on Compact, 4 on Local and Extended) | the features (tile coding) |
| Tile coding (subsets) | Many small tilings over pairs and triples of features | tiling structure |
| Neural SARSA | MLP (256, 128), online SARSA, Adam, Huber, no replay | the model (a network) |
| Double DQN | Same MLP, replay buffer, target network, Double-Q target | replay, target net, off-policy target |

The representations come in pairs. Each base representation exists in the board frame and in the heading frame, with the same size and the same information:

| Representation | Dims | Contents |
|---|---|---|
| Compact | 11 | Danger straight/left/right, heading, food direction (the standard tutorial features) |
| Local | 113 | 5×5 window around the head (empty/food/wall/body per cell), food direction, length bucket, heading |
| Extended | 126 | Local, plus distances to food, walls and body, and danger bits |

In the heading-relative version, the food direction, the window and (on Extended) the body and wall distances are measured ahead/behind/left/right of the snake instead of up/down/left/right. The absolute heading is kept in both versions. A linear model then no longer needs a heading × food interaction to map the features onto relative actions.

## How it was run

1. Write down the plan first. [PROTOCOL.md](PROTOCOL.md) fixes the learners, the step-size grids, the selection rule, the four primary comparisons and how each result would be read. It was committed before the sweep started.
2. Step-size sweep. Every learner × representation × step size trains on two separate sweep seeds, and the step size with the best greedy score is picked. One documented deviation: where the best value sat at the edge of its grid and clearly beat its neighbour, the grid was extended by one step before the final runs.
3. Final runs. 36 configurations × 10 seeds, about 14 hours on a 10-core laptop (plus 12 hours for the sweep).
4. Evaluation. Each seed's final weights play 100 greedy games (ε = 0). Every policy, baselines included, plays on the same environment seeds.

## Results

<img src="figures/heatmap_greedy.png" width="720">

Greedy score of the final weights, mean over 10 seeds × 100 games. On the same environment seeds, a random policy scores 0.1, the greedy heuristic (move toward the food unless it is fatal) 26.8 and the planning player 62.9. The planner hits the 1,200-step limit in 77% of its games; with a 5,000-step limit it scores 117.

The four pre-registered comparisons, one family, Holm-corrected:

| | Comparison | Difference | 95% CI | p (Holm) |
|---|---|---|---|---|
| P1 | Linear SARSA, Local-relative − Local | +36.3 | [35.6, 37.0] | 0.008 |
| P2 | Linear SARSA, Extended-relative − Extended | +39.6 | [37.0, 42.2] | 0.008 |
| P3 | Double DQN − neural SARSA, mean over 6 representations | +2.7 | [1.7, 3.5] | 0.008 |
| P4 | Subset tiles − joint tiles, mean over 6 representations | +25.7 | [25.2, 26.2] | 0.008 |

All four are clear. With 10 seeds, 0.008 is the smallest p-value the test can give after Holm's adjustment over the four comparisons (2/1024 ≈ 0.002 before it, reached when every seed's difference has the same sign). Everything else below is exploratory and reported with intervals only.

![Learning curves](figures/comparison_by_representation.png)

Training curves (100-episode moving average, ±1 std over seeds). Most curves jump around episode 16k, when ε reaches its floor and random moves stop killing the snake.

## Findings

### 1. The frame decides the linear model

<img src="figures/frame_effect.png" width="820">

The actions are relative to the snake (straight, left, right), but the standard features describe the board (up, down, left, right). Mapping one onto the other needs a heading × food interaction, which a linear model can't represent since it only adds up weighted features. This is the textbook limitation of linear models (Sutton & Barto, §9.5), so the failure itself is expected. What the experiment adds is how large it is and that it holds on every representation: +22 on Compact, +36 on Local and +40 on Extended for linear SARSA, and +22, +37 and +31 with Adam.

In the board frame, greedy linear SARSA mostly loops until the step limit (69% to 90% of games). With the −0.1 step penalty and γ = 0.95, looping is worth about −2 and dying −10, so looping is the best policy the model can find when it can't work out where the food is.

In the heading frame, the policy is visible in the weights (Compact-relative, mean over 10 seeds):

| Food weights | Food ahead | Food behind | Food left | Food right |
|---|---|---|---|---|
| STRAIGHT | +4.37 | −1.98 | −5.50 | −4.85 |
| LEFT | −3.83 | −4.16 | +1.34 | −0.26 |
| RIGHT | −4.96 | −4.55 | −0.66 | +1.21 |

Each action has its only positive food weight in the direction it moves.

The other learners work as controls. The networks change by −3.3 to +2.7 points between frames, and the joint tile coder not at all. Subset tile coding gains 3.2 to 4.2 points from the heading frame on every representation, probably because its tilings only see a few features at a time.

### 2. Tile coding needs the right tilings

The joint tile coder shifts every tiling by the same offset in every dimension. On 0/1 features that offset never moves a value across a tile boundary, so all tilings pick the same tile and the coder becomes a hashed lookup table. That works on Compact, where only a few hundred distinct states occur (28.5), and fails on Local and Extended, where almost every state is new (5.0 and 1.5). Its hash table also ends up 55% full on Local and 93% on Extended.

The subset coder builds many small tilings instead: every pair of non-window features, heading × each window cell, and 64 random triples of window cells, with asymmetric offsets. That is 55 tilings on Compact, 167 on Local and 414 on Extended, filling under 7% of the same table. It matches the joint coder on Compact and is 29 to 46 points better on the larger representations, ending up level with the networks on Extended-relative.

### 3. Replay and target networks matter less than I thought

Online neural SARSA, with no replay and no target network, is often expected to struggle because consecutive updates interfere with each other. Here it is level with Double DQN on Local and Extended (differences between −0.8 and +0.4), behind on Compact (−10.2) and Compact-relative (−4.4), and behind by 2.7 on Extended-relative. Most of P3's +2.7 comes from the Compact features. Online neural SARSA on Compact is also unstable: one of its ten seeds collapsed to 0.8.

One caveat: both network learners picked the smallest step size in their grid on every Local and Extended representation, even after the one-step extension. Smaller step sizes might help both, so this comparison is between two possibly under-tuned agents.

Adam with a Huber loss did not help the linear model. It is level or worse than plain SGD everywhere except Local-relative (+1.5), and less stable across seeds on Compact-relative and Extended-relative.

### 4. Cost

Per seed, with ten runs at a time on an M1 Max laptop: linear SARSA trains in 1.5 to 6.6 minutes, the subset tile coder in 4.5 to 17, neural SARSA in 23 to 52 and Double DQN in 46 to 85. On Extended-relative, linear SARSA reaches 89% of the best DQN's score at under a tenth of the training time.

## All 36 agents

| | Compact | Compact-rel | Local | Local-rel | Extended | Extended-rel |
|---|---|---|---|---|---|---|
| Linear | <img src="recordings/linear_sarsa__compact.gif" width="120"> | <img src="recordings/linear_sarsa__compact_relative.gif" width="120"> | <img src="recordings/linear_sarsa__local.gif" width="120"> | <img src="recordings/linear_sarsa__local_relative.gif" width="120"> | <img src="recordings/linear_sarsa__extended.gif" width="120"> | <img src="recordings/linear_sarsa__extended_relative.gif" width="120"> |
| Linear (Adam) | <img src="recordings/linear_sarsa_adam__compact.gif" width="120"> | <img src="recordings/linear_sarsa_adam__compact_relative.gif" width="120"> | <img src="recordings/linear_sarsa_adam__local.gif" width="120"> | <img src="recordings/linear_sarsa_adam__local_relative.gif" width="120"> | <img src="recordings/linear_sarsa_adam__extended.gif" width="120"> | <img src="recordings/linear_sarsa_adam__extended_relative.gif" width="120"> |
| Tiles (joint) | <img src="recordings/tile_joint_sarsa__compact.gif" width="120"> | <img src="recordings/tile_joint_sarsa__compact_relative.gif" width="120"> | <img src="recordings/tile_joint_sarsa__local.gif" width="120"> | <img src="recordings/tile_joint_sarsa__local_relative.gif" width="120"> | <img src="recordings/tile_joint_sarsa__extended.gif" width="120"> | <img src="recordings/tile_joint_sarsa__extended_relative.gif" width="120"> |
| Tiles (subsets) | <img src="recordings/tile_subset_sarsa__compact.gif" width="120"> | <img src="recordings/tile_subset_sarsa__compact_relative.gif" width="120"> | <img src="recordings/tile_subset_sarsa__local.gif" width="120"> | <img src="recordings/tile_subset_sarsa__local_relative.gif" width="120"> | <img src="recordings/tile_subset_sarsa__extended.gif" width="120"> | <img src="recordings/tile_subset_sarsa__extended_relative.gif" width="120"> |
| Neural SARSA | <img src="recordings/neural_sarsa__compact.gif" width="120"> | <img src="recordings/neural_sarsa__compact_relative.gif" width="120"> | <img src="recordings/neural_sarsa__local.gif" width="120"> | <img src="recordings/neural_sarsa__local_relative.gif" width="120"> | <img src="recordings/neural_sarsa__extended.gif" width="120"> | <img src="recordings/neural_sarsa__extended_relative.gif" width="120"> |
| Double DQN | <img src="recordings/double_dqn__compact.gif" width="120"> | <img src="recordings/double_dqn__compact_relative.gif" width="120"> | <img src="recordings/double_dqn__local.gif" width="120"> | <img src="recordings/double_dqn__local_relative.gif" width="120"> | <img src="recordings/double_dqn__extended.gif" width="120"> | <img src="recordings/double_dqn__extended_relative.gif" width="120"> |

Seed 0 of each configuration, playing greedily. Each clip shows 3 games, cut off at 300 steps. The best agent (Double DQN, Extended-relative) is also in [full size](recordings/full/double_dqn__extended_relative.gif).

## Caveats

- Step sizes were tuned on two sweep seeds, which can't reliably separate neighbouring values. 19 of the 36 final choices are still at an edge of their grid, including both network learners on all Local and Extended representations. Nothing else was tuned.
- The learner contrasts are designed to differ in one thing each, but some "one things" are bundles: Double DQN vs. neural SARSA changes replay, the target network, the Double-Q target and the batch size together.
- The subset tilings were designed with the heading × cell interaction in mind, so the subset coder gets some help from my choice of subsets.
- The planning player is capped by the 1,200-step limit (77% of its games end there), so 62.9 understates it. The greedy heuristic is a weak baseline that dies by self-collision in 99% of games.
- One game, one grid size, 10 seeds.

## Running it

The pinned packages need Python 3.10 to 3.13 (3.12 or 3.13 for the JAX version; CI uses 3.13). NumPy 2.1.3, pygame 2.6.1 and Matplotlib 3.10.0 have no wheels for Python 3.14, so a plain `python3` that is 3.14 tries to build them from source.

```bash
git clone https://github.com/Kiran1510/rl-function-approximation-benchmark.git
cd rl-function-approximation-benchmark
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python tests/run_tests.py                                                    # 325 tests (26 skipped without JAX)
.venv/bin/python -c "from snake_rl.env.renderer import play_human; play_human()"        # play the game yourself
.venv/bin/python scripts/record_gameplay.py --watch dqn extended_relative               # watch a trained agent
```

The trained weights, training logs, evaluation and comparisons are all in the repository, so the figures and tables can be checked without training anything. To reproduce everything from scratch (about 26 hours on a 10-core laptop, CPU only):

```bash
.venv/bin/python scripts/run_experiments.py --stage sweep --parallel --resume --detach   # step-size sweep
.venv/bin/python scripts/run_experiments.py --select                                    # pick step sizes
.venv/bin/python scripts/run_experiments.py --parallel --resume --detach                # final runs
.venv/bin/python scripts/progress.py --watch                                            # live progress
```

`--detach` keeps a run going after the terminal is closed (and keeps the Mac awake), and `--resume` continues after a crash or reboot, since each seed is saved as soon as it finishes. Use `--algo` (`linear`, `linear_adam`, `tile_joint`, `tile_subset`, `nsarsa`, `dqn`) and `--rep` (`compact`, `local`, `extended`, each also with `_relative`) to run a subset, or `--quick` for a short test.

After the final runs:

```bash
.venv/bin/python scripts/evaluate.py --planner-ceiling --save results/evaluation_greedy.json   # greedy evaluation
.venv/bin/python scripts/compare.py results/evaluation_greedy.json --save results/comparisons.json
.venv/bin/python scripts/generate_plots.py                                                    # figures/
.venv/bin/python scripts/record_all_gifs.py                                                   # recordings/
```

There is also a vectorized JAX version of the environment and all six learners (`snake_rl/vec/`), which trains all seeds of a configuration in lockstep and writes weights the scripts above can read. It is tested to make the same updates as the reference code, step for step, but it wasn't used for the results here, because on this laptop's CPU it is only about 2× faster overall. On the same M1 Max, with one CPU thread each and 10 seeds in lockstep against one reference seed, on Extended-relative it takes 1.2× as many environment steps per second as the reference for Double DQN, 1.8× for subset tile coding, 4.2× to 4.6× for the linear learners and neural SARSA, and 32× for the slow joint tile coder (on Compact: 1.5× for Double DQN, 1.1× for linear SARSA). Double DQN takes about half of the reference training time, so weighting each speedup by the reference training time gives roughly 2× for the whole study. These are short runs of untrained agents, one process at a time, so a full run with ten processes and long snakes can differ. To measure it on your machine (under a minute per configuration):

```bash
.venv/bin/pip install -r requirements-vec.txt
.venv/bin/python scripts/bench_vec.py                                  # Double DQN, Extended-relative
.venv/bin/python scripts/bench_vec.py --algo linear --rep compact
```

Bigger speedups would likely need a GPU. See also `scripts/run_vec.py` and `tests/test_vec.py`.

The paper ([PDF](paper/main.pdf), [source](paper/main.tex)) uses the AAAI format and reads its figures from `figures/`. To rebuild it, install [Tectonic](https://tectonic-typesetting.github.io) (`brew install tectonic`) and run `cd paper && tectonic main.tex`.

## Repository layout

```
PROTOCOL.md          The experimental plan, fixed before the runs, with its one deviation
snake_rl/
  env/               Snake environment (Gymnasium-style) + pygame/ASCII renderers
  representations/   The six feature extractors
  agents/            Linear SARSA, tile coding SARSA, neural SARSA, Double DQN, baselines, training loop
  vec/               JAX version of the environment, features and learners
  utils/             Logging, saving/loading, plotting
scripts/             Sweep, train, evaluate, compare, plot, record GIFs, progress viewer, JAX benchmark
tests/               325 tests (pytest, or python tests/run_tests.py without it)
paper/               Paper (PDF + LaTeX source) and the original proposal
results/             Training logs, selected step sizes, greedy evaluation, comparisons
weights/  figures/  recordings/
```

## Background

This started as my final project for CS 5180 (Reinforcement Learning) at Northeastern, Spring 2026. Similar comparisons exist for classic control (Ghiassian et al., 2019) and Atari (Bellemare et al., 2013), and earlier Snake work has looked at tile-coded SARSA, TD(λ) with neural networks, and MLPs over vision grids; the paper's Related Work section covers these. The main references are Sutton & Barto (2018) for semi-gradient SARSA and tile coding, van Hasselt et al. (2016) for Double DQN, Gordon (2000) on the non-convergence of SARSA with function approximation, and Pardo et al. (2018) on handling time limits. The full bibliography is in `paper/references.bib`.
