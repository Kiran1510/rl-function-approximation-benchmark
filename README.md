# Snake RL: features vs. function approximators

This project compares three ways of approximating action values in Snake: a linear model, tile coding and a Double DQN. Each one is trained on four different state representations, which gives 12 combinations, each run with 5 seeds. The clearest result is about the linear model: the way the features are framed matters much more than how many features there are. That follows from a known limitation of linear models, but the size of the effect here is striking.

The full write-up is in the [paper](paper/main.pdf).

<table>
<tr>
<th>Linear SARSA, food direction relative to the board</th>
<th>Same model, food direction relative to the snake</th>
</tr>
<tr>
<td><img src="recordings/linear_sarsa__compact.gif" width="360"></td>
<td><img src="recordings/linear_sarsa__compact_relative.gif" width="360"></td>
</tr>
<tr>
<td align="center">Average score 0.75. It avoids walls but circles in place until the episode times out.</td>
<td align="center">Average score 25.15, higher than the DQN on the same features.</td>
</tr>
</table>

Both are the same 33-weight linear model with identical hyperparameters. The only change is how the 4 food-direction bits are defined.

## Summary

- Linear SARSA with heading-relative food features scores 25.15, ahead of a 36k-parameter Double DQN trained on the same information (22.96), and trains about 30× faster.
- With the same information in board coordinates, it scores 0.75. A linear model can't learn that "food is to the west" means turn left when heading north but turn right when heading south. That's the textbook limitation that linear models can't represent interactions between features (Sutton & Barto, §9.5); the experiment shows how much it costs.
- Tile coding does well on the small representations and poorly on the large ones (22.7 → 3.2 → 1.3), because of how my tile coder handles binary features.
- The DQN performs well on every representation. DQN on the Extended features is the best agent overall and the only one that clearly beats a hand-written greedy heuristic (32.2 vs 26.4 under greedy play, on the same environment seeds).

## Setup

The environment is a 20×20 grid with 3 relative actions (straight, turn left, turn right). Rewards are +10 for food, −10 for dying and −0.1 per step, and episodes are capped at 1,200 steps. There is no reward shaping, so every agent learns from the same signal.

The three learners:

| | Method | Size |
|---|---|---|
| Linear SARSA | One weight per feature per action, semi-gradient SARSA | 33–378 weights |
| Tile coding SARSA | Hashed tile coding over the same features, semi-gradient SARSA | 262k-entry hash table |
| Double DQN | MLP (256 → 128) with a replay buffer and target network | 36k–66k parameters |

The four state representations:

| Representation | Dims | Contents |
|---|---|---|
| Compact | 11 | Danger straight/left/right, heading, food up/down/left/right (the standard tutorial features) |
| Compact-relative | 11 | Same, but food is ahead/behind/left/right relative to the snake's heading |
| Local | 109 | 5×5 window around the head (empty/food/wall/body per cell), food direction, length bucket |
| Extended | 126 | Local, plus distances to food, walls and body, heading and danger bits |

Each combination trains for 20,000 episodes, with ε decaying linearly from 1.0 to 0.01 over the first 16,000.

## Results

<img src="figures/heatmap.png" width="640">

Average score over the last 1,000 training episodes (ε = 0.01), mean of 5 seeds.

For a fairer comparison with the heuristic, I also took the final weights of each seed and played 100 games with no exploration:

| Greedy play (ε = 0) | Compact | Compact-relative | Local | Extended |
|---|---|---|---|---|
| Linear SARSA | 0.27 | 30.55 | 0.06 | 0.71 |
| Tile coding | 25.85 | 26.48 | 3.26 | 1.21 |
| Double DQN | 27.66 | 27.40 | 24.71 | 32.21 |

On the same environment seeds, a hand-coded greedy heuristic (move toward the food unless that move is fatal) scores 26.42, and a random agent scores 0.11. The heuristic is a weak baseline: it dies by running into itself in 99% of games.

![Learning curves](figures/comparison_by_representation.png)

Learning curves (100-episode moving average, ±1 std over seeds). Most curves rise sharply around episode 16k, which is when ε reaches its floor and random exploratory moves stop killing the snake.

## Findings

### 1. The linear model depends on the frame of the features

The actions are relative to the snake (straight, left, right), but the standard features describe the food in board terms (up, down, left, right). Mapping one onto the other requires a heading × food interaction, which a linear model can't represent since it only sums weighted features. This is expected, not new; what the experiment adds is a clean measurement of it in this game. On Compact it learns to avoid collisions but never learns to seek food, so it ends up circling.

With the food bits defined relative to the heading, the mapping becomes linear, and the policy is visible directly in the weights:

| Food weights | Food ahead | Food behind | Food left | Food right |
|---|---|---|---|---|
| STRAIGHT | +1.45 | −5.00 | −4.07 | −5.85 |
| LEFT | −5.74 | −4.79 | +1.23 | −1.57 |
| RIGHT | −3.09 | −3.99 | −0.05 | +1.44 |

Each action has its only positive food weight in the direction it moves. The DQN and tile coding are unaffected by the change of frame (22.96 vs 23.37 and 22.67 vs 22.71), since both can represent the interaction themselves. That makes them a useful control: the improvement comes from the representation, not from anything else that changed.

![Linear SARSA learning curves](figures/comparison_linear_sarsa.png)

### 2. On binary features, my tile coder reduces to a lookup table

My tile coder shifts every tiling by the same small offset in every dimension. On 0/1 features that offset never moves a value across a tile boundary, so all tilings select the same tile. On the binary representations, tile coding is therefore a hashed lookup table with no generalization between states.

- Compact: only about 253 distinct states occur, so a lookup table works well (22.71).
- Local: almost every 109-bit window is a new state, nothing transfers between them, and performance collapses (3.19).
- Extended: the hash table ends up about 91% full, and some continuous features saturate because their normalization ranges were estimated from early-game states (1.32).

Asymmetric offsets, as Sutton & Barto recommend, would be the natural fix.

### 3. The DQN is robust and does best with explicit features

It is the only learner that performs well on every representation. Its ranking is Extended (27.11) > Compact (23.37) > Local (22.10). Local contains most of the information in Compact, but only implicitly (it doesn't even have a heading feature), and the network does better when danger and heading are given directly.

### 4. Linear SARSA on Extended does not converge

It averages 4.41 over its last 1,000 training episodes, but its final weights score 0.71 under greedy play. Semi-gradient SARSA with an ε-greedy policy has no convergence guarantee and can oscillate (Gordon, 2000), which would explain it. The step size is another candidate: α = 0.01 is shared by all representations, but the feature vectors on Local and Extended have about ten times the squared norm of Compact's, so the effective step is ten times larger. I didn't tune α per representation, so I can't separate the two.

## All 12 agents

| | Compact | Compact-relative | Local | Extended |
|---|---|---|---|---|
| Linear | <img src="recordings/linear_sarsa__compact.gif" width="180"> | <img src="recordings/linear_sarsa__compact_relative.gif" width="180"> | <img src="recordings/linear_sarsa__local.gif" width="180"> | <img src="recordings/linear_sarsa__extended.gif" width="180"> |
| Tile | <img src="recordings/tile_sarsa__compact.gif" width="180"> | <img src="recordings/tile_sarsa__compact_relative.gif" width="180"> | <img src="recordings/tile_sarsa__local.gif" width="180"> | <img src="recordings/tile_sarsa__extended.gif" width="180"> |
| DQN | <img src="recordings/double_dqn__compact.gif" width="180"> | <img src="recordings/double_dqn__compact_relative.gif" width="180"> | <img src="recordings/double_dqn__local.gif" width="180"> | <img src="recordings/double_dqn__extended.gif" width="180"> |

Seed 0 of each configuration, playing greedily. Each clip shows 3 games, cut off at 300 steps.

## Caveats

- The DQN vs. SARSA comparison isn't purely about the function approximator. The DQN also uses an off-policy target, experience replay, a target network, Adam and a Huber loss. Comparisons within one learner (across representations) are clean; comparisons across learners are not.
- Compact-relative was added after I saw linear SARSA fail on Compact, specifically to test the frame-of-reference explanation. It is a diagnostic rather than part of the original design.
- Hyperparameters were not tuned per combination. Apart from the number of tilings for tile coding, each learner uses a single setting across all four representations, including one linear step size despite the tenfold difference in feature norms.
- On the binary representations, my tile coder acts as a hashed lookup table (see above), so those results say more about a lookup table than about tile coding in general.
- Training scores are the mean over each seed's last 1,000 episodes; greedy scores are 100 games per seed, with every policy (baselines included) playing on the same environment seeds. Both are reported as mean ± sample std across the 5 seeds. The full numbers with error bars are in the [paper](paper/main.pdf) and in `results/evaluation_*.txt`.

## Running it

```bash
git clone https://github.com/Kiran1510/rl-function-approximation-benchmark.git
cd rl-function-approximation-benchmark
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python tests/run_tests.py                                              # 224 tests
.venv/bin/python -c "from snake_rl.env.renderer import play_human; play_human()"  # play the game yourself
.venv/bin/python scripts/record_gameplay.py --watch dqn extended                  # watch a trained agent
```

To reproduce all results (60 training runs, CPU only, a few hours on a 10-core laptop):

```bash
.venv/bin/python scripts/run_experiments.py --parallel --resume --detach
.venv/bin/python scripts/progress.py --watch      # live progress bar
```

`--detach` keeps the run going after the terminal is closed, and `--resume` continues from where it stopped after a crash or reboot, since each seed is saved as soon as it finishes. Use `--algo` (`linear`, `tile` or `dqn`) and `--rep` (`compact`, `compact_relative`, `local` or `extended`) to run a subset, or `--quick` for a short test run.

After a run:

```bash
.venv/bin/python scripts/generate_plots.py       # figures/
.venv/bin/python scripts/evaluate.py             # greedy evaluation vs. baselines (all cores; --jobs N)
.venv/bin/python scripts/record_all_gifs.py      # recordings/
```

The paper ([PDF](paper/main.pdf), [source](paper/main.tex)) uses the AAAI format and reads its figures from `figures/`. To rebuild it, install [Tectonic](https://tectonic-typesetting.github.io) (`brew install tectonic`) and run `cd paper && tectonic main.tex`. A regular TeX distribution works too: `pdflatex main && bibtex main && pdflatex main && pdflatex main`.

## Repository layout

```
snake_rl/
  env/               Snake environment (Gymnasium-style) + pygame/ASCII renderers
  representations/   The four feature extractors
  agents/            Linear SARSA, tile coding SARSA, Double DQN, baselines, training loop
  utils/             Logging, saving/loading, plotting
scripts/             Run experiments, evaluate, plot, record GIFs, progress viewer
tests/               224 tests (pytest, or python tests/run_tests.py without it)
paper/               Paper (PDF + LaTeX source) and the original proposal
results/  weights/  figures/  recordings/    Outputs from the full run
```

## Background

This was my final project for CS 5180 (Reinforcement Learning) at Northeastern, Spring 2026. Similar three-way comparisons exist for classic control (Ghiassian et al., 2019) and Atari (Bellemare et al., 2013), and earlier Snake work has looked at tile-coded SARSA, TD(λ) with neural networks, and MLPs over vision grids; the paper's Related Work section covers these. The main references are Sutton & Barto (2018) for semi-gradient SARSA and tile coding, van Hasselt et al. (2016) for Double DQN, Gordon (2000) on the non-convergence of SARSA with function approximation, and Pardo et al. (2018) on handling time limits. The full bibliography is in `paper/references.bib`.
