# Experimental protocol

Fixed on 2026-12-04, before the step-size sweep was started. Any change made after that point is listed under "Deviations" at the end, with its reason and the time it was decided.

## Question

How do the frame and size of the state representation interact with the function approximator in Snake? In particular:

1. Does the heading-relative frame help a linear model on every representation, or only on the small one?
2. How much of the Double DQN's robustness comes from the network, and how much from replay, the target network and its Q-learning target?
3. Does tile coding generalize once its tilings are built over subsets of features, and how does it compare with the original joint tiling?

## Design

Environment: 20×20 grid, 3 relative actions, reward +10 food, −10 death, −0.1 per step, no shaping, γ = 0.95, episodes truncated at 1,200 steps (truncation bootstraps). 20,000 training episodes per run, ε decayed linearly from 1.0 to 0.01 over the first 16,000.

Representations (absolute frame and heading frame of each; within a pair, same dimensions and information):

| Name | Dims | Notes |
| --- | --- | --- |
| compact, compact_relative | 11 | danger, heading, food direction |
| local, local_relative | 113 | 5×5 window, food direction, length bucket, heading |
| extended, extended_relative | 126 | local plus distances to food, body, walls; danger bits |

Learners:

| Key | Learner | Update |
| --- | --- | --- |
| linear | Linear SARSA | online semi-gradient SARSA, plain SGD |
| linear_adam | Linear SARSA | as above, but Adam on a Huber loss |
| tile_joint | Tile coding SARSA | one joint tiling over all dimensions, uniform offsets (the original coder) |
| tile_subset | Tile coding SARSA | structured subsets: every pair of non-window features, heading × each window cell, 64 random triples of window cells; asymmetric offsets; fixed [0, 1] scaling |
| nsarsa | Neural SARSA | MLP (256, 128), online SARSA, Adam, Huber, no replay, no target network, batch 1 |
| dqn | Double DQN | same MLP, replay (50k), batch 64, target network synced every 100 episodes, Double-Q target, Adam, Huber |

What each pairwise contrast isolates:

| Contrast | Differs in |
| --- | --- |
| dqn − nsarsa | replay, target network, Double-Q (off-policy) target, batch size 64 vs 1 |
| nsarsa − linear_adam | the network (same online SARSA update, Adam, Huber) |
| linear_adam − linear | optimizer and loss (Adam + Huber vs SGD + squared TD error) |
| tile_subset − tile_joint | the tiling structure (and fixed vs sampled normalization) |
| *_relative − absolute | only the frame of the frame-dependent features |

## Step-size sweep

- Grids: linear 0.0003, 0.001, 0.003, 0.01, 0.03; linear_adam 0.0001, 0.0003, 0.001, 0.003, 0.01; tile_joint and tile_subset 0.01, 0.03, 0.1, 0.3 (divided by the number of tilings inside the agent); nsarsa and dqn 0.0001, 0.0003, 0.001.
- Every learner × representation × grid value is trained for the full 20,000 episodes, on sweep seeds 100 and 101. These seeds are never used in the final runs.
- Selection metric: the primary metric below, on environment seeds used by no other stage. Each sweep seed's final weights play 100 greedy games on environment seed 20000 + seed. The step size with the highest mean over the two sweep seeds is chosen.
- No other hyperparameter is tuned.
- Limitation: two sweep seeds cannot reliably separate neighbouring step sizes, so the chosen value is a reasonable setting, not a verified optimum.

## Final runs

Every learner × representation with its selected step size, on seeds 0 to 9 (training environment seed 1000 + k).

## Metrics

- Primary: greedy score of the final weights. For seed k, 100 games with ε = 0 on environment seed 10000 + k. Every policy, including the baselines, plays on these same environment seeds. They are not the same games: food is drawn from the cells that are empty at the time, so food positions diverge once two policies act differently.
- Secondary: mean score over the last 1,000 training episodes (ε = 0.01).
- Baselines on the same environment seeds: random policy, greedy heuristic, planning player (shortest path to food, only along moves that keep the tail reachable).
- Context only: the planning player is also run once with a 5,000-step limit, to show how far the 1,200-step limit caps it. This does not change the agents' task and enters no comparison.

## Statistics

Primary comparisons, one per question (the first question gets two), tested as a single family of four:

| ID | Comparison | Question |
| --- | --- | --- |
| P1 | linear SARSA: local_relative − local | 1, frame on Local |
| P2 | linear SARSA: extended_relative − extended | 1, frame on Extended |
| P3 | double_dqn − neural_sarsa, per-seed mean over the six representations | 2, network vs replay bundle |
| P4 | tile_subset − tile_joint, per-seed mean over the six representations | 3, tiling structure |

- Each primary comparison is a per-seed difference, paired by seed index (seed k of every policy uses evaluation environment seed 10000 + k and training environment seed 1000 + k).
- p-values come from an exact two-sided sign-flip permutation test over all 2^10 sign patterns of the per-seed differences, and the four are adjusted with Holm's method. A primary difference is called clear if its Holm-adjusted p < 0.05.
- Everything else is exploratory and reported with intervals only: every policy's mean, the frame effect for every learner and representation, the four learner contrasts on every representation, and every agent against the greedy heuristic and the planning player. An interval excluding 0 there is described, not claimed.
- Intervals: 95% BCa bootstrap intervals (10,000 resamples of seeds), with a t-interval alongside as a check, since percentile intervals tend to be too narrow with 10 seeds.
- Implemented in `scripts/compare.py`, which reads the per-seed scores written by `scripts/evaluate.py --save`.

## How results will be read

- Frame: if relative − absolute is clearly positive for linear SARSA on all three representations, the frame result generalizes beyond compact features. If only on compact, it is limited to the small representation.
- Neural SARSA: online neural SARSA without replay often learns poorly because of interference between updates (Ghiassian et al. 2019). If nsarsa does poorly while dqn does well, the DQN's robustness is credited to the bundle of replay, target network, Double-Q target and batch size, not to the network; interference is a plausible mechanism that this study does not test. If nsarsa is close to dqn, the network itself carries most of the robustness.
- Network vs optimizer: nsarsa − linear_adam is read as the effect of the network; linear_adam − linear as the effect of the optimizer and loss.
- Tile coding: tile_subset − tile_joint is read as the effect of the tiling structure. Because the subsets are structured to include heading × food and heading × cell, a failure of tile_subset on the absolute frame cannot be blamed on missing interactions.
- Baselines: the planning player reaches the 1,200-step limit in most games, so its score is a lower bound on its skill. "Better than the planning player" would be a strong claim; "better than the greedy heuristic" a weak one.

## Deviations

### Deviation 1: one-step extension of the step-size grid (2026-12-04, before the final runs)

What happened: the sweep finished at about 11:00 and the first selection put 29 of the 36 choices at an edge of their grid. In about 20 of them the score kept improving toward the edge, including configurations in three of the four primary comparisons (neural SARSA and Double DQN on the large representations for P3, subset tiles on Local for P4, linear SARSA with Adam on Local-relative).

Rule, fixed before any extension run: for every configuration whose selected step size is at an edge of its grid and whose greedy selection score beats the adjacent grid value by more than 2 points, sweep one more value past that edge (the next value in the 1-3 sequence: e.g. 0.0001 to 0.00003, 0.3 to 1.0) on the same sweep seeds (100, 101), and select again with the same rule over the extended grid. One step only: if the new value wins, it is used even though it is again at an edge.

This applies to 19 configurations, listed in `ALPHA_EXTENSIONS` in `scripts/run_experiments.py`:

| Learner | Extended configurations (new value) |
| --- | --- |
| linear | compact (0.0001) |
| linear_adam | compact_relative (0.03), local_relative (0.00003), extended (0.00003) |
| tile_joint | compact_relative (0.003) |
| tile_subset | compact_relative (0.003), local (1.0), local_relative (1.0) |
| nsarsa | compact (0.003), compact_relative (0.003), local, extended, extended_relative (0.00003) |
| dqn | compact_relative (0.003); compact, local, local_relative, extended, extended_relative (0.00003) |

The 10 edge choices with a gap of 2 points or less are kept: their neighbour scores about the same, so a further value is unlikely to matter. The first selection is recoverable from `results/tuned_alphas.json`, which keeps the greedy score of every swept value. No other part of the protocol changes.
