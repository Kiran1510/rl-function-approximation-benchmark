"""
Online semi-gradient SARSA with a neural network (no replay, no target network).

A bridging agent between linear SARSA and Double DQN. It uses the same
network as DoubleDQNAgent (QNetwork, default 256 → 128), the same optimizer
(Adam), loss (Huber) and gradient clipping, but learns like the SARSA agents:
one update per environment step on the current transition, with the
on-policy target

    R + γ q̂(S', A')        (just R if S' is terminal)

and no experience replay or target network.

Comparisons this enables:
    - Double DQN vs. neural SARSA: same network and optimizer; differs in
      replay, target network and the off-policy (Double Q-learning) target.
    - Neural SARSA vs. linear SARSA: same on-policy online update; differs in
      the function approximator (and in Adam + Huber loss vs. plain SGD).
"""

from typing import Optional

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from snake_rl.representations.features import BaseRepresentation

if HAS_TORCH:
    from snake_rl.agents.double_dqn import QNetwork

    class NeuralSarsaAgent:
        """
        Online neural SARSA agent.

        Parameters
        ----------
        representation : BaseRepresentation
        hidden_dims : tuple
            Hidden layer sizes, e.g. (256, 128).
        alpha : float
            Adam learning rate.
        gamma : float
            Discount factor.
        epsilon : float
            Initial ε for ε-greedy exploration (updated externally by train loop).
        seed : int or None
        """

        def __init__(
            self,
            representation: BaseRepresentation,
            hidden_dims: tuple = (256, 128),
            alpha: float = 0.0003,
            gamma: float = 0.95,
            epsilon: float = 1.0,
            seed: Optional[int] = None,
        ):
            self.rep = representation
            self.hidden_dims = hidden_dims
            self.alpha = alpha
            self.gamma = gamma
            self.epsilon = epsilon
            self.rng = np.random.default_rng(seed)
            if seed is not None:
                torch.manual_seed(seed)

            self.q_net = QNetwork(representation.state_dim, hidden_dims, n_actions=3)
            self.optimizer = optim.Adam(self.q_net.parameters(), lr=alpha)
            self.td_errors: list[float] = []

        def _tensor(self, obs: dict) -> "torch.Tensor":
            return torch.from_numpy(self.rep.get_state_features(obs)).unsqueeze(0)

        def q_values(self, obs: dict) -> np.ndarray:
            with torch.no_grad():
                return self.q_net(self._tensor(obs)).squeeze(0).numpy()

        def q_value(self, obs: dict, action: int) -> float:
            return float(self.q_values(obs)[action])

        def act(self, obs: dict) -> int:
            if self.rng.random() < self.epsilon:
                return int(self.rng.integers(3))
            q_vals = self.q_values(obs)
            best = np.where(np.abs(q_vals - np.max(q_vals)) < 1e-8)[0]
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
            """One semi-gradient SARSA step on the current transition."""
            if terminated:
                target = float(reward)
            else:
                with torch.no_grad():
                    target = float(reward) + self.gamma * float(
                        self.q_net(self._tensor(next_obs))[0, next_action])

            q_sa = self.q_net(self._tensor(obs))[0, action]
            loss = F.smooth_l1_loss(q_sa, torch.tensor(target, dtype=q_sa.dtype))

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=5.0)
            self.optimizer.step()

            td_error = target - float(q_sa.detach())
            self.td_errors.append(abs(td_error))
            return td_error

        def get_mean_td_error(self, last_n: int = 1000) -> float:
            if not self.td_errors:
                return 0.0
            n = min(last_n, len(self.td_errors))
            return float(np.mean(self.td_errors[-n:]))

        def get_weight_stats(self) -> dict:
            params = np.concatenate(
                [p.data.cpu().numpy().flatten() for p in self.q_net.parameters()])
            return {
                "mean": float(np.mean(params)),
                "std": float(np.std(params)),
                "norm": float(np.linalg.norm(params)),
                "n_params": len(params),
            }

        def __repr__(self) -> str:
            n = sum(p.numel() for p in self.q_net.parameters())
            return f"NeuralSarsaAgent(hidden={self.hidden_dims}, params={n}, alpha={self.alpha})"
