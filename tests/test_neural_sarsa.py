"""
Tests for the online neural SARSA agent (requires PyTorch).

Run with: python tests/test_neural_sarsa.py
"""

import contextlib
import io
import os
import sys
import tempfile
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import torch

from snake_rl.env.snake_env import SnakeEnv
from snake_rl.representations.features import (
    CompactRepresentation, CompactRelativeRepresentation, get_representation,
)
from snake_rl.agents.neural_sarsa import NeuralSarsaAgent
from snake_rl.agents.train import train_sarsa
from snake_rl.utils.experiment import ExperimentConfig
from snake_rl.utils.save_load import save_agent, load_agent_weights


def _params(agent):
    return [p.detach().clone() for p in agent.q_net.parameters()]


class TestNeuralSarsaAgent:

    def test_same_network_as_dqn(self):
        agent = NeuralSarsaAgent(CompactRepresentation(), seed=0)
        n = sum(p.numel() for p in agent.q_net.parameters())
        assert n == 36_355   # same (256, 128) MLP as the Double DQN on compact

    def test_no_replay_or_target_network(self):
        agent = NeuralSarsaAgent(CompactRepresentation(), seed=0)
        assert not hasattr(agent, "replay_buffer")
        assert not hasattr(agent, "target_net")

    def test_q_values_and_act(self):
        env = SnakeEnv(grid_size=10, seed=0)
        obs, _ = env.reset()
        agent = NeuralSarsaAgent(CompactRepresentation(), epsilon=0.0, seed=0)
        q = agent.q_values(obs)
        assert q.shape == (3,)
        assert agent.act(obs) == int(np.argmax(q))

    def test_every_update_changes_params(self):
        """Online learning: the first transition already produces a gradient step."""
        env = SnakeEnv(grid_size=10, seed=0)
        obs, _ = env.reset()
        agent = NeuralSarsaAgent(CompactRepresentation(), seed=0)
        before = _params(agent)
        next_obs, r, term, _, _ = env.step(0)
        agent.update(obs, 0, r, next_obs, 1, term)
        assert any(not torch.equal(a, b) for a, b in zip(before, _params(agent)))

    def test_terminal_target_is_reward(self):
        env = SnakeEnv(grid_size=10, seed=0)
        obs, _ = env.reset()
        agent = NeuralSarsaAgent(CompactRepresentation(), seed=0)
        q_sa = agent.q_value(obs, 2)
        td = agent.update(obs, 2, -10.0, obs, 0, terminated=True)
        assert abs(td - (-10.0 - q_sa)) < 1e-5

    def test_target_uses_next_action(self):
        """On-policy: the bootstrap uses q(S', A') for the action actually taken."""
        env = SnakeEnv(grid_size=10, seed=0)
        obs, _ = env.reset()
        next_obs, _, _, _, _ = env.step(0)
        agent = NeuralSarsaAgent(CompactRepresentation(), gamma=0.9, seed=0)
        q_sa = agent.q_value(obs, 0)
        q_next = agent.q_values(next_obs)
        for a_next in range(3):
            clone = NeuralSarsaAgent(CompactRepresentation(), gamma=0.9, seed=0)
            td = clone.update(obs, 0, 1.0, next_obs, a_next, terminated=False)
            assert abs(td - (1.0 + 0.9 * q_next[a_next] - q_sa)) < 1e-5

    def test_trains_on_all_representations(self):
        for name in ("compact", "compact_relative", "local", "local_relative",
                     "extended", "extended_relative"):
            env = SnakeEnv(grid_size=10, seed=0)
            agent = NeuralSarsaAgent(get_representation(name), seed=0)
            config = ExperimentConfig(algorithm="neural_sarsa", representation=name,
                                      n_episodes=5, grid_size=10)
            logger = train_sarsa(agent, env, config, print_every=0)
            assert len(logger.scores) == 5
            assert all(torch.isfinite(p).all() for p in agent.q_net.parameters())

    def test_save_load_roundtrip(self):
        env = SnakeEnv(grid_size=10, seed=0)
        obs, _ = env.reset()
        agent = NeuralSarsaAgent(CompactRepresentation(), seed=0)
        agent.update(obs, 0, 1.0, obs, 0, terminated=True)
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            save_agent(agent, "n", d)
            other = NeuralSarsaAgent(CompactRepresentation(), seed=5)
            load_agent_weights(other, "n", d)
        assert np.allclose(agent.q_values(obs), other.q_values(obs))


class TestNeuralSarsaLearningSanity:

    def test_learns_on_compact_relative(self):
        env = SnakeEnv(grid_size=10, max_steps_factor=3, seed=1000)
        agent = NeuralSarsaAgent(CompactRelativeRepresentation(), alpha=0.0003, seed=0)
        config = ExperimentConfig(algorithm="neural_sarsa", representation="compact_relative",
                                  n_episodes=400, grid_size=10, alpha=0.0003)
        logger = train_sarsa(agent, env, config, print_every=0)
        assert np.mean(logger.scores[-100:]) > 3 * max(np.mean(logger.scores[:100]), 0.3)


def run_all_tests():
    test_classes = [obj for name, obj in globals().items()
                    if isinstance(obj, type) and name.startswith("Test")]
    total = passed = failed = 0
    start = time.time()
    for cls in test_classes:
        print(f"\n--- {cls.__name__} ---")
        for method_name in [m for m in dir(cls) if m.startswith("test_")]:
            total += 1
            try:
                getattr(cls(), method_name)()
                passed += 1
                print(f"  ✓ {method_name}")
            except Exception as e:
                failed += 1
                print(f"  ✗ {method_name} — {e!r}")
                traceback.print_exc()
    print(f"\nRESULTS: {passed} passed, {failed} failed, {total} total ({time.time() - start:.2f}s)")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)
