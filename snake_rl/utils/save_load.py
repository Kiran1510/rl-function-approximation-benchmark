"""
Save and load trained agent weights.

Supports Linear FA and Tile Coding (.npz), and Double DQN and neural SARSA (.pt).
"""

import os
import json
import numpy as np

WEIGHTS_DIR = "weights"


def save_agent(agent, name: str, directory: str = WEIGHTS_DIR):
    """Save agent weights to disk."""
    os.makedirs(directory, exist_ok=True)
    agent_type = type(agent).__name__

    if agent_type == "LinearSarsaAgent":
        filepath = os.path.join(directory, f"{name}.npz")
        np.savez(filepath, w=agent.w, alpha=agent.alpha, gamma=agent.gamma)
        print(f"Saved LinearSarsaAgent weights to {filepath}")

    elif agent_type == "TileCodingSarsaAgent":
        filepath = os.path.join(directory, f"{name}.npz")
        coder = getattr(agent, "coder", "joint")
        extra = {}
        if coder == "subset":
            tc = agent.tile_coder
            extra = dict(subsets=tc.subsets, subset_size=np.array([tc.subset_size]),
                         n_tiles_per_dim=np.array([tc.n_tiles_per_dim]))
        # Compressed: the tables are mostly zeros, so this keeps files small
        np.savez_compressed(filepath,
                 w=agent.w,
                 alpha=np.array([agent._raw_alpha]),
                 gamma=np.array([agent.gamma]),
                 n_tilings=np.array([agent.n_tilings]),
                 coder=np.array([coder]),
                 feature_min=agent.tile_rep.feature_min if agent.tile_rep._initialized else np.array([]),
                 feature_max=agent.tile_rep.feature_max if agent.tile_rep._initialized else np.array([]),
                 **extra,
                 )
        print(f"Saved TileCodingSarsaAgent weights to {filepath}")

    elif agent_type in ("DoubleDQNAgent", "NeuralSarsaAgent"):
        try:
            import torch
            filepath = os.path.join(directory, f"{name}.pt")
            torch.save({
                "q_net": agent.q_net.state_dict(),
                "alpha": agent.alpha,
                "gamma": agent.gamma,
                "hidden_dims": agent.hidden_dims,
            }, filepath)
            print(f"Saved {agent_type} weights to {filepath}")
        except ImportError:
            print("PyTorch required to save DQN weights")

    else:
        raise ValueError(f"Unknown agent type: {agent_type}")


def load_agent_weights(agent, name: str, directory: str = WEIGHTS_DIR):
    """Load saved weights into an existing agent."""
    agent_type = type(agent).__name__

    if agent_type == "LinearSarsaAgent":
        filepath = os.path.join(directory, f"{name}.npz")
        data = np.load(filepath)
        agent.w = data["w"]
        print(f"Loaded LinearSarsaAgent weights from {filepath}")

    elif agent_type == "TileCodingSarsaAgent":
        filepath = os.path.join(directory, f"{name}.npz")
        data = np.load(filepath)
        agent.w = data["w"]
        if "subsets" in data.files:   # subset coder: the tilings must match exactly
            saved = data["subsets"].astype(np.int64)
            if saved.shape != agent.tile_coder.subsets.shape:
                raise ValueError(
                    f"{filepath}: saved tilings have shape {saved.shape}, the agent's "
                    f"{agent.tile_coder.subsets.shape}; build the agent with subsets=<saved>")
            agent.tile_coder.subsets = saved
        if len(data["feature_min"]) > 0:
            agent.tile_rep.feature_min = data["feature_min"]
            agent.tile_rep.feature_max = data["feature_max"]
            agent.tile_rep._initialized = True
        print(f"Loaded TileCodingSarsaAgent weights from {filepath}")

    elif agent_type in ("DoubleDQNAgent", "NeuralSarsaAgent"):
        try:
            import torch
            filepath = os.path.join(directory, f"{name}.pt")
            checkpoint = torch.load(filepath, weights_only=False)
            agent.q_net.load_state_dict(checkpoint["q_net"])
            print(f"Loaded {agent_type} weights from {filepath}")
        except ImportError:
            print("PyTorch required to load DQN weights")

    else:
        raise ValueError(f"Unknown agent type: {agent_type}")
