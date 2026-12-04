"""
Record GIFs for all configurations (3 algorithms × 4 representations).

Usage:
    python scripts/record_all_gifs.py
    python scripts/record_all_gifs.py --algo dqn
    python scripts/record_all_gifs.py --rep compact
"""

import sys
import os
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import pygame
    HAS_PYGAME = True
except ImportError:
    print("ERROR: pygame required. pip install pygame")
    sys.exit(1)

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    print("ERROR: Pillow required. pip install Pillow")
    sys.exit(1)

from record_gameplay import render_frame, load_trained_agent, make_env
from run_experiments import REPRESENTATIONS, TORCH_ALGOS, weight_name
from run_experiments import ALGO_IDS

try:
    from snake_rl.agents.double_dqn import DoubleDQNAgent
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("WARNING: PyTorch not installed. DQN GIFs will be skipped.")

GRID_SIZE = 20
CELL_SIZE = 30
WEIGHTS_DIR = os.path.join(ROOT, "weights")
RECORDINGS_DIR = os.path.join(ROOT, "recordings")


def record_one_gif(algo, rep_name, n_episodes=3, max_steps_per_ep=300, fps=10, seed=0):
    """Record a GIF for one agent configuration."""
    name = weight_name(algo, rep_name, seed)
    ext = ".pt" if algo in TORCH_ALGOS else ".npz"
    weight_file = os.path.join(WEIGHTS_DIR, f"{name}{ext}")

    if not os.path.exists(weight_file):
        print(f"  SKIP: no weights at {weight_file}")
        return False

    try:
        agent = load_trained_agent(algo, rep_name, WEIGHTS_DIR, seed)
    except Exception as e:
        print(f"  SKIP: failed to load agent — {e}")
        return False

    os.makedirs(RECORDINGS_DIR, exist_ok=True)
    env = make_env(seed=999)

    grid_w = GRID_SIZE * CELL_SIZE
    panel_h = 60

    pygame.init()
    pygame.font.init()
    surface = pygame.Surface((grid_w, grid_w + panel_h))

    algo_label = ALGO_IDS[algo]
    label = f"{algo_label} + {rep_name}"
    frames = []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done and steps < max_steps_per_ep:
            q_vals = agent.q_values(obs) if hasattr(agent, "q_values") else None
            action = agent.act(obs)
            obs, _, term, trunc, _ = env.step(action)
            done = term or trunc
            steps += 1
            render_frame(surface, env, agent_name=label, q_vals=q_vals)
            frame_data = pygame.image.tostring(surface, "RGB")
            frames.append(Image.frombytes("RGB", (grid_w, grid_w + panel_h), frame_data))

    pygame.quit()

    if frames:
        filepath = os.path.join(RECORDINGS_DIR, f"{algo_label}__{rep_name}.gif")
        frames[0].save(
            filepath,
            save_all=True,
            append_images=frames[1:],
            duration=1000 // fps,
            loop=0,
            optimize=True,
        )
        print(f"  Saved: {filepath} ({len(frames)} frames)")
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Record GIFs for all trained agents")
    parser.add_argument("--algo", type=str, default=None,
                        choices=list(ALGO_IDS))
    parser.add_argument("--rep", type=str, default=None,
                        choices=list(REPRESENTATIONS))
    parser.add_argument("--seed", type=int, default=0,
                        help="Which seed's weights to load (default: 0)")
    args = parser.parse_args()

    algos = [args.algo] if args.algo else (
        list(ALGO_IDS) if HAS_TORCH else [a for a in ALGO_IDS if a not in TORCH_ALGOS]
    )
    reps = [args.rep] if args.rep else list(REPRESENTATIONS)

    saved = 0
    skipped = 0

    for algo in algos:
        for rep in reps:
            print(f"\n[{algo} × {rep}] Recording...")
            success = record_one_gif(algo, rep, seed=args.seed)
            if success:
                saved += 1
            else:
                skipped += 1

    print(f"\nDone: {saved} GIFs saved, {skipped} skipped")
    print(f"Output: {os.path.abspath(RECORDINGS_DIR)}/")


if __name__ == "__main__":
    main()
