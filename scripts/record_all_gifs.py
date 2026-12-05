"""
Record GIFs for all configurations (6 learners × 6 representations), seed 0,
playing greedily: 3 games, each cut off at 300 steps.

By default the GIFs are small (10 px per cell, score only) and go to
recordings/, for the grid in the README. With --full they are full size
(30 px per cell, with agent name and Q-values) and go to recordings/full/.

Usage:
    python scripts/record_all_gifs.py
    python scripts/record_all_gifs.py --algo dqn
    python scripts/record_all_gifs.py --rep compact
    python scripts/record_all_gifs.py --full --algo linear --rep local_relative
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
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:
    print("ERROR: Pillow required. pip install Pillow")
    sys.exit(1)

from record_gameplay import render_frame, load_trained_agent, make_env
from run_experiments import REPRESENTATIONS, TORCH_ALGOS, weight_name
from run_experiments import ALGO_IDS
from snake_rl.utils.plotting import ALGO_LABELS, REP_LABELS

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


SMALL_CELL = 10
SMALL_PANEL = 16


def render_small(env) -> "Image.Image":
    """Small frame for the README grid: board at SMALL_CELL px per cell, score below."""
    cs, n = SMALL_CELL, env.grid_size
    img = Image.new("RGB", (n * cs, n * cs + SMALL_PANEL), (20, 20, 20))
    d = ImageDraw.Draw(img)
    for i in range(len(env.snake) - 1, -1, -1):
        x, y = env.snake[i]
        d.rectangle([x * cs + 1, y * cs + 1, x * cs + cs - 2, y * cs + cs - 2],
                    fill=(0, 200, 80) if i == 0 else (0, 150, 60))
    fx, fy = env.food
    if 0 <= fx < n and 0 <= fy < n:
        d.ellipse([fx * cs + 1, fy * cs + 1, fx * cs + cs - 2, fy * cs + cs - 2], fill=(220, 50, 50))
    d.line([0, n * cs, n * cs, n * cs], fill=(70, 70, 70))
    d.text((4, n * cs + 2), f"score {env.score}", fill=(200, 200, 200))
    return img


def record_one_gif(algo, rep_name, n_episodes=3, max_steps_per_ep=300, fps=10, seed=0,
                   full=False):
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

    out_dir = os.path.join(RECORDINGS_DIR, "full") if full else RECORDINGS_DIR
    os.makedirs(out_dir, exist_ok=True)
    env = make_env(seed=999)

    grid_w = GRID_SIZE * CELL_SIZE
    panel_h = 60

    if full:
        pygame.init()
        pygame.font.init()
        surface = pygame.Surface((grid_w, grid_w + panel_h))

    algo_label = ALGO_IDS[algo]
    label = f"{ALGO_LABELS.get(algo_label, algo_label)}, {REP_LABELS.get(rep_name, rep_name)}"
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
            if full:
                render_frame(surface, env, agent_name=label, q_vals=q_vals)
                frame_data = pygame.image.tostring(surface, "RGB")
                frames.append(Image.frombytes("RGB", (grid_w, grid_w + panel_h), frame_data))
            else:
                frames.append(render_small(env))

    if full:
        pygame.quit()

    if frames:
        filepath = os.path.join(out_dir, f"{algo_label}__{rep_name}.gif")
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
    parser.add_argument("--full", action="store_true",
                        help="Full-size GIFs with agent name and Q-values, in recordings/full/")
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
            success = record_one_gif(algo, rep, seed=args.seed, full=args.full)
            if success:
                saved += 1
            else:
                skipped += 1

    print(f"\nDone: {saved} GIFs saved, {skipped} skipped")
    print(f"Output: {os.path.abspath(RECORDINGS_DIR)}/")


if __name__ == "__main__":
    main()
