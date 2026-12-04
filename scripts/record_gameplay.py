"""
Record and visualize trained agents playing Snake.

Features:
    - Record gameplay as GIF animations
    - Live Pygame playback of trained agents
    - Overlay Q-values and agent info on screen

Agents are trained by scripts/run_experiments.py; this script only loads saved
weights (weights/<algorithm>__<rep>_seed<N>). Playback uses the same
20x20 grid and 1,200-step limit as training.

Usage:
    # Watch a specific agent play live (seed 0 by default)
    python scripts/record_gameplay.py --watch tile compact
    python scripts/record_gameplay.py --watch dqn extended --seed 3

    # Record a GIF of one agent
    python scripts/record_gameplay.py --record --algo tile --rep compact

    # Record GIFs for every configuration: use scripts/record_all_gifs.py
"""

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from snake_rl.env.snake_env import SnakeEnv
from snake_rl.representations.features import (
    CompactRepresentation, CompactRelativeRepresentation,
    LocalNeighborhoodRepresentation, ExtendedRepresentation,
)
from snake_rl.agents.linear_sarsa import LinearSarsaAgent
from snake_rl.agents.tile_sarsa import TileCodingSarsaAgent
from snake_rl.utils.save_load import load_agent_weights
from run_experiments import ALGO_IDS, MAX_STEPS_FACTOR

try:
    from snake_rl.agents.double_dqn import DoubleDQNAgent
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import pygame
    HAS_PYGAME = True
except ImportError:
    HAS_PYGAME = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


GRID_SIZE = 20
CELL_SIZE = 30
WEIGHTS_DIR = os.path.join(ROOT, "weights")          # overridden by --weights-dir
RECORDINGS_DIR = os.path.join(ROOT, "recordings")

REPRESENTATIONS = {
    "compact": CompactRepresentation,
    "compact_relative": CompactRelativeRepresentation,
    "local": LocalNeighborhoodRepresentation,
    "extended": ExtendedRepresentation,
}


# Colors
COLOR_BG = (20, 20, 20)
COLOR_GRID = (40, 40, 40)
COLOR_SNAKE_HEAD = (0, 200, 80)
COLOR_SNAKE_BODY = (0, 150, 60)
COLOR_FOOD = (220, 50, 50)
COLOR_TEXT = (220, 220, 220)
COLOR_TEXT_DIM = (140, 140, 140)
COLOR_PANEL = (30, 30, 30)


def _mlp_hidden_dims_from_checkpoint(pt_path: str) -> tuple:
    """Read hidden_dims from a saved .pt checkpoint without loading the full model."""
    import torch
    ckpt = torch.load(pt_path, weights_only=False)
    return tuple(ckpt.get("hidden_dims", (128,)))


def make_agent(algo, rep_name, weights_dir=WEIGHTS_DIR, name=None):
    """
    Create a fresh agent for the given algo/rep.

    For the DQN agent, reads the architecture (hidden_dims) directly from
    the checkpoint file so any saved architecture loads correctly without
    any flags.
    """
    rep = REPRESENTATIONS[rep_name]()

    if algo == "linear":
        return LinearSarsaAgent(rep, alpha=0.01, gamma=0.95, seed=42)

    elif algo == "tile":
        # Detect hash table size and number of tilings from saved weights.
        # n_tilings must match training: the tiling index is part of the hash,
        # so a mismatch maps states to the wrong weights.
        tile_name = name or weight_name(algo, rep_name)
        npz_path = os.path.join(weights_dir, f"{tile_name}.npz")
        max_size = 65536
        n_tilings = 8
        if os.path.exists(npz_path):
            data = np.load(npz_path)
            max_size = len(data["w"])
            if "n_tilings" in data.files:
                n_tilings = int(np.asarray(data["n_tilings"]).ravel()[0])
        return TileCodingSarsaAgent(rep, n_tilings=n_tilings, n_tiles_per_dim=4,
                                    max_size=max_size, alpha=0.05, gamma=0.95, seed=42)

    elif algo == "dqn":
        if not HAS_TORCH:
            raise ImportError("PyTorch required for DQN")
        mlp_name = name or weight_name(algo, rep_name)
        pt_path = os.path.join(weights_dir, f"{mlp_name}.pt")
        if os.path.exists(pt_path):
            hidden_dims = _mlp_hidden_dims_from_checkpoint(pt_path)
        else:
            hidden_dims = (128,)
        return DoubleDQNAgent(rep, hidden_dims=hidden_dims, alpha=0.001, gamma=0.95, seed=42)

    raise ValueError(f"Unknown algo: {algo}")


def weight_name(algo, rep, seed=0, weights_dir=None):
    """Return the weight file stem for algo/rep/seed, e.g. double_dqn__compact_seed0."""
    return f"{ALGO_IDS[algo]}__{rep}_seed{seed}"


def make_env(seed=None) -> SnakeEnv:
    """Same grid and step limit as training."""
    return SnakeEnv(grid_size=GRID_SIZE, max_steps_factor=MAX_STEPS_FACTOR, seed=seed)


def load_trained_agent(algo, rep_name, weights_dir=WEIGHTS_DIR, seed=0):
    """Load a trained agent from saved weights."""
    name = weight_name(algo, rep_name, seed=seed, weights_dir=weights_dir)
    agent = make_agent(algo, rep_name, weights_dir=weights_dir, name=name)
    load_agent_weights(agent, name, weights_dir)
    agent.epsilon = 0.0   # fully greedy for evaluation
    return agent


def render_frame(surface, env, agent_name="", score_info="", q_vals=None):
    """Render one frame of the game onto a pygame surface."""
    cs = CELL_SIZE
    grid_w = env.grid_size * cs
    panel_h = 60

    surface.fill(COLOR_BG)

    # Grid lines
    for x in range(env.grid_size + 1):
        pygame.draw.line(surface, COLOR_GRID, (x * cs, 0), (x * cs, grid_w))
    for y in range(env.grid_size + 1):
        pygame.draw.line(surface, COLOR_GRID, (0, y * cs), (grid_w, y * cs))

    # Snake
    for i in range(len(env.snake) - 1, -1, -1):
        sx, sy = env.snake[i]
        color = COLOR_SNAKE_HEAD if i == 0 else COLOR_SNAKE_BODY
        rect = pygame.Rect(sx * cs + 1, sy * cs + 1, cs - 2, cs - 2)
        pygame.draw.rect(surface, color, rect)

        if i == 0:
            # Eyes
            cx, cy = sx * cs + cs // 2, sy * cs + cs // 2
            dx, dy = env.direction
            perp_x, perp_y = -dy, dx
            offset = cs // 5
            fwd = cs // 6
            eye_r = max(2, cs // 10)
            e1 = (cx + perp_x * offset + dx * fwd, cy + perp_y * offset + dy * fwd)
            e2 = (cx - perp_x * offset + dx * fwd, cy - perp_y * offset + dy * fwd)
            pygame.draw.circle(surface, (255, 255, 255), e1, eye_r)
            pygame.draw.circle(surface, (255, 255, 255), e2, eye_r)

    # Food
    fx, fy = env.food
    if 0 <= fx < env.grid_size and 0 <= fy < env.grid_size:
        food_rect = pygame.Rect(fx * cs + 2, fy * cs + 2, cs - 4, cs - 4)
        pygame.draw.rect(surface, COLOR_FOOD, food_rect, border_radius=cs // 4)

    # Info panel
    panel_y = grid_w + 5
    font = pygame.font.SysFont("monospace", 16)
    font_small = pygame.font.SysFont("monospace", 13)

    # Agent name
    if agent_name:
        name_surf = font.render(agent_name, True, COLOR_TEXT)
        surface.blit(name_surf, (8, panel_y))

    # Score and steps
    info_text = f"Score: {env.score}   Steps: {env.steps}   Length: {len(env.snake)}"
    info_surf = font_small.render(info_text, True, COLOR_TEXT_DIM)
    surface.blit(info_surf, (8, panel_y + 22))

    # Q-values
    if q_vals is not None:
        q_text = f"Q: [{q_vals[0]:+.1f}, {q_vals[1]:+.1f}, {q_vals[2]:+.1f}]"
        q_surf = font_small.render(q_text, True, COLOR_TEXT_DIM)
        surface.blit(q_surf, (8, panel_y + 40))


def record_gif(algo, rep_name, n_episodes=3, max_steps_per_ep=200, fps=10,
               weights_dir=WEIGHTS_DIR, seed=0):
    """Record gameplay as a GIF."""
    if not HAS_PYGAME:
        print("pygame required for recording")
        return
    if not HAS_PIL:
        print("Pillow required for GIF recording. Install: pip install Pillow")
        return

    os.makedirs(RECORDINGS_DIR, exist_ok=True)

    agent = load_trained_agent(algo, rep_name, weights_dir=weights_dir, seed=seed)
    env = make_env(seed=999)

    grid_w = GRID_SIZE * CELL_SIZE
    panel_h = 60
    surface = pygame.Surface((grid_w, grid_w + panel_h))

    algo_label = ALGO_IDS[algo]
    name = f"{algo_label} + {rep_name}"
    frames = []

    pygame.init()
    pygame.font.init()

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

            render_frame(surface, env, agent_name=name, q_vals=q_vals)
            frame_data = pygame.image.tostring(surface, "RGB")
            frame_img = Image.frombytes("RGB", (grid_w, grid_w + panel_h), frame_data)
            frames.append(frame_img)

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
        print(f"Saved GIF ({len(frames)} frames): {filepath}")


def watch_live(algo, rep_name, fps=10, weights_dir=WEIGHTS_DIR, seed=0):
    """Watch a trained agent play live with Pygame."""
    if not HAS_PYGAME:
        print("pygame required for live playback")
        return

    pygame.init()
    agent = load_trained_agent(algo, rep_name, weights_dir=weights_dir, seed=seed)
    env = make_env(seed=int(time.time()) % 10000)

    grid_w = GRID_SIZE * CELL_SIZE
    panel_h = 60
    screen = pygame.display.set_mode((grid_w, grid_w + panel_h))
    algo_label = ALGO_IDS[algo]
    seed_label = f" seed={seed}"
    pygame.display.set_caption(f"Snake RL — {algo_label} + {rep_name}{seed_label}")
    clock = pygame.time.Clock()

    wdir_label = f" [{weights_dir}]" if weights_dir != WEIGHTS_DIR else ""
    name = f"{algo_label} + {rep_name}{seed_label}{wdir_label}"
    obs, _ = env.reset()
    running = True
    total_episodes = 0
    total_score = 0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    obs, _ = env.reset()
                elif event.key == pygame.K_UP:
                    fps = min(60, fps + 2)
                elif event.key == pygame.K_DOWN:
                    fps = max(2, fps - 2)

        q_vals = agent.q_values(obs) if hasattr(agent, "q_values") else None
        action = agent.act(obs)
        obs, _, term, trunc, info = env.step(action)

        render_frame(screen, env, agent_name=name, q_vals=q_vals)
        pygame.display.flip()
        clock.tick(fps)

        if term or trunc:
            total_episodes += 1
            total_score += env.score
            avg = total_score / total_episodes
            pygame.display.set_caption(
                f"Snake RL — {name} | Ep {total_episodes} | Avg: {avg:.1f} | "
                f"Last: {env.score} | {info.get('cause', '')}"
            )
            time.sleep(0.5)
            obs, _ = env.reset()

    pygame.quit()


def main():
    parser = argparse.ArgumentParser(
        description="Snake RL Gameplay Recording",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  # Watch DQN on compact representation (seed 0)
  python scripts/record_gameplay.py --watch dqn compact

  # Watch a specific seed
  python scripts/record_gameplay.py --watch dqn compact --seed 3

  # Record a GIF
  python scripts/record_gameplay.py --record --algo dqn --rep compact

  # Record GIFs for every configuration
  python scripts/record_all_gifs.py

Agents are trained with scripts/run_experiments.py.
        """,
    )
    parser.add_argument("--record", action="store_true",
                        help="Record a GIF of one agent (needs --algo and --rep)")
    parser.add_argument("--watch", nargs=2, metavar=("ALGO", "REP"),
                        help="Watch a trained agent play live")
    parser.add_argument("--algo", type=str, default=None,
                        choices=list(ALGO_IDS))
    parser.add_argument("--rep", type=str, default=None,
                        choices=list(REPRESENTATIONS))
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--weights-dir", type=str, default=WEIGHTS_DIR,
                        help="Directory containing saved weights (default: weights/)")
    parser.add_argument("--seed", type=int, default=0,
                        help="Which seed's weights to load (default: 0)")
    args = parser.parse_args()

    wdir = args.weights_dir

    if args.watch:
        algo, rep = args.watch
        if algo not in ALGO_IDS:
            parser.error(f"ALGO must be one of {list(ALGO_IDS)}")
        watch_live(algo, rep, fps=args.fps, weights_dir=wdir, seed=args.seed)
    elif args.record:
        if not (args.algo and args.rep):
            parser.error("--record needs --algo and --rep (use scripts/record_all_gifs.py for all agents)")
        record_gif(args.algo, args.rep, fps=args.fps, weights_dir=wdir, seed=args.seed)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
