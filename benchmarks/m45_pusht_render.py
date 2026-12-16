"""Render PushT sim episodes with per-pixel ground truth masks, for the M45 check.

    python benchmarks/m45_pusht_render.py OUT.npz EPISODES SIZE STEPS

Needs a Python with `gym-pusht` (pymunk, pygame): `uv venv /tmp/simenv && uv pip install
--python /tmp/simenv gym-pusht`. A scripted pusher approaches the T from a random side and
pushes through it, so the T slides and turns. Labels are drawn from the simulator state:
0 background, 1 T block, 2 agent (the block is drawn over the agent, as in the render).
The npz holds frames_K (T, H, W, 3), labels_K (T, H, W), action_K and state_K per episode.
"""

import sys

import cv2
import gym_pusht  # noqa: F401
import gymnasium as gym
import numpy as np
import pygame
import pymunk
import pymunk.pygame_util


def gt_labels(env, size):
    screen = pygame.Surface((512, 512))
    screen.fill((0, 0, 0))
    opts = pymunk.pygame_util.DrawOptions(screen)
    # agent is added to the space before the block, so the block is drawn over it
    a = env.unwrapped.agent
    for sh in a.shapes:
        c = pymunk.pygame_util.to_pygame(a.position, opts.surface)
        pygame.draw.circle(screen, (2, 2, 2), c, sh.radius)
    b = env.unwrapped.block
    for sh in b.shapes:
        pts = [
            pymunk.pygame_util.to_pygame(b.local_to_world(v), opts.surface)
            for v in sh.get_vertices()
        ]
        pygame.draw.polygon(screen, (1, 1, 1), pts)
    lab = np.transpose(np.array(pygame.surfarray.pixels3d(screen))[..., 0], (1, 0))
    return cv2.resize(lab, (size, size), interpolation=cv2.INTER_NEAREST)


def run(seed, size, steps, rng):
    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels",
        observation_width=size,
        observation_height=size,
        visualization_width=size,
        visualization_height=size,
    )
    env.reset(seed=seed)
    u = env.unwrapped
    frames, labels, acts, states = [], [], [], []
    target = np.array(u.agent.position)
    for t in range(steps):
        bpos = np.array(u.block.position)
        if t % 20 == 0:  # pick a new push: approach a point beside the block, then push through it
            side = rng.uniform(0, 2 * np.pi)
            start = bpos + 110 * np.array([np.cos(side), np.sin(side)])
            end = bpos - 60 * np.array([np.cos(side), np.sin(side)])
        goal = start if t % 20 < 8 else end
        target = target + np.clip(goal - target, -25, 25) + rng.normal(0, 2, 2)
        target = np.clip(target, 20, 492)
        obs, *_ = env.step(target.astype(np.float32))
        frames.append(u._render(visualize=False))
        labels.append(gt_labels(env, size))
        acts.append(target.astype(np.float32))
        states.append(np.array([*u.agent.position, *u.block.position, u.block.angle], np.float32))
    env.close()
    return np.stack(frames), np.stack(labels), np.stack(acts), np.stack(states)


if __name__ == "__main__":
    out, n, size, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    rng = np.random.default_rng(0)
    data = {}
    for e in range(n):
        f, lab, a, s = run(1000 + e, size, steps, rng)
        data[f"frames_{e}"], data[f"labels_{e}"], data[f"action_{e}"], data[f"state_{e}"] = (
            f,
            lab,
            a,
            s,
        )
        print("episode", e, "rendered", flush=True)
    np.savez_compressed(out, **data)
