"""Render PushT sim episodes with per-pixel ground truth masks, for the M45 check.

    python benchmarks/m45_pusht_render.py OUT.npz EPISODES SIZE STEPS

Needs a Python with `gym-pusht` (pymunk, pygame): `uv venv /tmp/simenv && uv pip install
--python /tmp/simenv gym-pusht`. A scripted pusher approaches the T from a random side and
pushes through it towards the middle of the arena, so the T slides and turns and stays in
view (an episode where the block still leaves the view is rendered again with the next seed).
Labels are drawn from the simulator state the way the env draws it (the T's fill plus its
1 pixel outline): 0 background, 1 T block, 2 agent (the block is drawn over the agent).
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
from gym_pusht.envs.pymunk_override import DrawOptions as PushTDrawOptions


def gt_labels(env, size):
    screen = pygame.Surface((512, 512))
    screen.fill((0, 0, 0))
    opts = pymunk.pygame_util.DrawOptions(screen)
    pusht_draw = PushTDrawOptions(screen)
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
        # the env draws each edge as a fat segment (radius 2) over the fill: label it too
        one = pymunk.space_debug_draw_options.SpaceDebugColor(1, 1, 1, 255)
        verts = [b.local_to_world(v) for v in sh.get_vertices()]
        for i, a in enumerate(verts):
            pusht_draw.draw_fat_segment(a, verts[(i + 1) % len(verts)], 2, one, one)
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
            # push roughly towards the middle of the arena, so the block stays in view
            to_mid = np.array([256.0, 256.0]) - bpos
            side = np.arctan2(-to_mid[1], -to_mid[0]) + rng.uniform(-np.pi / 3, np.pi / 3)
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
    seed = 1000
    for e in range(n):
        while True:  # keep episodes where the block stays fully in view
            f, lab, a, s = run(seed, size, steps, rng)
            seed += 1
            area = (lab == 1).reshape(len(lab), -1).sum(1)
            if area.min() >= 0.9 * np.median(area):
                break
            print("seed", seed - 1, "skipped: the block left the view", flush=True)
        data[f"frames_{e}"], data[f"labels_{e}"], data[f"action_{e}"], data[f"state_{e}"] = (
            f,
            lab,
            a,
            s,
        )
        print("episode", e, "rendered", flush=True)
    np.savez_compressed(out, **data)
