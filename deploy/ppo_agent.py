"""The PPO agent for the Battlesnake server: standard game, 31 inputs, two hidden layers of 64.

ppo.zip is the final variant, run 61 (seed 2, 2,048,000 steps). prepare_observation must stay
identical to the one in training/ppo_training.py.
"""
import io
import random
import zipfile
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy

DELTAS = [(0, 1), (1, 0), (0, -1), (-1, 0)]
MOVES = ("up", "right", "down", "left")
APPLES = 3                  # how many of the nearest apples the network sees
ENEMIES = 3                 # how many of the nearest enemy snakes the network sees
OBS_SIZE = 16 + 2 * APPLES + 3 * ENEMIES
NET_WIDTH = 64


def load_model():
    """Rebuild the network and load its weights (PPO.load can fail on these files)."""
    policy = ActorCriticPolicy(gym.spaces.Box(-1., 1., (OBS_SIZE,), dtype=np.float32), gym.spaces.Discrete(4),
                               lambda _: 0.0, net_arch=[NET_WIDTH] * 2)
    with zipfile.ZipFile(Path(__file__).with_name("ppo.zip")) as z:
        weights = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)
    policy.load_state_dict(weights)
    return policy


MODEL = load_model()


def flood_fill(start, blocked, w, h):
    seen, stack = {start}, [start]
    while stack:
        cx, cy = stack.pop()
        for dx, dy in DELTAS:
            n = (cx+dx, cy+dy)
            if 0 <= n[0] < w and 0 <= n[1] < h and n not in blocked and n not in seen:
                seen.add(n)
                stack.append(n)
    return len(seen)


def prepare_observation(state):
    """Convert one Battlesnake board dictionary into the 31 inputs of our network, in this order:

    - Safe move (4): 1 if the next cell up, right, down or left is free, otherwise 0.
    - Area size (4): share of the board that can be reached after each move.
    - Head risk (4): 1 if an enemy at least as long as us can also move into that cell.
    - Nearest apple (2): x and y offset from our head, or (0, 0) without apples.
    - Health (1), nearest apple contested by an enemy (1), our length (1), enemies alive (1).
    - Second and third nearest apple (4): x and y offsets.
    - Enemies, nearest first (9): x and y offset of the head, and length difference.

    A trained network needs exactly the same inputs in the same order when it plays.
    """

    b, s = state["board"], state["you"]
    x, y = s["head"]["x"], s["head"]["y"]
    body = [(p["x"], p["y"]) for p in s["body"]]
    # HISSS may omit repeated tail cells; the official API includes them.
    # A single tail tip vacates its cell on the next move. A stacked tip stays blocked.
    blocked = set(body if len(body) < s["length"] else body[:-1])

    for snake in b["snakes"]:
        if snake["id"] != s["id"]:
            other = []
            for part in snake["body"]:
                other.append((part["x"], part["y"]))
            blocked.update(other if len(other) < snake["length"] else other[:-1])



    safe = [0 <= x+dx < b["width"] and 0 <= y+dy < b["height"] and (x+dx,y+dy) not in blocked
            for dx,dy in DELTAS]

    board_size = b["width"] * b["height"]
    space = []
    for (dx, dy), ok in zip(DELTAS, safe):
        if ok:
            reachable = flood_fill((x + dx, y + dy), blocked, b["width"], b["height"])
            space.append(reachable / board_size)
        else:
            space.append(0)

    danger = set()
    for snake in b["snakes"]:
        is_me = snake["id"] == s["id"]
        is_shorter = snake["length"] < s["length"]
        if is_me or is_shorter:
            continue

        hx = snake["head"]["x"]
        hy = snake["head"]["y"]
        for dx, dy in DELTAS:
            danger.add((hx + dx, hy + dy))

    head_risk = []
    for dx, dy in DELTAS:
        next_cell = (x + dx, y + dy)
        head_risk.append(next_cell in danger)

    # All apples, nearest first (Manhattan distance). The nearest one is used below as before.
    foods = sorted(b["food"], key=lambda p:(abs(p["x"]-x)+abs(p["y"]-y), p["x"], p["y"]))
    food = foods[0] if foods else s["head"]

    # The next nearest apples as x/y offsets from the head (|x| + |y| is their Manhattan distance).
    # Missing apples get (0, 0), the same "no apple" value the nearest apple uses.
    more_apples = []
    for f in foods[1:APPLES]:
        more_apples += [(f["x"] - x) / (b["width"] - 1), (f["y"] - y) / (b["height"] - 1)]
    more_apples += [0.0] * (2 * (APPLES - 1) - len(more_apples))

    enemies = sorted((sn for sn in b["snakes"] if sn["id"] != s["id"]),
                     key=lambda sn: (abs(sn["head"]["x"]-x)+abs(sn["head"]["y"]-y), sn["head"]["x"], sn["head"]["y"]))
    near_enemies = []
    for sn in enemies[:ENEMIES]:
        near_enemies += [(sn["head"]["x"] - x) / (b["width"] - 1), (sn["head"]["y"] - y) / (b["height"] - 1),
                         float(np.clip((sn["length"] - s["length"]) / 10, -1, 1))]
    near_enemies += [0.0] * (3 * ENEMIES - len(near_enemies))

    def contested(f):
        mine = abs(f["x"] - x) + abs(f["y"] - y)
        for sn in b["snakes"]:
            if sn["id"] == s["id"]:
                continue
            theirs = abs(f["x"] - sn["head"]["x"]) + abs(f["y"] - sn["head"]["y"])
            if theirs < mine or (theirs == mine and sn["length"] >= s["length"]):
                return True
        return False

    n_enemies = sum(1 for sn in b["snakes"] if sn["id"] != s["id"])
    return np.array([*safe, *space, *head_risk,
                     (food["x"] - x) / (b["width"] - 1), (food["y"] - y) / (b["height"] - 1),
                     s["health"] / 100,
                     float(bool(b["food"]) and contested(food)),
                     s["length"] / board_size,
                     n_enemies / 3,
                     *more_apples,
                     *near_enemies], dtype=np.float32)


def choose_move(state):
    observation = prepare_observation(state)
    action, _ = MODEL.predict(observation, deterministic=True)
    move = MOVES[int(action)]

    # Never crash on purpose: if the chosen cell is blocked, take a free one instead.
    safe = [MOVES[i] for i in range(4) if observation[i] > 0.5]
    if safe and move not in safe:
        move = random.choice(safe)
    return move
