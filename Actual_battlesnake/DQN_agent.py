import random
import numpy as np
from stable_baselines3 import DQN

MODEL = DQN.load("dqn_blackout.zip")

DELTAS = [(0,1), (1,0), (0, -1), (-1, 0)]
MOVES = ("up", "right", "down", "left")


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
    """Convert one Battlesnake board dictionary into the seven inputs of our network.

    # todo: you can replace this logic with something you wish, I just explain this as a minimal version here
    1. Find our head and look one cell up, right, down and left, in that order.
       For each direction, record 1 if the next cell is inside the board and
       clear of our body, otherwise 0. These flags describe immediate danger;
       the agent can still choose any of the four actions.
    2. Find the nearest apple by Manhattan distance. Record how far it is from
       the head in x and y, relative to the board size. If no apple is present,
       using the head as the default gives an offset of (0, 0).
    3. Add the fraction of health remaining and return the seven numbers.
       We reuse this function in dqn_battlesnake.py: the trained network expects
       exactly the same inputs in exactly the same order when playing a real game.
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

    food = min(b["food"], key=lambda p:(abs(p["x"]-x)+abs(p["y"]-y), p["x"], p["y"]),
               default=s["head"])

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
                     n_enemies / 3], dtype=np.float32)

def choose_move(state):
    observation = prepare_observation(state)
    action, _ = MODEL.predict(observation, deterministic=True)
    move = MOVES[int(action)]

    safe = [MOVES[i] for i in range(4) if observation[i] > 0.5]
    if safe and move not in safe:
        move = random.choice(safe)
    return move