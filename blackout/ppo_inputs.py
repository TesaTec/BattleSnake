"""The PPO inputs for Blackout: same 31 values in the same order as prepare_observation, but only from what we can see.

HISSS reports every hidden body part as (-1, -1). A snake without hidden parts is fully visible,
and only then do we know its length. Even then a snake that just ate looks one shorter than it is.
"""
import numpy as np
from simulation_tools.hisss_tools import DELTAS
from baseline_agents.astar_agent import flood_area, manhattan, occupied

VIEW_RADIUS = 5
VISIBLE_CELLS = 61          # cells within 5 steps of the head
APPLES, ENEMIES = 3, 3      # same as in ppo_training.py


def prepare_blackout(state):
    b, s = state["board"], state["you"]
    w, h = b["width"], b["height"]
    head = (s["head"]["x"], s["head"]["y"])
    around = [(head[0] + dx, head[1] + dy) for dx, dy in DELTAS]

    # 1. Free neighbour cells, and how much visible space there is behind each of them.
    blocked = occupied(state)
    safe = [0 <= x < w and 0 <= y < h and (x, y) not in blocked for x, y in around]
    hidden = {(x, y) for x in range(w) for y in range(h) if manhattan((x, y), head) > VIEW_RADIUS}
    space = [flood_area(cell, w, h, blocked | hidden, limit=VISIBLE_CELLS) / VISIBLE_CELLS if ok else 0
             for cell, ok in zip(around, safe)]

    # 2. Enemies whose head we can see, nearest first: (head, length difference or None if unknown).
    enemies = []
    for snake in b["snakes"]:
        enemy_head = (snake["head"]["x"], snake["head"]["y"])
        if snake["id"] == s["id"] or enemy_head[0] < 0:
            continue
        fully_visible = all(part["x"] >= 0 for part in snake["body"])
        enemies.append((enemy_head, snake["length"] - s["length"] if fully_visible else None))
    enemies.sort(key=lambda e: (manhattan(e[0], head), e[0]))

    # 3. Cells an enemy head can move into, unless we are sure that the enemy is shorter than us.
    def may_beat_us(diff):
        return diff is None or diff >= -1

    danger = {(x + dx, y + dy) for (x, y), diff in enemies if may_beat_us(diff) for dx, dy in DELTAS}
    head_risk = [cell in danger for cell in around]

    # 4. Nearest apples. With no known apple, point towards the centre of the board.
    foods = sorted(((f["x"], f["y"]) for f in b["food"]), key=lambda f: (manhattan(f, head), f))
    target = foods[0] if foods else (w // 2, h // 2)

    def contested(f):
        mine = manhattan(f, head)
        return any(manhattan(f, e) < mine or (manhattan(f, e) == mine and may_beat_us(diff))
                   for e, diff in enemies)

    def offset(cell):
        return [(cell[0] - head[0]) / (w - 1), (cell[1] - head[1]) / (h - 1)]

    more_apples = [v for f in foods[1:APPLES] for v in offset(f)]
    more_apples += [0.0] * (2 * (APPLES - 1) - len(more_apples))
    near_enemies = [v for e, diff in enemies[:ENEMIES] for v in (*offset(e), float(np.clip((diff or 0) / 10, -1, 1)))]
    near_enemies += [0.0] * (3 * ENEMIES - len(near_enemies))

    return np.array([*safe, *space, *head_risk, *offset(target),
                     s["health"] / 100,
                     float(bool(foods) and contested(target)),
                     s["length"] / (w * h),
                     len(enemies) / 3,          # visible enemies, not all living ones
                     *more_apples, *near_enemies], dtype=np.float32)