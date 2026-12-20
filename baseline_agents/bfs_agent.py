# BFS baseline agent: goes for the nearest food. Takes the Battlesnake request and returns an action id 0..3, like astar_move
import random
from collections import deque

DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))  # up, right, down, left -> action ids 0..3


# moves along the shortest path to the nearest food (breadth-first search). Without a path it takes any free cell
def bfs_move(state):
    board = state["board"]
    w, h = board["width"], board["height"]
    head = (state["you"]["body"][0]["x"], state["you"]["body"][0]["y"])
    blocked = set()
    for snake in board["snakes"]:
        body = [(p["x"], p["y"]) for p in snake["body"]]
        blocked.update(body if len(body) < snake["length"] else body[:-1])   # the tail moves away
    food = {(f["x"], f["y"]) for f in board["food"]}

    def free(cell):
        return 0 <= cell[0] < w and 0 <= cell[1] < h and cell not in blocked

    queue, first = deque(), {head: None}
    for a, (dx, dy) in enumerate(DELTAS):
        cell = (head[0] + dx, head[1] + dy)
        if free(cell) and cell not in first:
            first[cell] = a
            queue.append(cell)
    while queue:
        cell = queue.popleft()
        if cell in food:
            return first[cell]
        for dx, dy in DELTAS:
            nxt = (cell[0] + dx, cell[1] + dy)
            if free(nxt) and nxt not in first:
                first[nxt] = first[cell]
                queue.append(nxt)
    safe = [a for a, (dx, dy) in enumerate(DELTAS) if free((head[0] + dx, head[1] + dy))]
    return random.choice(safe or range(4))
