# A* opponent for the evaluation. Copied from astar_agent.py on the DQN branch, so we play against the same opponents
import heapq
import random
DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))  # up, right, down, left -> action ids 0..3

HUNGRY_HEALTH = 30


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def occupied(state):
    """Cells that are blocked next turn. A non-stacked tail tip is freed."""
    cells = set()
    for sn in state["board"]["snakes"]:
        body = [(p["x"], p["y"]) for p in sn["body"]]
        cells.update(body if len(body) < sn["length"] else body[:-1])
    return cells


def head_danger(state):
    """Cells a longer-or-equal enemy head could move into next turn."""
    me, cells = state["you"], set()
    for sn in state["board"]["snakes"]:
        if sn["id"] == me["id"] or sn["length"] < me["length"]:
            continue
        hx, hy = sn["head"]["x"], sn["head"]["y"]
        cells.update((hx + dx, hy + dy) for dx, dy in DELTAS)
    return cells


def astar_first_step(start, goal, w, h, blocked, allowed_first=None):
    """Action id of the first step on a shortest path, or None.
    allowed_first restricts which actions may be used as the very first step."""
    heap = [(manhattan(start, goal), 0, start)]
    g, first = {start: 0}, {start: None}
    while heap:
        _, cost, pos = heapq.heappop(heap)
        if cost > g[pos]:
            continue
        if pos == goal:
            return first[pos]
        for a, (dx, dy) in enumerate(DELTAS):
            if pos == start and allowed_first is not None and a not in allowed_first:
                continue
            n = (pos[0] + dx, pos[1] + dy)
            if not (0 <= n[0] < w and 0 <= n[1] < h) or n in blocked:
                continue
            if cost + 1 < g.get(n, 10**9):
                g[n] = cost + 1
                first[n] = a if pos == start else first[pos]
                heapq.heappush(heap, (cost + 1 + manhattan(n, goal), cost + 1, n))
    return None


def flood_area(start, w, h, blocked, limit=60):
    seen, stack = {start}, [start]
    while stack and len(seen) < limit:
        x, y = stack.pop()
        for dx, dy in DELTAS:
            n = (x + dx, y + dy)
            if 0 <= n[0] < w and 0 <= n[1] < h and n not in blocked and n not in seen:
                seen.add(n)
                stack.append(n)
    return len(seen)


def astar_move(state):
    """Pick an action id (0=up,1=right,2=down,3=left) for state['you']."""
    b, me = state["board"], state["you"]
    w, h = b["width"], b["height"]
    head = (me["head"]["x"], me["head"]["y"])
    my_len = me["length"]
    blocked = occupied(state)
    danger = head_danger(state)

    # All moves that don't hit a wall or a body.
    moves = []
    for a, (dx, dy) in enumerate(DELTAS):
        n = (head[0] + dx, head[1] + dy)
        if 0 <= n[0] < w and 0 <= n[1] < h and n not in blocked:
            moves.append((a, n))
    if not moves:
        return random.randrange(4)

    # Prefer moves that avoid head-to-head cells and don't enter a tiny pocket.
    safe = [m for m in moves if m[1] not in danger]
    roomy = [m for m in safe if flood_area(m[1], w, h, blocked, limit=my_len) >= my_len]
    candidates = roomy or safe or moves
    allowed = {a for a, _ in candidates}

    # Foods, nearest first; skip ones an enemy reaches first (unless we're hungry).
    enemies = [sn for sn in b["snakes"] if sn["id"] != me["id"]]

    def contested(food):
        mine = manhattan(head, food)
        for sn in enemies:
            theirs = manhattan((sn["head"]["x"], sn["head"]["y"]), food)
            if theirs < mine or (theirs == mine and sn["length"] >= my_len):
                return True
        return False

    foods = sorted(((f["x"], f["y"]) for f in b["food"]), key=lambda f: manhattan(head, f))
    hungry = me["health"] < HUNGRY_HEALTH
    targets = [f for f in foods if hungry or not contested(f)]

    for food in targets[:3]:
        a = astar_first_step(head, food, w, h, blocked, allowed)
        if a is not None:
            return a

    # No suitable food path: take the candidate move with the most open space.
    return max(candidates, key=lambda m: flood_area(m[1], w, h, blocked))[0]