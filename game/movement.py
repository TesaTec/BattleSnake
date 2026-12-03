DIRECTIONS = {
    "up": (0, 1),
    "down": (0, -1),
    "left": (-1, 0),
    "right": (1, 0),
}


def get_snake(state, snake_id):
    return next((s for s in state["snakes"] if s["id"] == snake_id), None)


def get_legal_moves(state, snake_id=None):
    if snake_id is None:
        snake_id = state["you"]

    snake = get_snake(state, snake_id)
    if snake is None or not snake["alive"]:
        return []

    head = tuple(snake["body"][0])
    food = {tuple(p) for p in state.get("food", [])}
    own_body = [tuple(p) for p in snake["body"]]
    own_tail = own_body[-1]

    occupied = set()
    for other in state["snakes"]:
        if not other["alive"]:
            continue
        body = [tuple(p) for p in other["body"]]
        if other["id"] == snake_id:
            occupied.update(body[1:-1])
        else:
            occupied.update(body)

    legal_moves = []
    for move, (dx, dy) in DIRECTIONS.items():
        new_head = (head[0] + dx, head[1] + dy)
        x, y = new_head

        if not (0 <= x < state["width"] and 0 <= y < state["height"]):
            continue
        if new_head in occupied:
            continue
        if new_head in food and new_head == own_tail:
            continue
        legal_moves.append(move)

    return legal_moves


def simulate_turn(state, actions):
    import copy

    new_state = copy.deepcopy(state)
    food = {tuple(p) for p in new_state.get("food", [])}
    hazards = {tuple(p) for p in new_state.get("hazards", [])}
    alive_snakes = [s for s in new_state["snakes"] if s["alive"]]

    old_bodies = {
        s["id"]: [tuple(p) for p in s["body"]]
        for s in alive_snakes
    }

    new_heads = {}
    ate_food = {}

    for snake in alive_snakes:
        snake_id = snake["id"]
        move = actions.get(snake_id, "up")
        if move not in DIRECTIONS:
            move = "up"

        dx, dy = DIRECTIONS[move]
        hx, hy = old_bodies[snake_id][0]
        new_heads[snake_id] = (hx + dx, hy + dy)
        ate_food[snake_id] = new_heads[snake_id] in food

    food.difference_update({
        new_heads[sid] for sid in new_heads if ate_food[sid]
    })

    new_bodies = {}
    for snake in alive_snakes:
        sid = snake["id"]
        body = old_bodies[sid]
        head = new_heads[sid]
        new_bodies[sid] = [head] + body if ate_food[sid] else [head] + body[:-1]

    dead = set()
    hazard_damage = new_state.get("hazard_damage", 14)

    for snake in alive_snakes:
        sid = snake["id"]
        x, y = new_heads[sid]

        if not (0 <= x < new_state["width"] and 0 <= y < new_state["height"]):
            dead.add(sid)

        health = 100 if ate_food[sid] else snake["health"] - 1
        if (x, y) in hazards:
            health -= hazard_damage

        snake["health"] = health
        if health <= 0:
            dead.add(sid)

    for snake in alive_snakes:
        sid = snake["id"]
        head = new_heads[sid]

        for other in alive_snakes:
            if head in new_bodies[other["id"]][1:]:
                dead.add(sid)
                break

    for snake in alive_snakes:
        sid = snake["id"]
        for other in alive_snakes:
            oid = other["id"]
            if oid == sid or new_heads[oid] != new_heads[sid]:
                continue
            if len(new_bodies[oid]) >= len(new_bodies[sid]):
                dead.add(sid)
                break

    for snake in new_state["snakes"]:
        sid = snake["id"]
        if sid in new_bodies:
            snake["body"] = [list(p) for p in new_bodies[sid]]
            snake["length"] = len(snake["body"])
        if sid in dead:
            snake["alive"] = False

    new_state["food"] = [list(p) for p in food]
    new_state["turn"] = new_state.get("turn", 0) + 1
    return new_state
