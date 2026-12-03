# in our own simulation we need to understand coordinates but the api needs the string so therefore we map it like this
DIRECTIONS = {
    "up": (0, 1),
    "down": (0, -1),
    "left": (-1, 0),
    "right": (1, 0),
}


def get_legal_moves(state, snake_id=None):

    # return moves that dont kill us immediately. But it is not aware of other snakes -> only it own body and walls

    if snake_id is None:
        snake_id = state["you"]

    snake = next(
        (s for s in state["snakes"] if s["id"] == snake_id),
        None
    )

    if snake is None or not snake["alive"]:
        return []

    head_x, head_y = snake["body"][0]

    occupied = set()

    for other in state["snakes"]:
        if not other["alive"]:
            continue

        body = other["body"]

        # A tail may vacate its position if that snake does not eat that turn. So we exclude the last segment of the body from the occupied set, 
        # since there cant be an apple on the tail
        occupied.update(body[:-1])

    legal_moves = []

    for move, (dx, dy) in DIRECTIONS.items():

        new_head = (head_x + dx, head_y + dy)

        x, y = new_head

        # Wall collision
        if not (0 <= x < state["width"]):
            continue

        if not (0 <= y < state["height"]):
            continue

        # Body collision
        if new_head in occupied:
            continue

        legal_moves.append(move)

    return legal_moves



def simulate_turn(state, actions):
    
    # Simulate one multiplayer turn. does not change the actual game state yippie
    

    import copy

    new_state = copy.deepcopy(state)
    food = set(new_state["food"])
    hazards = set(new_state.get("hazards", []))

    alive_snakes = [
        snake for snake in new_state["snakes"]
        if snake["alive"]
    ]

    # Save the original bodies before moving.
    previous_bodies = {
        snake["id"]: list(snake["body"])
        for snake in alive_snakes
    }

    new_heads = {}
    ate_food = {}

    # Calculate all new heads before resolving any collisions.
    for snake in alive_snakes:
        snake_id = snake["id"]
        move = actions.get(snake_id, "up")

        if move not in DIRECTIONS:
            move = "up"

        dx, dy = DIRECTIONS[move]

        head_x, head_y = previous_bodies[snake_id][0]
        new_head = (head_x + dx, head_y + dy)

        new_heads[snake_id] = new_head
        ate_food[snake_id] = new_head in food

    # Determine which food locations are consumed.
    # A food location is removed once, even if multiple snakes target it.
    consumed_food = {
        new_heads[snake_id]
        for snake_id in new_heads
        if ate_food[snake_id]
    }
    food.difference_update(consumed_food)

    # Determine the body positions that remain after movement.
    # A snake eating food keeps its tail; otherwise its tail vacates.
    resulting_bodies = {}

    for snake in alive_snakes:
        snake_id = snake["id"]
        old_body = previous_bodies[snake_id]
        new_head = new_heads[snake_id]

        if ate_food[snake_id]:
            resulting_bodies[snake_id] = [new_head] + old_body
        else:
            resulting_bodies[snake_id] = [new_head] + old_body[:-1]

    dead_snakes = set()

    # Wall, health and hazard collisions.
    hazard_damage = new_state.get("hazard_damage", 15)

    for snake in alive_snakes:
        snake_id = snake["id"]
        x, y = new_heads[snake_id]

        if not (
            0 <= x < new_state["width"]
            and 0 <= y < new_state["height"]
        ):
            dead_snakes.add(snake_id)

        # Calculate health after movement.
        if ate_food[snake_id]:
            health = 100
        else:
            health = snake["health"] - 1

        if (x, y) in hazards:
            health -= hazard_damage

        snake["health"] = health

        if health <= 0:
            dead_snakes.add(snake_id)

    # Body collisions.
    for snake in alive_snakes:
        snake_id = snake["id"]
        head = new_heads[snake_id]

        for other in alive_snakes:
            body = resulting_bodies[other["id"]]

            # Exclude the other snake's new head.
            if head in body[1:]:
                dead_snakes.add(snake_id)
                break

    # Head-to-head collisions.
    for snake in alive_snakes:
        snake_id = snake["id"]
        head = new_heads[snake_id]
        own_length = len(resulting_bodies[snake_id])

        for other in alive_snakes:
            if other["id"] == snake_id:
                continue

            if new_heads[other["id"]] == head:
                other_length = len(resulting_bodies[other["id"]])

                # Equal lengths result in both snakes dying.
                if other_length >= own_length:
                    dead_snakes.add(snake_id)
                    break

    # Apply new bodies and remove dead snakes.
    for snake in new_state["snakes"]:
        snake_id = snake["id"]

        if snake_id in resulting_bodies:
            snake["body"] = resulting_bodies[snake_id]
            snake["length"] = len(snake["body"])

        if snake_id in dead_snakes:
            snake["alive"] = False

    new_state["food"] = list(food)
    new_state["turn"] += 1

    return new_state


