import random

DIRECTIONS = {
    "up": (0, 1),
    "down": (0, -1),
    "left": (-1, 0),
    "right": (1, 0),
}


def create_state(game_state):
    """Extract the information our agent needs."""

    board = game_state["board"]
    you = game_state["you"]

    return {
        "width": board["width"],
        "height": board["height"],
        "body": [
            (part["x"], part["y"])
            for part in you["body"]
        ],
        "food": {
            (item["x"], item["y"])
            for item in board["food"]
        },
        "hazards": {
            (item["x"], item["y"])
            for item in board.get("hazards", [])
        },
        "health": you["health"],
        "opponents": [
            [(part["x"], part["y"]) for part in snake["body"]]
            for snake in board["snakes"]
            if snake["id"] != you["id"]
        ],
        "hazard_damage": game_state["game"]["ruleset"]["settings"].get(
            "hazardDamagePerTurn", 14
        ),
    }


def get_legal_moves(state):
    """Find moves that avoid walls and known bodies."""

    head_x, head_y = state["body"][0]

    occupied = set(state["body"][1:-1])

    for opponent in state["opponents"]:
        occupied.update(opponent)

    legal_moves = []

    for direction, (dx, dy) in DIRECTIONS.items():
        new_head = (head_x + dx, head_y + dy)

        if not (0 <= new_head[0] < state["width"]):
            continue
        if not (0 <= new_head[1] < state["height"]):
            continue
        if new_head in occupied:
            continue

        legal_moves.append(direction)

    return legal_moves


def apply_move(state, direction):
    """Simulate one move of our snake."""

    dx, dy = DIRECTIONS[direction]
    new_head = (
        state["body"][0][0] + dx,
        state["body"][0][1] + dy,
    )

    ate_food = new_head in state["food"]

    new_body = [new_head] + state["body"][:]

    if not ate_food:
        new_body.pop()

    new_health = 100 if ate_food else state["health"] - 1

    if new_head in state["hazards"]:
        new_health -= state["hazard_damage"]

    new_state = {
        **state,
        "body": new_body,
        "food": state["food"] - {new_head} if ate_food else state["food"],
        "health": new_health,
    }

    alive = (
        new_health > 0
        and new_head not in new_body[1:]
        and 0 <= new_head[0] < state["width"]
        and 0 <= new_head[1] < state["height"]
    )

    return new_state, ate_food, alive