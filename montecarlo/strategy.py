# These functions determine how snakes move and how food influences decisions.

from game.movement import DIRECTIONS, get_legal_moves, simulate_turn
from collections import deque

from . import hisss_tools

# vælger moves for mostander snakes i simulationen. Den antager at slangen altid går efter æbler
def choose_opponent_moves(state, rng):
    actions = {}
    for snake in state["snakes"]:
        if not snake["alive"] or snake["id"] == state["you"]:
            continue
        moves = get_legal_moves(state, snake["id"])
        if not moves:
            actions[snake["id"]] = "up"
            continue

        food_ranks = food_route_ranks(state, snake["id"], moves)
        if food_ranks:
            best_rank = min(food_ranks.values())
            actions[snake["id"]] = rng.choice(
                [move for move in moves if food_ranks.get(move) == best_rank]
            )
        elif state.get("food"):
            actions[snake["id"]] = choose_rollout_move(
                dict(state, you=snake["id"]),
                moves,
                rng,
            )
        else:
            actions[snake["id"]] = rng.choice(moves)
    return actions

# simulere en tur med vores slanges move og mostander snakes moves. Den returnere den nye game state
def advance_state(state, our_move, rng):
    actions = choose_opponent_moves(state, rng)
    move = our_move if our_move in DIRECTIONS else "up"
    actions[state["you"]] = move

    snake = get_snake(state, state["you"])
    if snake is None or not snake["alive"] or not snake["body"]:
        raise ValueError("Cannot advance a state without a living player snake")

    dx, dy = DIRECTIONS[move]
    hx, hy = snake["body"][0]
    ate_food = (hx + dx, hy + dy) in {
        tuple(position) for position in state.get("food", [])
    }

    # BLACKOUT: simulerer med HISSS i Blackout, ellers med vores egen simulator
    if state.get("blackout"):
        next_state = hisss_tools.advance(state, actions)
    else:
        next_state = simulate_turn(state, actions)

    # BLACKOUT: antallet af skjulte modstandere følger med til næste tur
    if "hidden_opponents" in state:
        next_state["hidden_opponents"] = state["hidden_opponents"]

    next_snake = get_snake(next_state, state["you"])
    food_eaten = state.get("_food_eaten", 0)
    if ate_food and next_snake is not None and next_snake["alive"]:
        food_eaten += 1
    next_state["_food_eaten"] = food_eaten
    return next_state

# rangere lovlige moves ud fra hvor tæt de er på æblerne. Jo lavere rank jo bedre move
def food_route_ranks(state, snake_id, moves):
    food = {tuple(position) for position in state.get("food", [])}
    if not food:
        return {}

    snake = get_snake(state, snake_id)
    if snake is None or not snake["body"]:
        return {}

    blocked = set()
    for other in state["snakes"]:
        if not other["alive"]:
            continue
        body = [tuple(position) for position in other["body"]]
        if other["id"] == snake_id:
            blocked.update(body[1:-1])
        else:
            blocked.update(body)

    distance = {}
    queue = deque()
    for position in food:
        x, y = position
        if (
            0 <= x < state["width"]
            and 0 <= y < state["height"]
            and position not in blocked
        ):
            distance[position] = 0
            queue.append(position)

    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRECTIONS.values():
            position = (x + dx, y + dy)
            nx, ny = position
            if not (0 <= nx < state["width"] and 0 <= ny < state["height"]):
                continue
            if position in blocked or position in distance:
                continue
            distance[position] = distance[(x, y)] + 1
            queue.append(position)

    hx, hy = snake["body"][0]
    ranks = {}
    for move in moves:
        dx, dy = DIRECTIONS[move]
        next_head = (hx + dx, hy + dy)
        if next_head in food:
            ranks[move] = (0, 0)
        elif next_head in distance:
            ranks[move] = (1, distance[next_head])
    return ranks

# vælger et move for vores slange ud fra hvor tæt den er på æblerne. Hvis der ikke er nogen æbler vælger den et random move
def choose_rollout_move(state, moves, rng):
    ranks = food_route_ranks(state, state["you"], moves)
    if ranks:
        best_rank = min(ranks.values())
        return rng.choice([move for move in moves if ranks.get(move) == best_rank])

    food = {tuple(position) for position in state.get("food", [])}
    if not food:
        return rng.choice(moves)

    snake = get_snake(state, state["you"])
    if snake is None or not snake["body"]:
        return rng.choice(moves)

    hx, hy = snake["body"][0]
    distances = {
        move: min(
            abs(hx + DIRECTIONS[move][0] - x)
            + abs(hy + DIRECTIONS[move][1] - y)
            for x, y in food
        )
        for move in moves
    }
    nearest = min(distances.values())
    return rng.choice([move for move in moves if distances[move] == nearest])

# henter slangen her igen fordi gad ik cirkulær dependency
def get_snake(state, snake_id):
    return next((s for s in state["snakes"] if s["id"] == snake_id), None)