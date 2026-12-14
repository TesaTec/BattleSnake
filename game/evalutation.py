from game.movement import get_legal_moves, get_snake
from game.movement import DIRECTIONS

# evaluerer en game state ud fra hvor meget plads der er for slangen, hvor mange moves der kan overleve, hvor mange forskellige head positions der kan nås, hvor tæt den er på æblerne og hvor mange æbler den har spist
def evaluate_state(state):
    snake_id = state["you"]
    snake = get_snake(state, snake_id)
    if snake is None or not snake["alive"]:
        return 0.0

    alive = [s for s in state["snakes"] if s["alive"]]
    # BLACKOUT: man har kun vundet hvis der ikke er skjulte modstandere
    if len(alive) == 1 and not state.get("hidden_opponents", 0):
        return 1.0

    legal_moves = get_legal_moves(state, snake_id)
    if not legal_moves or not get_safe_moves(state, snake_id): 
        return 0.0

    reachable = count_reachable_space(state, snake_id)
    if reachable < snake["length"]:
        return 0.0
    # eating is no longer penalised
    cap = 0.25 * state["width"] * state["height"]
    space_score = min(reachable / cap, 1.0)

    opp_lens = [s["length"] for s in alive if s["id"] != snake_id]
    # BLACKOUT: der kan være nul synlige modstandere
    edge = snake["length"] - max(opp_lens) if opp_lens else 0
    length_score = 0.5 + max(-3, min(3, edge)) / 6

    health_score = max(0, min(snake["health"], 100)) / 100
    hunger = 1.0 - health_score

    food_score = 0.0
    food = state.get("food", [])
    if food:
        hx, hy = snake["body"][0]
        nearest = min(abs(hx - x) + abs(hy - y) for x, y in food)
        food_score = 1.0 / (1.0 + nearest / 5)

    reward = (
        0.55 * space_score
        + 0.20 * length_score
        + 0.10 * health_score
        + 0.10 * food_score * (0.3 + 0.7 * hunger)
    )
    
    return max(0.0, min(reward, 1.0))

# regner ud hvor mange moves der kan overleve og hvor mange forskellige head positions der kan nås
def count_reachable_space(state, snake_id):
    snake = get_snake(state, snake_id)
    if snake is None or not snake["alive"] or not snake["body"]:
        return 0

    width = state["width"]
    height = state["height"]
    start = tuple(snake["body"][0])
    blocked = set()

    for other in state["snakes"]:
        if not other["alive"]:
            continue
        body = [tuple(p) for p in other["body"]]
        if other["id"] == snake_id:
            blocked.update(body[1:])
        else:
            blocked.update(body)

    blocked.discard(start)
    queue = [start]
    visited = {start}
    index = 0

    while index < len(queue):
        x, y = queue[index]
        index += 1
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            position = (x + dx, y + dy)
            nx, ny = position
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            if position in blocked or position in visited:
                continue
            visited.add(position)
            queue.append(position)

    return max(0, len(visited) - 1)
# finedr alle lovlige moves for slangen og returnerer dem
def get_safe_moves(state, snake_id):
    snake = get_snake(state, snake_id)
    if snake is None or not snake["alive"] or not snake["body"]:
        return []

    safe_moves = []

    for move in get_legal_moves(state, snake_id):
        reachable, required = get_move_space(state, snake_id, move)
        if reachable >= required:
            safe_moves.append(move)

    return safe_moves
# regner ud hvor meget plads der er for slangen i en given move
def get_move_space(state, snake_id, move):
    snake = get_snake(state, snake_id)
    if snake is None or not snake["alive"] or not snake["body"]:
        return 0, 0

    body = [tuple(position) for position in snake["body"]]
    food = {tuple(position) for position in state.get("food", [])}
    dx, dy = DIRECTIONS[move]
    head = (body[0][0] + dx, body[0][1] + dy)
    next_body = [head] + (body if head in food else body[:-1])
    next_snake = dict(snake, body=next_body)
    next_state = dict(
        state,
        snakes=[
            next_snake if other["id"] == snake_id else other
            for other in state["snakes"]
        ],
    )
    return count_reachable_space(next_state, snake_id), len(next_body)
# regner ud hvor meget plads der er for slangen i en given state
def space_state_priority(state, snake_id):
    snake = get_snake(state, snake_id)
    if snake is None or not snake["alive"]:
        return -1, -1

    exits = len(get_legal_moves(state, snake_id))
    return exits, snake["health"]
    