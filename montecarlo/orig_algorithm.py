from collections import deque
import math
import random
import time

from game import create_state, simulate_turn, get_legal_moves
from game.movement import DIRECTIONS
from .node import Node

SPACE_PROFILE_HORIZON = 12


def get_snake(state, snake_id):
    return next((s for s in state["snakes"] if s["id"] == snake_id), None)


def is_terminal(state):
    snake = get_snake(state, state["you"])
    if snake is None or not snake["alive"]:
        return True
    alive = [s for s in state["snakes"] if s["alive"]]
    return len(alive) <= 1 or not get_legal_moves(state, state["you"])


def choose_opponent_moves(state, rng):
    actions = {}
    for snake in state["snakes"]:
        if not snake["alive"] or snake["id"] == state["you"]:
            continue
        moves = get_legal_moves(state, snake["id"])
        if not moves:
            actions[snake["id"]] = "up"
            continue

        food_ranks = _food_route_ranks(state, snake["id"], moves)
        if food_ranks:
            best_rank = min(food_ranks.values())
            actions[snake["id"]] = rng.choice(
                [move for move in moves if food_ranks.get(move) == best_rank]
            )
        elif state.get("food"):
            actions[snake["id"]] = _choose_rollout_move(
                dict(state, you=snake["id"]),
                moves,
                rng,
            )
        else:
            actions[snake["id"]] = rng.choice(moves)
    return actions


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

    next_state = simulate_turn(state, actions)
    next_snake = get_snake(next_state, state["you"])
    food_eaten = state.get("_food_eaten", 0)
    if ate_food and next_snake is not None and next_snake["alive"]:
        food_eaten += 1
    next_state["_food_eaten"] = food_eaten
    return next_state


def select_child(node, exploration_constant):
    best_child = node.children[0]
    best_score = float("-inf")

    for child in node.children:
        if child.visits == 0:
            return child
        exploitation = child.average_reward()
        exploration = exploration_constant * math.sqrt(
            math.log(max(1, node.visits)) / child.visits
        )
        score = exploitation + exploration
        if score > best_score:
            best_score = score
            best_child = child

    return best_child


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


def space_state_priority(state, snake_id):
    snake = get_snake(state, snake_id)
    if snake is None or not snake["alive"]:
        return -1, -1

    exits = len(get_legal_moves(state, snake_id))
    return exits, snake["health"]


def future_space_profile(state, first_move, horizon, beam_width=2, deadline=None):
    if deadline is not None and time.perf_counter() >= deadline:
        return None

    rng = random.Random(0)
    first_state = advance_state(state, first_move, rng)
    if deadline is not None and time.perf_counter() >= deadline:
        return None

    snake_id = state["you"]
    snake = get_snake(first_state, snake_id)
    if snake is None or not snake["alive"] or not snake["body"]:
        return 0, 0

    frontier = [first_state]
    visited_heads = {tuple(snake["body"][0])}
    survived_depth = 0

    for _ in range(horizon):
        if deadline is not None and time.perf_counter() >= deadline:
            return None

        expanded = {}
        for current in frontier:
            if deadline is not None and time.perf_counter() >= deadline:
                return None

            current_snake = get_snake(current, snake_id)
            if current_snake is None or not current_snake["alive"]:
                continue
            for move in get_legal_moves(current, snake_id):
                if deadline is not None and time.perf_counter() >= deadline:
                    return None

                next_state = advance_state(current, move, rng)
                next_snake = get_snake(next_state, snake_id)
                if next_snake is None or not next_snake["alive"]:
                    continue
                visited_heads.add(tuple(next_snake["body"][0]))
                key = repr(
                    (
                        [
                            (other["id"], other["alive"], other["body"], other["health"])
                            for other in next_state["snakes"]
                        ],
                        next_state.get("food", []),
                    )
                )
                expanded[key] = next_state

        if not expanded:
            break
        survived_depth += 1
        frontier = sorted(
            expanded.values(),
            key=lambda candidate: space_state_priority(candidate, snake_id),
            reverse=True,
        )[:beam_width]

    return survived_depth, len(visited_heads)


def evaluate_state(state):
    snake_id = state["you"]
    snake = get_snake(state, snake_id)
    if snake is None or not snake["alive"]:
        return 0.0

    alive = [s for s in state["snakes"] if s["alive"]]
    if len(alive) == 1:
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
    edge = snake["length"] - max(opp_lens)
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


def _food_route_ranks(state, snake_id, moves):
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


def _choose_rollout_move(state, moves, rng):
    ranks = _food_route_ranks(state, state["you"], moves)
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


def rollout(state, rng, max_depth, deadline=None):
    current = state
    for _ in range(max_depth):
        if deadline is not None and time.perf_counter() >= deadline:
            return None
        if is_terminal(current):
            break
        moves = get_safe_moves(current, current["you"])
        if not moves:
            moves = get_legal_moves(current, current["you"])
            if not moves:
                break
        current = advance_state(current, _choose_rollout_move(current, moves, rng), rng)
    if deadline is not None and time.perf_counter() >= deadline:
        return None
    return evaluate_state(current)


def backpropagate(node, reward):
    while node is not None:
        node.visits += 1
        node.total_reward += reward
        node = node.parent


def get_best_move(game_state, config=None):
    start_time = time.perf_counter()
    config = config or {}
    simulations_limit = max(1, int(config.get("simulations", 100)))
    max_depth = max(1, int(config.get("max_depth", 30)))
    exploration_constant = float(config.get("exploration_constant", 1.414))
    time_limit_ms = max(1.0, float(config.get("time_limit_ms", 350)))
    deadline = start_time + time_limit_ms / 1000

    state = create_state(game_state) if "board" in game_state else game_state
    rng = random.Random()
    snake_id = state["you"]
    legal_moves = get_legal_moves(state, snake_id)

    if not legal_moves:
        return "up"

    safe_moves = get_safe_moves(state, snake_id)
    root_moves = safe_moves or legal_moves
    food_ranks = _food_route_ranks(state, snake_id, root_moves)
    if len(root_moves) > 1 and time.perf_counter() < deadline:
        space_horizon = min(max_depth, SPACE_PROFILE_HORIZON)
        space_profiles = {}
        for move in root_moves:
            profile = future_space_profile(
                state,
                move,
                space_horizon,
                deadline=deadline,
            )
            if profile is None:
                break
            space_profiles[move] = profile

        if len(space_profiles) == len(root_moves):
            best_depth = max(profile[0] for profile in space_profiles.values())
            depth_candidates = [
                move
                for move in root_moves
                if space_profiles[move][0] == best_depth
            ]
            best_space = max(space_profiles[move][1] for move in depth_candidates)
            space_floor = math.ceil(best_space * 0.75)
            open_space_moves = [
                move
                for move in depth_candidates
                if space_profiles[move][1] >= space_floor
            ]
            if open_space_moves:
                root_moves = open_space_moves

    root = Node(state, untried_moves=root_moves)
    simulations = 0

    while simulations < simulations_limit:
        if time.perf_counter() >= deadline:
            break

        node = root
        depth = 0

        while (
            node.is_fully_expanded()
            and node.children
            and depth < max_depth
            and not is_terminal(node.state)
        ):
            node = select_child(node, exploration_constant)
            depth += 1

        if node.untried_moves and depth < max_depth and not is_terminal(node.state):
            move = rng.choice(node.untried_moves)
            node.untried_moves.remove(move)
            next_state = advance_state(node.state, move, rng)
            child = Node(
                next_state,
                parent=node,
                move=move,
                untried_moves=get_safe_moves(next_state, snake_id),
            )
            node.children.append(child)
            node = child

        reward = rollout(node.state, rng, max_depth, deadline)
        if reward is None or time.perf_counter() >= deadline:
            break
        backpropagate(node, reward)
        simulations += 1

    if not root.children:
        food_candidates = [move for move in root_moves if move in food_ranks]
        if food_candidates:
            return min(food_candidates, key=lambda move: food_ranks[move])
        return root_moves[0]

    viable_children = [
        child for child in root.children if child.average_reward() > 0
    ]
    if not viable_children:
        food_candidates = [move for move in root_moves if move in food_ranks]
        if food_candidates:
            return min(food_candidates, key=lambda move: food_ranks[move])
        return root_moves[0]

    best_reward = max(child.average_reward() for child in viable_children)
    root_snake = get_snake(state, snake_id)
    snake_length = max(1, len(root_snake["body"])) if root_snake is not None else 1
    space_priority = 1 / (4 * snake_length)
    health = root_snake["health"] if root_snake is not None else 100
    tile_reward = 1 / (3 * snake_length * (1 + space_priority))
    reward_tolerance = tile_reward if health <= 50 else tile_reward / 2
    children_by_move = {child.move: child for child in viable_children}
    food_candidates = [
        move
        for move in root_moves
        if move in food_ranks
        and (
            move not in children_by_move
            or children_by_move[move].average_reward() >= best_reward - reward_tolerance
        )
    ]

    if food_candidates:
        best_move = min(
            food_candidates,
            key=lambda move: (
                food_ranks[move],
                -children_by_move[move].average_reward()
                if move in children_by_move
                else 0,
                -children_by_move[move].visits if move in children_by_move else 0,
            ),
        )
        if best_move not in children_by_move:
            return best_move
        best = children_by_move[best_move]
    else:
        best = max(
            viable_children,
            key=lambda child: (child.average_reward(), child.visits),
        )

    print(
        f"MCTS: {simulations} simulations, depth={max_depth}, "
        f"selected {best.move}, "
        f"visits={best.visits}, reward={best.average_reward():.3f}"
    )
    return best.move