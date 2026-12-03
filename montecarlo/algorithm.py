
import math
import random
import time

from game import create_state, simulate_turn, get_legal_moves
from .node import Node


def get_snake(state, snake_id):
    for snake in state["snakes"]:
        if snake["id"] == snake_id:
            return snake

    return None


def is_terminal(state):
    snake_id = state["you"]
    snake = get_snake(state, snake_id)

    if snake is None or not snake["alive"]:
        return True

    alive_snakes = [
        s for s in state["snakes"]
        if s["alive"]
    ]

    if len(alive_snakes) <= 1:
        return True

    if not get_legal_moves(state, snake_id):
        return True

    return False


def choose_opponent_moves(state, rng):
    actions = {}

    for snake in state["snakes"]:
        if not snake["alive"]:
            continue

        snake_id = snake["id"]

        if snake_id == state["you"]:
            continue

        legal_moves = get_legal_moves(state, snake_id)

        if legal_moves:
            actions[snake_id] = rng.choice(legal_moves)
        else:
            actions[snake_id] = "up"

    return actions


def advance_state(state, our_move, rng):
    actions = choose_opponent_moves(state, rng)

    actions[state["you"]] = our_move

    return simulate_turn(state, actions)


def select_child(node: Node, exploration_constant: float) -> Node:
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


def evaluate_state(state):
    """
    Returns a reward between 0 and 1.
    Higher values represent better outcomes for our snake.
    """

    snake_id = state["you"]
    snake = get_snake(state, snake_id)

    if snake is None or not snake["alive"]:
        return 0.0

    alive_snakes = [
        s for s in state["snakes"]
        if s["alive"]
    ]

    if len(alive_snakes) == 1:
        return 1.0

    health_score = max(0, min(snake["health"], 100)) / 100

    length_score = min(snake["length"] / 10, 1.0)

    legal_moves = get_legal_moves(state, snake_id)
    mobility_score = min(len(legal_moves) / 4, 1.0)

    food_score = 0.0

    if state["food"]:
        head_x, head_y = snake["body"][0]

        nearest_food = min(
            abs(head_x - x) + abs(head_y - y)
            for x, y in state["food"]
        )

        food_score = 1.0 / (1.0 + nearest_food / 5)

    reward = (
        0.35
        + 0.25 * health_score
        + 0.15 * length_score
        + 0.15 * mobility_score
        + 0.10 * food_score
    )

    return min(reward, 1.0)


def rollout(state, rng, max_depth):
    """
    Simulate a game using random legal moves.
    """

    current_state = state

    for _ in range(max_depth):

        if is_terminal(current_state):
            break

        legal_moves = get_legal_moves(
            current_state,
            current_state["you"]
        )

        if not legal_moves:
            break

        move = rng.choice(legal_moves)

        current_state = advance_state(
            current_state,
            move,
            rng
        )

    return evaluate_state(current_state)


def backpropagate(node, reward):
    while node is not None:
        node.visits += 1
        node.total_reward += reward
        node = node.parent


def get_best_move(game_state, config=None):
    """
    Main MCTS entry point.

    Accepts either a raw Battlesnake API request
    or a state already converted using create_state().

    Returns one of:
    up, down, left, right
    """
    config = config or {}

    simulations_limit = config.get("simulations", 100)
    max_depth = config.get("max_depth", 30)
    exploration_constant = config.get("exploration_constant", 1.414)
    time_limit_ms = config.get("time_limit_ms", 450)

    if "board" in game_state:
        state = create_state(game_state)
    else:
        state = game_state

    rng = random.Random()

    snake_id = state["you"]

    legal_moves = get_legal_moves(state, snake_id)

    if not legal_moves:
        return "up"

    root = Node(state)

    start_time = time.perf_counter()

    simulations = 0

    while simulations < simulations_limit:

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        if elapsed_ms >= time_limit_ms:
            break

        node = root
        depth = 0

        # 1. Selection
        while (
            node.is_fully_expanded()
            and node.children
            and depth < max_depth
            and not is_terminal(node.state)
        ):
            node = select_child(node, exploration_constant)
            depth += 1

        # 2. Expansion
        if (
            node.untried_moves
            and depth < max_depth
            and not is_terminal(node.state)
        ):
            move = rng.choice(node.untried_moves)
            node.untried_moves.remove(move)

            new_state = advance_state(
                node.state,
                move,
                rng
            )

            child = Node(
                new_state,
                parent=node,
                move=move
            )

            node.children.append(child)
            node = child

        # 3. Simulation
        reward = rollout(node.state, rng, max_depth)

        # 4. Backpropagation
        backpropagate(node, reward)

        simulations += 1

    # Select the most frequently visited root move.
    if not root.children:
        return rng.choice(legal_moves)

    best_child = max(
        root.children,
        key=lambda child: (
            child.visits,
            child.average_reward()
        )
    )

    print(
        f"MCTS: {simulations} simulations, "
        f"selected {best_child.move}, "
        f"visits={best_child.visits}, "
        f"reward={best_child.average_reward():.3f}"
    )

    return best_child.move
