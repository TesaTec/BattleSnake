import math
import random
import time

from game import create_state, get_legal_moves
from .node import Node
from game.evalutation import evaluate_state, get_safe_moves, space_state_priority
from strategy import advance_state, choose_opponent_moves, food_route_ranks, choose_rollout_move
from space_analysis import future_space_profile


SPACE_PROFILE_HORIZON = 12

# finder slangen
def get_snake(state, snake_id):
    return next((s for s in state["snakes"] if s["id"] == snake_id), None)

# tjekker om spillet er slut
def is_terminal(state):
    snake = get_snake(state, state["you"])
    if snake is None or not snake["alive"]:
        return True
    alive = [s for s in state["snakes"] if s["alive"]]
    return len(alive) <= 1 or not get_legal_moves(state, state["you"])

# vælger den bedste barn node baseret på UCB1 formel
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

# simulere femtidige ture og evaluere deres game state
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
        current = advance_state(current, choose_rollout_move(current, moves, rng), rng)
    if deadline is not None and time.perf_counter() >= deadline:
        return None
    return evaluate_state(current)

# opdatere visits counts og total reward for hver node i stien fra den aktuelle node til roden
def backpropagate(node, reward):
    while node is not None:
        node.visits += 1
        node.total_reward += reward
        node = node.parent

# kører MCTS algoritmen for at finde den bedste move for slangen baseret på nuværende game state og konfiguration. Den terminere hvis den ik holder sig for time limit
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
    food_ranks = food_route_ranks(state, snake_id, root_moves)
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