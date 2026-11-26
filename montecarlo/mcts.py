"""Open-loop MCTS: plan from a Battlesnake request."""

import math
import random
import time

from dataclasses import dataclass, field

from .constants import SIMULATIONS, MAX_DEPTH, TIME_LIMIT
from .game_state import create_state, get_legal_moves, apply_move


@dataclass
class Node:
    parent: object = None
    depth: int = 0
    visits: int = 0
    total: float = 0.0
    children: dict = field(default_factory=dict)  # action -> node
    state: dict = None
    reward: float = 0.0


def selection(root, game, horizon, C=1.4):
    """Search through the most promising actions the tree has already included. Return (selected node, prefix reward).

    1. We start the selection at the root with zero prefix reward (=rewards that are gained during the selection phase).
       The supplied game is the Battlesnake state at the root.
       Each node stores its own simulated state.
       The horizon counts moves from the root.

    2. We keep on selecting new nodes until
        - the snake has no legal moves,
        - the node has reached the horizon,
        - or at least one legal action has no child yet, which leaves that action for exploration.

    3. Score each child using its mean return plus an exploration bonus:
       UCB = W/N + C × √(ln(P)/N), where W is the child's total return,
       N is its visit count and P is the current parent's visit count.
       Each existing child has already been visited at least once.
       Choose the child with the highest UCB score.

    4. Add the reward stored in that child to the prefix reward and continue
       from the child at step 2.

       Do not change visit counts here. We will do this in the backpropagation phase.
    """

    node = root
    prefix_reward = 0.0

    if node.state is None:
        node.state = game

    while node.depth < horizon:
        legal_moves = get_legal_moves(node.state)

        if not legal_moves:
            break

        if len(node.children) < len(legal_moves):
            break

        best_child = None
        max_UCB = float("-inf")

        for action, child in node.children.items():
            UCB = (child.total / child.visits + C * math.sqrt(math.log(node.visits) / child.visits))
            if UCB > max_UCB:
                max_UCB = UCB
                best_child = child
        if best_child is None:
            break

        prefix_reward += best_child.reward
        node = best_child

    return node, prefix_reward


def exploration(node, game, horizon, rng):
    """Expand the selected node once. Return (newly added node, reward for
    this one move to the newly added node).

    The given node represents the state selected by the selection phase.
    It will become the parent of the newly added node.

    1. If the snake has no legal moves or the node's depth has reached
       the horizon, return that same node and zero.
    2. Otherwise, selection stopped because there is an untried action.
       Find any of the actions that do not have a corresponding child node.
    3. Apply this action using the Battlesnake simulator. Create one child
       node with the selected node as its parent and a depth one greater
       than its parent's.
       Store that node as a child in the parent's dictionary.
    4. Return the new child and the immediate reward.
    """

    if node.depth >= horizon:
        return node, 0.0

    legal_moves = get_legal_moves(node.state)

    if not legal_moves:
        return node, 0.0

    untried_actions = [
        action for action in legal_moves
        if action not in node.children
    ]

    if not untried_actions:
        return node, 0.0

    action = rng.choice(untried_actions)

    new_state, ate_food, alive = apply_move(node.state, action)

    # A simple reward for survival and collecting food.
    if not alive:
        reward = -20.0
    else:
        reward = 1.0
        if ate_food:
            reward += 10.0

    new_node = Node(parent=node, depth=node.depth + 1, state=new_state, reward=reward)

    node.children[action] = new_node

    return new_node, reward


def simulation(game, remaining_horizon, rng):
    """Play out the rest of the simulated future. Return the sum of NEW rewards.

       The game represents the state of the previously generated node
       of the expansion phase.

    1. Start with zero return.
    2. While moves remain, get all the legal moves by calling
       get_legal_moves(game).
    3. Use rng.choice() to choose one at random.
    4. Advance the simulated state by that move using simulate_move().
    5. Add its reward to the return and reduce remaining_horizon by 1.
       Go back to step 2.
    6. If the snake dies, apply a negative reward and stop.
    7. After the loop, return the sum.
    """

    total_reward = 0.0
    current_state = game

    while remaining_horizon > 0:
        moves = get_legal_moves(current_state)

        if not moves:
            total_reward -= 20.0
            break

        action = rng.choice(moves)

        current_state, ate_food, alive = apply_move(current_state, action)

        if not alive:
            total_reward -= 20.0
            break

        total_reward += 1.0

        if ate_food:
            total_reward += 10.0

        remaining_horizon -= 1

    return total_reward


def backpropagation(node, value):
    """Update the tree's nodes visit and total reward.

    1. Begin at the node returned by exploration.
    2. Record one additional visit at this node and add value to its total.
    3. Use the node's parent as the next node and repeat step 2 until
       the parent becomes None.

    This function does not return anything.
    """

    total_return = value

    while node is not None:
        total_return += node.reward
        node.visits += 1
        node.total += total_return
        node = node.parent


def search(game, iterations, rng, horizon=12):
    """This function implements MCTS by combining the four functions implemented above."""

    if iterations < 1 or horizon < 1:
        raise ValueError("Search needs at least one iteration and a positive horizon.")
    root = Node(state=game)
    start_time = time.monotonic()

    for _ in range(iterations):
        # Respect the computation time limit.
        if time.monotonic() - start_time >= TIME_LIMIT:
            break
        node, prefix = selection(root, game, horizon)
        leaf, reward = exploration(node, game, horizon, rng)
        tail = simulation(leaf.state, horizon - leaf.depth, rng)

        backpropagation(leaf, tail)

    if not root.children:
        legal_moves = get_legal_moves(game)
        return rng.choice(legal_moves) if legal_moves else "up"

    return max(
        root.children,
        key=lambda action: (root.children[action].total / root.children[action].visits),
    )


def battlesnake_move(state, iterations, rng, horizon=12):
    """Convert a Battlesnake request into a search state and choose a move."""

    game = create_state(state)

    return search(game, iterations, rng, horizon)


def get_best_move(game_state):
    """Entry point used by the existing main.py."""

    rng = random.Random()

    return battlesnake_move(
        game_state,
        SIMULATIONS,
        rng,
        MAX_DEPTH,
    )