
import random
import time

from montecarlo.orig_algorithm import get_snake
from montecarlo.strategy import advance_state
from game.evalutation import space_state_priority
from game.movement import get_legal_moves

# forudser hvor meget plads der er for slangen ved fremtidige states og returnerer hvor mange moves der kan overleve og hvor mange forskellige head positions der kan nås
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
