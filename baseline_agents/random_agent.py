# Random baseline agent. Takes the Battlesnake request and returns an action id 0..3, like astar_move
import random

DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))  # up, right, down, left -> action ids 0..3


# picks one of the 3 moves that do not go straight back into its own neck, fully at random
def random_move(state):
    body = state["you"]["body"]
    head = (body[0]["x"], body[0]["y"])
    neck = (body[1]["x"], body[1]["y"]) if len(body) > 1 else None
    options = [a for a, (dx, dy) in enumerate(DELTAS) if (head[0] + dx, head[1] + dy) != neck]
    return random.choice(options)
