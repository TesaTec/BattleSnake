import time

from montecarlo.algorithm import get_best_move
from game import get_legal_moves


# Create a test game state
state = {
    "game_id": "mcts_test",
    "turn": 0,
    "width": 11,
    "height": 11,
    "you": "snake1",

    "snakes": [
        {
            "id": "snake1",
            "health": 100,
            "body": [(5, 5), (5, 4), (5, 3)],
            "length": 3,
            "alive": True,
        },
        {
            "id": "snake2",
            "health": 100,
            "body": [(8, 8), (8, 7), (8, 6)],
            "length": 3,
            "alive": True,
        },
    ],

    "food": [(2, 5), (7, 3)],
    "hazards": [],
}

# Get legal moves
legal_moves = get_legal_moves(state)

print("Legal moves:", legal_moves)

# Run MCTS
start_time = time.perf_counter()

best_move = get_best_move(state)

elapsed = (time.perf_counter() - start_time) * 1000

print("\nMCTS result:")
print("Selected move:", best_move)
print("Time taken:", round(elapsed, 2), "ms")

# Validate result
assert best_move in legal_moves, "MCTS selected an illegal move!"

print("\nMCTS test successful!")