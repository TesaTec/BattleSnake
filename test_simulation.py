from game import create_state, simulate_turn, get_legal_moves


# Simple test state
state = {
    "game_id": "test",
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

    "food": [(6, 5)],
    "hazards": [],
}

print("Legal moves:")
print(get_legal_moves(state))

new_state = simulate_turn(
    state,
    {
        "snake1": "right",
        "snake2": "up",
    }
)

print("\nNew state:")
print(new_state)

print("\nSnake 1 head:")
print(new_state["snakes"][0]["body"][0])

print("\nSnake 1 health:")
print(new_state["snakes"][0]["health"])

# Test collision with own body
collision_state = {
    "game_id": "collision_test",
    "turn": 0,
    "width": 11,
    "height": 11,
    "you": "snake1",
    "snakes": [
        {
            "id": "snake1",
            "health": 100,
            "body": [(5, 5), (5, 4), (4, 4), (4, 5)],
            "length": 4,
            "alive": True,
        }
    ],
    "food": [],
    "hazards": [],
}

result = simulate_turn(collision_state, {"snake1": "down"})

print("\nCollision test:")
print("Alive:", result["snakes"][0]["alive"])

tail_collision_state = {
    "game_id": "tail_collision_test",
    "turn": 0,
    "width": 11,
    "height": 11,
    "you": "snake1",
    "snakes": [
        {
            "id": "snake1",
            "health": 100,
            "body": [(3, 4), (3, 3), (2, 3)],
            "length": 3,
            "alive": True,
        },
        {
            "id": "snake2",
            "health": 90,
            "body": [(5, 5), (5, 4), (4, 4)],
            "length": 3,
            "alive": True,
        },
    ],
    "food": [(5, 6)],
    "hazards": [],
}

result = simulate_turn(
    tail_collision_state,
    {
        "snake1": "right",
        "snake2": "up",
    }
)

print("\nOpponent tail collision test:")
for snake in result["snakes"]:
    print(snake["id"], "Alive:", snake["alive"])

head_to_head_state = {
    "game_id": "head_to_head_test",
    "turn": 0,
    "width": 11,
    "height": 11,
    "you": "snake1",
    "snakes": [
        {
            "id": "snake1",
            "health": 100,
            "body": [(4, 5), (3, 5), (2, 5)],
            "length": 3,
            "alive": True,
        },
        {
            "id": "snake2",
            "health": 100,
            "body": [(6, 5), (7, 5), (8, 5), (9, 5)],
            "length": 4,
            "alive": True,
        },
    ],
    "food": [],
    "hazards": [],
}

result = simulate_turn(
    head_to_head_state,
    {
        "snake1": "right",
        "snake2": "left",
    }
)

print("\nHead-to-head test:")

for snake in result["snakes"]:
    print(snake["id"], "Alive:", snake["alive"])    

health_test_state = {
    "game_id": "health_test",
    "turn": 0,
    "width": 11,
    "height": 11,
    "you": "snake1",
    "snakes": [
        {
            "id": "snake1",
            "health": 1,
            "body": [(5, 5), (5, 4), (5, 3)],
            "length": 3,
            "alive": True,
        }
    ],
    "food": [],
    "hazards": [],
}

result = simulate_turn(
    health_test_state,
    {"snake1": "right"}
)

print("\nHealth depletion test:")
print("Alive:", result["snakes"][0]["alive"])
print("Health:", result["snakes"][0]["health"])