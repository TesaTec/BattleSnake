import random
from montecarlo import algorithm as new, orig_algorithm as old
from game import simulate_turn, get_legal_moves

def snake(i, body, health=80):
    return {"id": i, "alive": True, "health": health, "length": len(body), "body": body}

rng = random.Random(7)
checked = 0
for game in range(40):
    cells = [(x, y) for x in range(11) for y in range(11)]
    rng.shuffle(cells)
    state = {"width": 11, "height": 11, "you": "a",
             "food": cells[:3],
             "snakes": [snake("a", [cells[3], (cells[3][0], (cells[3][1]+1) % 11), (cells[3][0], (cells[3][1]+2) % 11)]),
                        snake("b", [cells[40], (cells[40][0], (cells[40][1]+1) % 11)]),
                        snake("c", [cells[80]])]}
    for t in range(15):
        assert new.is_terminal(state) == old.is_terminal(state)
        assert new.evaluate_state(state) == old.evaluate_state(state)
        checked += 1
        acts = {}
        for s in state["snakes"]:
            if s["alive"]:
                lm = get_legal_moves(state, s["id"])
                acts[s["id"]] = rng.choice(lm) if lm else "up"
        if not state["snakes"][0]["alive"]:
            break
        state = simulate_turn(state, acts)
print(f"is_terminal and evaluate_state identical to the original on {checked} full-visibility states")