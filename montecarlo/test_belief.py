import random
from montecarlo.blackout import Belief, BlackoutConfig
from montecarlo.blackout import apply_fog, visible_cells
from montecarlo.algorithm import is_terminal
from montecarlo.algorithm import evaluate_state

W = H = 11
def snake(i, body, health=90):
    return {"id": i, "alive": True, "health": health, "length": len(body), "body": body}

full = {"width": W, "height": H, "you": "a", "food": [(1, 1), (5, 6), (9, 9)],
        "snakes": [snake("a", [(5,5),(5,4),(5,3)]),
                   snake("b", [(6,6),(6,7),(6,8)]),
                   snake("c", [(10,10),(10,9),(10,8)])]}

cfg = BlackoutConfig(view_distance=2, view_metric="chebyshev", num_opponents=2)
obs = apply_fog(full, "a", 2, "chebyshev", new_food=[(9, 9)])
assert {s["id"] for s in obs["snakes"]} == {"a", "b"}, "c is out of view"
assert (1, 1) not in obs["food"] and (9, 9) in obs["food"], "new food global, old food fogged"

b = Belief(cfg)
b.update(obs, 0)
rng = random.Random(1)
st = b.sample(obs, rng)
assert st["hidden_opponents"] == 1            # c never seen
assert not is_terminal(st) and evaluate_state(st) < 1.0

# Turn 1: b walks out of view -> becomes a ghost; food (5,6) gets eaten by b out of sight
full2 = dict(full, snakes=[snake("a", [(5,6),(5,5),(5,4)]),
                           snake("b", [(10,6),(9,6),(8,6)]),
                           snake("c", [(10,10),(10,9),(10,8)])], food=[(1,1)])
obs2 = apply_fog(full2, "a", 2, "chebyshev")
assert "b" not in {s["id"] for s in obs2["snakes"]}
b.update(obs2, 1)
for seed in range(200):
    st = b.sample(obs2, random.Random(seed))
    for s in st["snakes"]:
        if s["id"] == "a":
            continue
        assert not (set(s["body"]) & b.visible), "ghost inside visible region!"
    ids = {s["id"] for s in st["snakes"]}
    assert st["hidden_opponents"] == 2 - (len(ids) - 1)
print("ghost placements consistent with observation: ok")

# Visible-and-absent food is forgotten
obs3 = apply_fog(dict(full2, food=[]), "a", 2, "chebyshev")
b.update(obs3, 2)
assert (5, 6) not in b.food
print("food memory: ok")

# Reused game id with lower turn resets memory
b.update(obs, 0)
assert b.opponents.keys() == {"b"}
print("reset on new game: ok")