# HISSS functions for Blackout, built like hisss_tools.py from exercise 6-7 and the DQN team's multi_tools_blackout.py.
# Only the Blackout agent uses HISSS. The normal game uses our own simulator (game/movement.py)
import json
from contextlib import closing

import hisss
from hisss.cpp.lib import CPP_LIB
from hisss.game.encoding import BestRestrictedEncodingConfig

MOVES = ("up", "right", "down", "left")   # HISSS action ids 0..3
HIDDEN = (-1, -1)                         # how HISSS marks hidden cells
TURN_LIMIT = 1000                         # same as in the exercise hisss_tools.py


# sets the HISSS seed so games can be repeated
def seed_native(seed):
    CPP_LIB.lib.set_seed(int(seed) % (2**31 - 1))


# creates a Blackout game with the same setup as the DQN team: 15x15, 4 snakes, view radius 5
def new_game(seed, num_players=4, size=15, view_radius=5):
    seed_native(seed)
    return hisss.BattleSnakeGame(hisss.BattleSnakeConfig(
        w=size, h=size, num_players=num_players, min_food=1, food_spawn_chance=15,
        all_actions_legal=True, view_radius=view_radius,
        ec=BestRestrictedEncodingConfig()))


# gets the request a player receives, with fog. HISSS makes a new game id every time,
# so we set a fixed id like a real server
def board_of(game, player, game_id):
    request = json.loads(hisss.to_battlesnake_json(game, player=player))
    request["game"]["id"] = game_id
    return request


# turns our board into a HISSS game. Like from_battlesnake in the exercise, but with several snakes.
# No food spawns in the simulation, since we cannot know where it will appear
def to_hisss(board):
    alive = [s for s in board["snakes"] if s["alive"]]
    width, height = board["width"], board["height"]
    for snake in alive:
        for x, y in snake["body"]:
            # HISSS does not check its input, and a cell off the board crashes the whole program
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(f"{snake['id']} has a cell off the board: {(x, y)}")
    game = hisss.BattleSnakeGame(hisss.BattleSnakeConfig(
        w=width,
        h=height,
        num_players=len(alive),
        all_actions_legal=True,
        init_turns_played=board.get("turn", 0),
        init_snake_pos={i: [list(p) for p in s["body"]] for i, s in enumerate(alive)},
        init_snake_len=[len(s["body"]) for s in alive],
        init_snake_health=[s["health"] for s in alive],
        init_food_pos=[list(p) for p in board.get("food", [])],
        min_food=0,
        food_spawn_chance=0,
    ))
    return game, alive


# simulates one turn with HISSS and returns the new board in our format. Like advance in the exercise
def advance(board, actions):
    game, alive = to_hisss(board)
    with closing(game):
        game.step(tuple(
            MOVES.index(actions[s["id"]]) if actions.get(s["id"]) in MOVES else 0
            for s in alive
        ))
        lengths = game.player_lengths()
        healths = game.player_healths()
        player = {s["id"]: i for i, s in enumerate(alive)}
        snakes = []
        for snake in board["snakes"]:
            i = player.get(snake["id"])
            if i is None:                       # already dead
                snakes.append(snake)
            elif not game.is_player_alive(i):   # died this turn
                snakes.append(dict(snake, alive=False))
            else:
                # HISSS stores a stacked tail as one cell, so we write it out to the full length
                body = [(int(x), int(y)) for x, y in game.player_pos(i)]
                body += [body[-1]] * (int(lengths[i]) - len(body))
                snakes.append(dict(snake, body=body, length=len(body), health=int(healths[i])))
        food = [(int(x), int(y)) for x, y in game.food_pos()]
    return dict(board, snakes=snakes, food=food, turn=board.get("turn", 0) + 1)
