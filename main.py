# Welcome to
# __________         __    __  .__                               __
# \______   \_____ _/  |__/  |_|  |   ____   ______ ____ _____  |  | __ ____
#  |    |  _/\__  \\   __\   __\  | _/ __ \ /  ___//    \\__  \ |  |/ // __ \
#  |    |   \ / __ \|  |  |  | |  |_\  ___/ \___ \|   |  \/ __ \|    <\  ___/
#  |________/(______/__|  |__| |____/\_____>______>___|__(______/__|__\\_____>
#
# This file can be a nice home for your Battlesnake logic and helper functions.
#
# To get you started we've included code to prevent your Battlesnake from moving backwards.
# For more info see docs.battlesnake.com

# import random - old import
import typing

from montecarlo.algorithm import get_best_move
from montecarlo.blackout import get_best_move_blackout, reset_game
import json
import os
from pathlib import Path
import time

def load_config():
    config_path = os.environ.get(
        "BATTLESNAKE_CONFIG",
        "configs/candidate_winner.json"
    )

    with open(config_path, "r", encoding="utf-8") as file:
        return json.load(file)

    
# info is called when you create your Battlesnake on play.battlesnake.com
# and controls your Battlesnake's appearance
# TIP: If you open your Battlesnake URL in a browser you should see this data
def info() -> typing.Dict:
    print("INFO")

    return {
        "apiversion": "1",
        "author": "",  # TODO: Your Battlesnake Username
        "color": "#888888",  # TODO: Choose color
        "head": "default",  # TODO: Choose head
        "tail": "default",  # TODO: Choose tail
    }


# start is called when your Battlesnake begins a game
def start(game_state: typing.Dict):
    print("GAME START")


# end is called when your Battlesnake finishes a game
def end(game_state: typing.Dict):
    reset_game(game_state["game"]["id"])
    print("GAME OVER\n")


# move is called on every turn and returns your next move
# Valid moves are "up", "down", "left", or "right"
# See https://docs.battlesnake.com/api/example-move for available data

def move(game_state: typing.Dict) -> typing.Dict:
    config = load_config()

    start_time = time.perf_counter()
    # Blackout (the request has a view radius): MCTS_po. Otherwise: MCTS_fo.
    settings = game_state["game"].get("ruleset", {}).get("settings", {})
    if settings.get("viewRadius") is not None:
        next_move = get_best_move_blackout(game_state, config)
    else:
        next_move = get_best_move(game_state, config)
    elapsed_ms = (time.perf_counter() - start_time) * 1000

    metrics_path = os.environ.get("BATTLESNAKE_METRICS")

    if metrics_path:
        with open(metrics_path, "a", encoding="utf-8") as file:
            file.write(json.dumps({
                "turn": game_state["turn"],
                "snake": game_state["you"]["name"],
                "elapsed_ms": round(elapsed_ms, 2)
            }) + "\n")

    print(
        f"MOVE {game_state['turn']}: {next_move} "
        f"({elapsed_ms:.2f} ms)"
    )

    return {"move": next_move}
# Start server when `python main.py` is run
if __name__ == "__main__":
    from server import run_server

    run_server({"info": info, "start": start, "move": move, "end": end})
