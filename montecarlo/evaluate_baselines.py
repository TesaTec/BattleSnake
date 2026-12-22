"""Evaluate the fully observable MCTS model against the three baseline agents.

Run from the repository root:
    python -m montecarlo.evaluate_baselines --games 1000
"""

import argparse
import contextlib
import io
import json
import math
import os
import random
import statistics
import time
from contextlib import closing
from multiprocessing import Pool
from pathlib import Path

from baseline_agents.astar_agent import astar_move
from baseline_agents.bfs_agent import bfs_move
from baseline_agents.random_agent import random_move
from montecarlo.algorithm import get_best_move

from . import hisss_tools


OPPONENTS = {1: astar_move, 2: bfs_move, 3: random_move}


def percentile(values, fraction):
    if not values:
        return float("inf")
    values = sorted(values)
    index = max(0, min(len(values) - 1, math.ceil(fraction * len(values)) - 1))
    return values[index]


def play(job):
    seed, config = job
    random.seed(seed)
    game_id = f"eval-fo-{seed}"
    candidate_move = "up"
    candidate_times = []
    crashes = 0
    death_turn = {}

    with closing(hisss_tools.new_game(seed, view_radius=None)) as game:
        while (
            game.turns_played < hisss_tools.TURN_LIMIT
            and game.is_player_alive(0)
            and not game.is_terminal()
        ):
            actions = []
            for player in game.players_at_turn():
                request = hisss_tools.board_of(game, player, game_id)
                if player == 0:
                    started = time.perf_counter()
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            candidate_move = get_best_move(request, config)
                    except Exception:
                        crashes += 1
                    candidate_times.append(
                        (time.perf_counter() - started) * 1000
                    )
                    action = hisss_tools.MOVES.index(candidate_move)
                else:
                    action = OPPONENTS[player](request)

                legal_actions = game.available_actions(player)
                if action not in legal_actions:
                    action = legal_actions[0]
                actions.append(action)

            game.step(tuple(actions))

            for player in range(game.num_players):
                if (
                    player not in death_turn
                    and not game.is_player_alive(player)
                ):
                    death_turn[player] = game.turns_played

        won = game.is_terminal() and game.is_player_alive(0)
        candidate_death = death_turn.get(0, game.turns_played + 1)
        position = (
            1.0
            if won
            else 1.0 + sum(
                death_turn.get(player, game.turns_played + 1)
                > candidate_death
                for player in range(1, game.num_players)
            )
        )
        return {
            "seed": seed,
            "won": won,
            "position": position,
            "turns": game.turns_played,
            "candidate_ms": candidate_times,
            "crashes": crashes,
        }


def summarise(games):
    times = [
        elapsed
        for game in games
        for elapsed in game["candidate_ms"]
    ]
    return {
        "games": len(games),
        "wins": sum(game["won"] for game in games),
        "win_rate": sum(game["won"] for game in games) / max(1, len(games)),
        "average_position": (
            statistics.mean(game["position"] for game in games)
            if games else 0
        ),
        "mean_turns": (
            statistics.mean(game["turns"] for game in games)
            if games else 0
        ),
        "candidate_p95_ms": percentile(times, 0.95),
        "candidate_max_ms": max(times, default=float("inf")),
        "crashes": sum(game["crashes"] for game in games),
    }


def load_config(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate fully observable MCTS against random, BFS and A*"
    )
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--config",
        default=os.environ.get(
            "BATTLESNAKE_CONFIG",
            "configs/candidate_winner.json",
        ),
    )
    parser.add_argument(
        "--out",
        default="results/baseline_eval.json",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    jobs = [(seed, config) for seed in range(1, args.games + 1)]
    started = time.time()
    games = []

    with Pool(args.workers) as pool:
        for game in pool.imap_unordered(play, jobs):
            games.append(game)
            print(
                f"{len(games)}/{args.games} seed {game['seed']}: "
                f"{'win' if game['won'] else game['turns']}",
                flush=True,
            )

    summary = summarise(games)
    output = {
        "args": vars(args),
        "config": config,
        "summary": summary,
        "games": sorted(games, key=lambda game: game["seed"]),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print(
        f"\n{args.games} fully observable games in "
        f"{time.time() - started:.0f} s"
    )
    print(
        f"wins={summary['wins']} win_rate={summary['win_rate']:.1%} "
        f"avg_position={summary['average_position']:.2f} "
        f"p95={summary['candidate_p95_ms']:.1f} ms "
        f"max={summary['candidate_max_ms']:.1f} ms "
        f"crashes={summary['crashes']}"
    )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
