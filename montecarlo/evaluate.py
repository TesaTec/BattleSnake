# Tests the MCTS agents in Blackout with HISSS: 11x11, 4 snakes, view radius 5 (the project guide's setup).
# Our snake is player 0. The opponents are 3 different snakes: A* (1), BFS to food (2) and random (3).
# All agents play the same seeds.
# The fully observable result (MCTS_fo) comes from the normal-game evaluation, not from this script.
#   po_naive   MCTS_po without memory
#   po_memory  MCTS_po with memory
# Uses the same config as the server (configs/candidate_winner.json). Run from the repo root:
#   python -m montecarlo.evaluate --games 50
import argparse
import contextlib
import io
import json
import random
import statistics
import time
from contextlib import closing
from multiprocessing import Pool
from pathlib import Path

from baseline_agents.astar_agent import astar_move
from baseline_agents.bfs_agent import bfs_move
from baseline_agents.random_agent import random_move
from main import load_config

from . import hisss_tools
from .blackout import get_best_move_blackout

AGENTS = ["po_naive", "po_memory"]
OPPONENTS = {1: astar_move, 2: bfs_move, 3: random_move}


# finds our move for a given agent
def our_move(agent, game, game_id, config):
    request = hisss_tools.board_of(game, 0, game_id)
    memory = agent == "po_memory"
    return get_best_move_blackout(request, dict(config, blackout=dict(config.get("blackout", {}), memory=memory)))


# plays one game and returns the result
def play(job):
    agent, seed, config = job
    random.seed(seed)   # the A* bots break ties at random
    game_id = f"eval-{agent}-{seed}"
    move, crashes, apples = "up", 0, 0
    with closing(hisss_tools.new_game(seed)) as game, contextlib.redirect_stdout(io.StringIO()):
        while (game.turns_played < hisss_tools.TURN_LIMIT and game.is_player_alive(0)
               and not game.is_terminal()):
            try:
                move = our_move(agent, game, game_id, config)
            except Exception:
                crashes += 1   # like a server error: the game repeats the last move
            length = game.player_lengths()[0]
            game.step(tuple(
                hisss_tools.MOVES.index(move) if p == 0
                else OPPONENTS[p](hisss_tools.board_of(game, p, game_id))
                for p in game.players_at_turn()
            ))
            apples += int(game.is_player_alive(0) and game.player_lengths()[0] > length)
        alive = game.is_player_alive(0)
        return {
            "agent": agent, "seed": seed,
            "won": alive and game.is_terminal(),
            "outlived": sum(not game.is_player_alive(p) for p in range(1, game.num_players)),
            "turns": game.turns_played, "apples": apples, "crashes": crashes,
        }


# computes the win rate and averages for each agent
def summarise(games):
    summary = {}
    for agent in AGENTS:
        rows = [g for g in games if g["agent"] == agent]
        if not rows:
            continue
        n, wins = len(rows), sum(r["won"] for r in rows) / len(rows)
        summary[agent] = {
            "games": n,
            "win_rate": wins,
            "mean_outlived": statistics.mean(r["outlived"] for r in rows),
            "mean_turns": statistics.mean(r["turns"] for r in rows),
            "mean_apples": statistics.mean(r["apples"] for r in rows),
            "crashes": sum(r["crashes"] for r in rows),
        }
    return summary


# runs all games in parallel and saves the result in results/
def main():
    parser = argparse.ArgumentParser(description="Evaluate the MCTS agents in Blackout")
    parser.add_argument("--agents", nargs="+", default=AGENTS, choices=AGENTS)
    parser.add_argument("--games", type=int, default=50, help="games (seeds) per agent")
    parser.add_argument("--time-ms", type=float, help="search time per move (default: time_limit_ms from the config)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", default="results/blackout_eval.json")
    args = parser.parse_args()

    started = time.time()
    # same config as the server (configs/candidate_winner.json, or BATTLESNAKE_CONFIG)
    config = load_config()
    if args.time_ms is not None:
        config["time_limit_ms"] = args.time_ms
    args.time_ms = config["time_limit_ms"]
    jobs = [(agent, seed, config) for seed in range(args.games) for agent in args.agents]
    games = []
    with Pool(args.workers) as pool:
        for game in pool.imap_unordered(play, jobs):
            games.append(game)
            print(f"{len(games)}/{len(jobs)} {game['agent']} seed {game['seed']}: "
                  f"{'win' if game['won'] else game['turns']}", flush=True)

    summary = summarise(games)
    print(f"\n{args.games} games per agent vs A*, BFS and random, {args.time_ms:g} ms/move, "
          f"{time.time() - started:.0f} s")
    print(f"{'agent':<10} {'win rate':>8} {'outlived':>9} {'turns':>7} {'apples':>7} {'crashes':>8}")
    for agent, r in summary.items():
        print(f"{agent:<10} {r['win_rate']:>8.2f} {r['mean_outlived']:>9.2f} "
              f"{r['mean_turns']:>7.0f} {r['mean_apples']:>7.1f} {r['crashes']:>8}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(args), "summary": summary,
                               "games": sorted(games, key=lambda g: (g["agent"], g["seed"]))}, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
