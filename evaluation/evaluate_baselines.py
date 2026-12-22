"""Test the PPO models against the report's three baseline agents: A*, BFS and random.

Same setup as montecarlo/evaluate.py on the heuristicTree branch, so the numbers can be compared
with MCTS: opponents 1-3 are A*, BFS and random, and the games use seeds 0-999. Full visibility.
Tests every trained run in results/tests.csv. Models already in baselines_games.csv are not played again.

--final instead plays the final variant (with and without kill reward), the default settings and A*
on 1000 new games that were never used for choosing a variant.

--blackout plays Blackout (every snake sees 5 cells from its head) on seeds 0-999: the final variant
retrained in Blackout, the final variant without retraining, and A*.
"""
import argparse
import os
import random
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path
import pandas as pd
from evaluation.final_retest import load_policy

GAMES, CHUNK = 1000, 50
FINAL_SEED = 30_000_000
FINAL = ["baseline", "gamma=0.9, net_width=64", "gamma=0.9, net_width=64, kill_reward=0"]
RETRAINED = "PPO retrained in Blackout"
BLACKOUT = ([(RETRAINED, s, 65 + s, 64) for s in range(3)] +
            [("PPO not retrained", s, 59 + s, 64) for s in range(3)])
COLUMNS = ["variant", "seed", "game", "won", "outlived", "turns", "apples"]
BASE = dict(learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, ent_coef=0.01, clip_range=0.2, net_width=128, kill_reward=5)

def trained_agents():
    """(variant, seed, run, width) for every 2,048,000-step run; a variant is named by what differs from the baseline."""
    tests = pd.read_csv("results/tests.csv").drop_duplicates(["run", "seed"], keep="last")
    return [(", ".join(f"{k}={r[k]:g}" for k in BASE if r[k] != BASE[k]) or "baseline",
             int(r.seed), int(r.run), int(r.net_width))
            for _, r in tests[tests.steps == 2048000].iterrows()]

def play(job):
    variant, seed, run, width, start, blackout = job
    from baseline_agents.astar_agent import astar_move
    from baseline_agents.bfs_agent import bfs_move
    from baseline_agents.random_agent import random_move
    from simulation_tools.hisss_tools import TURN_LIMIT
    from simulation_tools.multi_tools import board_of, new_multi_game, step_vs_astar, NUM_PLAYERS
    from blackout.ppo_inputs import prepare_blackout, VIEW_RADIUS
    enemies = {1: astar_move, 2: bfs_move, 3: random_move}
    policy = load_policy(run, seed, width, prepare_blackout if variant == RETRAINED else None) if run else lambda game: astar_move(board_of(game, 0))
    rows = []
    for g in range(start, start + CHUNK):
        random.seed(g)      # the baseline agents make some random choices
        with closing(new_multi_game(g, VIEW_RADIUS if blackout else None)) as game:
            apples, done = 0, False
            while not done and game.turns_played < TURN_LIMIT:
                _, done, ate = step_vs_astar(game, policy(game), enemies)
                apples += ate
            won = done and bool(game.is_player_alive(0))
            outlived = sum(not game.is_player_alive(p) for p in range(1, NUM_PLAYERS))
            rows.append((variant, seed, g, int(won), outlived, game.turns_played, apples))
    return rows

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--blackout", action="store_true")
    args = parser.parse_args()
    final, blackout = args.final, args.blackout
    if final and blackout:
        parser.error("Use either --final or --blackout.")
    name, first = ("baselines_final", FINAL_SEED) if final else ("blackout", 0) if blackout else ("baselines", 0)
    OUT = Path(f"results/{name}_games.csv")
    old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=COLUMNS)
    done = {k for k, n in old.groupby(["variant", "seed"]).size().items() if n == GAMES}
    agents = [a for a in (BLACKOUT if blackout else trained_agents()) + [("A*", 0, None, None)] 
              if a[:2] not in done and (not final or a[0] in FINAL + ["A*"])]
    print(f"{len(done)} agents already tested, playing {len(agents)}")
    jobs = [(*a, start, blackout) for a in agents for start in range(first, first + GAMES, CHUNK)]
    with ProcessPoolExecutor(max(1, os.cpu_count() * 3 // 4)) as pool:
        rows = [row for chunk in pool.map(play, jobs) for row in chunk]
    new = pd.DataFrame(rows, columns=COLUMNS)
    games = pd.concat([d for d in (old, new) if len(d)], ignore_index=True)
    games.to_csv(OUT, index=False)

    per_seed = games.groupby(["variant", "seed"])[["won", "outlived", "turns", "apples"]].mean()
    print(per_seed.won.unstack().to_string(float_format="%.3f"), "\n")
    table = per_seed.groupby("variant").agg(win_mean=("won", "mean"), win_std=("won", "std"), outlived=("outlived", "mean"),
                                            turns=("turns", "mean"), apples=("apples", "mean"))
    table = table.sort_values("win_mean", ascending=False)
    print(table.to_string(float_format="%.3f"))
    table.to_csv(f"results/{name}.csv")
