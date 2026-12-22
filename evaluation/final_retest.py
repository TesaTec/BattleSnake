"""Final check: play the chosen variants and A* on 1000 new games not used for choosing between them."""
import io
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

GAMES, CHUNK, FIRST_SEED = 1000, 100, 20_000_000
# variant -> (network width, {seed: run})
VARIANTS = {
    "baseline": (128, {0: 20, 1: 21, 2: 49}),
    "net_width=64": (64, {0: 29, 1: 47, 2: 57}),
    "gamma=0.9": (128, {0: 24, 1: 42, 2: 52}),
    "gamma=0.9, net_width=64": (64, {0: 59, 1: 60, 2: 61}),
}

def load_policy(run, seed, width, observe=None):
    """Rebuild the network and load its weights (PPO.load fails on these files in this setup).
    observe is the input function, by default the normal prepare_observation."""
    import torch
    from stable_baselines3 import PPO
    from training.ppo_training import SoloEnv, prepare_observation
    from simulation_tools.multi_tools import board_of
    observe = observe or prepare_observation
    torch.set_num_threads(1)
    model = PPO("MlpPolicy", SoloEnv(), policy_kwargs=dict(net_arch=[width] * 2), device="cpu")
    with zipfile.ZipFile(f"results/run{run}_seed{seed}_steps2048000/ppo.zip") as z:
        weights = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)
    model.policy.load_state_dict(weights)
    return lambda game: int(model.predict(observe(board_of(game, 0)), deterministic=True)[0])

def play(job):
    variant, seed, run, width, start = job
    from simulation_tools.multi_tools import evaluate_multi, board_of
    from baseline_agents.astar_agent import astar_move
    policy = load_policy(run, seed, width) if run else lambda game: astar_move(board_of(game, 0))
    rows = evaluate_multi(policy, CHUNK, first_seed=FIRST_SEED + start)
    return [(variant, seed, start + i, *row) for i, row in enumerate(rows)]

if __name__ == "__main__":
    agents = [(v, s, r, w) for v, (w, runs) in VARIANTS.items() for s, r in runs.items()] + [("A*", 0, None, None)]
    jobs = [(*a, start) for a in agents for start in range(0, GAMES, CHUNK)]
    with ProcessPoolExecutor(max(1, os.cpu_count() // 2)) as pool:
        rows = [row for chunk in pool.map(play, jobs) for row in chunk]
    games = pd.DataFrame(rows, columns=["variant", "seed", "game", "won", "turns", "apples", "return"])
    games.to_csv("results/final_retest_games.csv", index=False)

    per_seed = games.groupby(["variant", "seed"])[["won", "turns", "apples"]].mean()
    print(per_seed.won.unstack().to_string(float_format="%.3f"), "\n")
    table = per_seed.groupby("variant").agg(win_mean=("won", "mean"), win_std=("won", "std"),
                                            apples=("apples", "mean"), turns=("turns", "mean"))
    table = table.sort_values("win_mean", ascending=False)
    print(table.to_string(float_format="%.3f"))
    table.to_csv("results/final_retest.csv")
