"""Fair comparison: average each config's fixed-game test results over seeds."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

STEPS = 2048000
BINS = 25
PARAMS = ["learning_rate", "gamma", "gae_lambda", "ent_coef", "clip_range", "net_width", "kill_reward"]
BASE = dict(learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, ent_coef=0.01, clip_range=0.2, net_width=128, kill_reward=5)

tests = pd.read_csv("results/tests.csv").drop_duplicates(["run", "seed"], keep="last")
tests = tests[tests.steps == STEPS].copy()
# Name each config by what differs from the baseline.
tests["variant"] = tests.apply(lambda r: ", ".join(
    f"{k}={r[k]:g}" for k in PARAMS if r[k] != BASE[k]) or "baseline", axis=1)

# 1. Table: mean and std over seeds
table = (tests.groupby("variant")
         .agg(seeds=("seed", "count"),
              win_mean=("win_rate", "mean"), win_std=("win_rate", "std"),
              win_min=("win_rate", "min"), win_max=("win_rate", "max"),
              apples=("apples", "mean"), turns=("turns", "mean"))
         .sort_values("win_mean", ascending=False))
print(table.to_string(float_format="%.3f"))
table.to_csv("results/comparison.csv")

# 2. Learning curves: each variant vs baseline, mean over seeds, band = min..max over seeds
def curve(r):
    df = pd.read_csv(Path("results") / f"run{r.run}_seed{r.seed}_steps{r.steps}" / "training.csv")
    df["bin"] = (df.training_step // (r.steps / BINS)).clip(upper=BINS - 1)
    return df.groupby("bin").won.mean() * 100

def draw(ax, group, color, label):
    c = pd.concat([curve(r) for r in group.itertuples()], axis=1)
    x = (c.index + 0.5) * STEPS / BINS
    ax.plot(x, c.mean(axis=1), color=color, label=f"{label} (n={c.shape[1]})")
    ax.fill_between(x, c.min(axis=1), c.max(axis=1), color=color, alpha=0.2, lw=0)

base = tests[tests.variant == "baseline"]
variants = [v for v in table.index if v != "baseline"]
fig, axes = plt.subplots(2, (len(variants) + 1) // 2, figsize=(16, 6), sharey=True, layout="constrained")
for ax, v in zip(axes.flat, variants):
    draw(ax, base, "grey", "baseline")
    draw(ax, tests[tests.variant == v], "#257de0", v)
    ax.set_title(v, fontsize=10)
    ax.legend(fontsize=7, frameon=False)
for ax in axes.flat[len(variants):]:
    ax.set_visible(False)
fig.supxlabel("Training steps")
fig.supylabel("Training win rate (%), vs A* + self-play")
fig.savefig("results/comparison.png", dpi=150)
