"""Figures for the report, sized for one column (3.5 in) of a two-column paper. Saved in results/figures."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

STEPS, BINS = 2048000, 20
INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"
FINAL = "gamma=0.9, net_width=64"
NAMES = {
    FINAL: "Gamma 0.9 + width 64",
    "gamma=0.9": "Gamma 0.9", "gamma=0.999": "Gamma 0.999",
    "net_width=64": "Width 64", "net_width=256": "Width 256",
    "clip_range=0.1": "Clip range 0.1",
    "ent_coef=0.03": "Entropy 0.03", "ent_coef=0.001": "Entropy 0.001",
    "learning_rate=0.0001": "Learning rate 1e-4", "learning_rate=0.001": "Learning rate 1e-3",
    "baseline": "Default settings",
}
RUNS = {"baseline": {0: 20, 1: 21, 2: 49}, FINAL: {0: 59, 1: 60, 2: 61}}

OUT = Path("./results/figures")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.size": 8, "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)

def win_rates():
    """Every variant against A*, BFS and random: one dot per seed, a vertical tick for the mean."""
    games = pd.read_csv("./results/baselines_games.csv")
    games = games[games.variant.isin([*NAMES, "A*"])]
    seeds = games.groupby(["variant", "seed"]).won.mean() * 100
    astar = seeds["A*"].mean()
    means = seeds.drop("A*").groupby("variant").mean().sort_values()
    fig, ax = plt.subplots(figsize=(3.5, 3.3), layout="constrained")
    ax.axvline(astar, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(astar, len(means) - 0.35, f"A* {astar:.1f}", ha="center", va="bottom", color=INK)
    for y, (variant, mean) in enumerate(means.items()):
        color = BLUE if variant == FINAL else MUTED
        s = seeds[variant]
        ax.plot([s.min(), s.max()], [y, y], color=color, lw=1.5, alpha=0.35, zorder=2)
        ax.scatter(s, [y] * len(s), s=20, color=color, alpha=0.6, lw=0, zorder=3)
        ax.plot([mean, mean], [y - 0.3, y + 0.3], color=color, lw=2.5, zorder=4)
        ax.text(52, y, f"{mean:.1f}", va="center", ha="right", color=INK,
                fontweight="bold" if variant == FINAL else "normal")
    ax.set_yticks(range(len(means)), [NAMES[v] for v in means.index], color=INK)
    ax.get_yticklabels()[list(means.index).index(FINAL)].set_fontweight("bold")
    ax.text(52, len(means) - 0.35, "Mean", ha="right", va="bottom", color=MUTED)
    ax.set(xlim=(20, 52), ylim=(-0.6, len(means) - 0.4), xlabel="Win rate (%)")
    ax.set_xticks([20, 25, 30, 35, 40, 45])
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    save(fig, "win_rates")

def learning_curves():
    """Training win rate of the default settings and the final variant: mean over seeds, band = lowest to highest seed."""
    fig, ax = plt.subplots(figsize=(3.5, 2.4), layout="constrained")
    for variant, color in [("baseline", MUTED), (FINAL, BLUE)]:
        curves = []
        for seed, run in RUNS[variant].items():
            df = pd.read_csv(f"results/run{run}_seed{seed}_steps{STEPS}/training.csv")
            bins = (df.training_step * BINS // STEPS).clip(upper=BINS - 1)
            curves.append(df.groupby(bins).won.mean() * 100)
        c = pd.concat(curves, axis=1)
        x = (c.index + 0.5) * STEPS / BINS / 1e6
        ax.fill_between(x, c.min(axis=1), c.max(axis=1), color=color, alpha=0.18, lw=0)
        ax.plot(x, c.mean(axis=1), color=color, lw=2, label=NAMES[variant])
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="lower right", frameon=False)
    ax.set(xlabel="Training steps (millions)", ylabel="Training win rate (%)", xlim=(0, 2.05), ylim=(0, 30))
    ax.set_xticks([0, 0.5, 1, 1.5, 2])
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.tick_params(length=0)
    save(fig, "learning_curves")

if __name__ == "__main__":
    win_rates()
    learning_curves()
    print("Saved:", *sorted(p.name for p in OUT.iterdir()))
