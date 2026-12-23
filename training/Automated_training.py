import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STEPS = 2048000          # multiple of 2048
LONG_STEPS = 5 * STEPS   # 10,240,000
PARALLEL = 3             # trainings at the same time

# (run index, seed, extra flags). Run 20/21 are the baseline with two seeds.
RUNS = [
    (20, 0, []),
    (21, 1, []),
    (22, 0, ["--lr", "1e-4"]),
    (23, 0, ["--lr", "1e-3"]),
    (24, 0, ["--gamma", "0.9"]),
    (25, 0, ["--gamma", "0.999"]),
    (26, 0, ["--ent_coef", "0.001"]),
    (27, 0, ["--ent_coef", "0.03"]),
    (28, 0, ["--clip_range", "0.1"]),
    (29, 0, ["--net_width", "64"]),
    (30, 0, ["--net_width", "256"]),
]

CONFIGS = [flags for run, seed, flags in RUNS if run != 21]

MISSING = [(1, f) for f in CONFIGS[1:]] + [(2, f) for f in CONFIGS]
RUNS = RUNS + [(40 + i, seed, flags) for i, (seed, flags) in enumerate(MISSING)]
RUNS += [(59 + s, s, ["--net_width", "64", "--gamma", "0.9"]) for s in [0, 1, 2]]
# RQ1: the final variant without the kill reward.
RUNS += [(62 + s, s, ["--net_width", "64", "--gamma", "0.9", "--kill_reward", "0"]) for s in [0, 1, 2]]
# The final variant retrained in Blackout.
RUNS += [(65 + s, s, ["--net_width", "64", "--gamma", "0.9", "--blackout"]) for s in [0, 1, 2]]
# The final variant with five times as many steps.
RUNS += [(68 + s, s, ["--net_width", "64", "--gamma", "0.9", "--steps", str(LONG_STEPS)]) for s in [0, 1, 2]]

def run_one(job):
    run, seed, flags = job
    steps = LONG_STEPS if "--steps" in flags else STEPS
    folder = Path("results") / f"run{run}_seed{seed}_steps{steps}"
    if (folder / "ppo.zip").exists():            # already finished, skip
        print(f"skip run {run}")
        return
    log = Path("results") / f"run{run}.log"
    log.parent.mkdir(exist_ok=True)
    cmd = [sys.executable, "-m", "training.ppo_training", "--run", str(run), "--seed", str(seed),
           "--steps", str(STEPS), *flags]
    print("start:", " ".join(cmd))
    with log.open("w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    print(f"done run {run}")

if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        list(pool.map(run_one, RUNS))