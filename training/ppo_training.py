"""Learn which direction to move in solo Battlesnake by playing games in HISSS.
Run: python dqn_train.py --seed 0 --steps 20000
Complete the two marked steps in train(). All other code in this file is supplied.
Deep reinforcement learning is pretty easy to do,
once you figured out the state representation and the rewards.
"""

import argparse
import copy
import csv
from collections import deque
from pathlib import Path
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from blackout.ppo_inputs import prepare_blackout, VIEW_RADIUS
from simulation_tools.hisss_tools import DELTAS, TURN_LIMIT
from simulation_tools.multi_tools import new_multi_game, board_of, step_vs_astar, replay_multi, NUM_PLAYERS, KILL_REWARD, evaluate_multi
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

def flood_fill(start, blocked, w, h):
    seen, stack = {start}, [start]
    while stack:
        cx, cy = stack.pop()
        for dx, dy in DELTAS:
            n = (cx+dx, cy+dy)
            if 0 <= n[0] < w and 0 <= n[1] < h and n not in blocked and n not in seen:
                seen.add(n)
                stack.append(n)
    return len(seen)

APPLES = 3                  # how many of the nearest apples the network sees
ENEMIES = 3                 # how many of the nearest enemy snakes the network sees
OBS_SIZE = 16 + 2 * APPLES + 3 * ENEMIES  # number of values prepare_observation returns


def prepare_observation(state):
    """Convert one Battlesnake board dictionary into the seven inputs of our network.

    # todo: you can replace this logic with something you wish, I just explain this as a minimal version here
    1. Find our head and look one cell up, right, down and left, in that order.
       For each direction, record 1 if the next cell is inside the board and
       clear of our body, otherwise 0. These flags describe immediate danger;
       the agent can still choose any of the four actions.
    2. Find the nearest apple by Manhattan distance. Record how far it is from
       the head in x and y, relative to the board size. If no apple is present,
       using the head as the default gives an offset of (0, 0).
    3. Add the fraction of health remaining and return the seven numbers.
       We reuse this function in dqn_battlesnake.py: the trained network expects
       exactly the same inputs in exactly the same order when playing a real game.
    """

    b, s = state["board"], state["you"]
    x, y = s["head"]["x"], s["head"]["y"]
    body = [(p["x"], p["y"]) for p in s["body"]]
    # HISSS may omit repeated tail cells; the official API includes them.
    # A single tail tip vacates its cell on the next move. A stacked tip stays blocked.
    blocked = set(body if len(body) < s["length"] else body[:-1])

    for snake in b["snakes"]:
        if snake["id"] != s["id"]:
            other = []
            for part in snake["body"]:
                other.append((part["x"], part["y"]))
            blocked.update(other if len(other) < snake["length"] else other[:-1])



    safe = [0 <= x+dx < b["width"] and 0 <= y+dy < b["height"] and (x+dx,y+dy) not in blocked
            for dx,dy in DELTAS]

    board_size = b["width"] * b["height"]
    space = []
    for (dx, dy), ok in zip(DELTAS, safe):
        if ok:
            reachable = flood_fill((x + dx, y + dy), blocked, b["width"], b["height"])
            space.append(reachable / board_size)
        else:
            space.append(0)

    danger = set()
    for snake in b["snakes"]:
        is_me = snake["id"] == s["id"]
        is_shorter = snake["length"] < s["length"]
        if is_me or is_shorter:
            continue

        hx = snake["head"]["x"]
        hy = snake["head"]["y"]
        for dx, dy in DELTAS:
            danger.add((hx + dx, hy + dy))

    head_risk = []
    for dx, dy in DELTAS:
        next_cell = (x + dx, y + dy)
        head_risk.append(next_cell in danger)

    # All apples, nearest first (Manhattan distance). The nearest one is used below as before.
    foods = sorted(b["food"], key=lambda p:(abs(p["x"]-x)+abs(p["y"]-y), p["x"], p["y"]))
    food = foods[0] if foods else s["head"]

    # The next nearest apples as x/y offsets from the head (|x| + |y| is their Manhattan distance).
    # Missing apples get (0, 0), the same "no apple" value the nearest apple uses.
    more_apples = []
    for f in foods[1:APPLES]:
        more_apples += [(f["x"] - x) / (b["width"] - 1), (f["y"] - y) / (b["height"] - 1)]
    more_apples += [0.0] * (2 * (APPLES - 1) - len(more_apples))

    enemies = sorted((sn for sn in b["snakes"] if sn["id"] != s["id"]),
                     key=lambda sn: (abs(sn["head"]["x"]-x)+abs(sn["head"]["y"]-y), sn["head"]["x"], sn["head"]["y"]))
    near_enemies = []
    for sn in enemies[:ENEMIES]:
        near_enemies += [(sn["head"]["x"] - x) / (b["width"] - 1), (sn["head"]["y"] - y) / (b["height"] - 1),
                         float(np.clip((sn["length"] - s["length"]) / 10, -1, 1))]
    near_enemies += [0.0] * (3 * ENEMIES - len(near_enemies))

    def contested(f):
        mine = abs(f["x"] - x) + abs(f["y"] - y)
        for sn in b["snakes"]:
            if sn["id"] == s["id"]:
                continue
            theirs = abs(f["x"] - sn["head"]["x"]) + abs(f["y"] - sn["head"]["y"])
            if theirs < mine or (theirs == mine and sn["length"] >= s["length"]):
                return True
        return False

    n_enemies = sum(1 for sn in b["snakes"] if sn["id"] != s["id"])
    return np.array([*safe, *space, *head_risk,
                     (food["x"] - x) / (b["width"] - 1), (food["y"] - y) / (b["height"] - 1),
                     s["health"] / 100,
                     float(bool(b["food"]) and contested(food)),
                     s["length"] / board_size,
                     n_enemies / 3,
                     *more_apples,
                     *near_enemies], dtype=np.float32)


# Self-play: PPO freezes a copy of the network after every rollout (2048 moves).
# Each enemy snake is then played by a random recent copy with chance SELF_PLAY, otherwise by A*.
SELF_PLAY = 0.5
POOL_SIZE = 20  # how many recent copies to keep as opponents


def frozen(policy, observe=prepare_observation):
    """Let a frozen copy of our network steer an enemy snake, the same way astar_move does."""
    return lambda board: int(policy.predict(observe(board))[0])


class SoloEnv(gym.Env):
    """Stable Baselines3 requires the game to use the Gymnasium framework.
     Here we wrap the efficient version of Battlesnake, called "HISSS"
     such that it complies with Gymnasium's reset and step methods.

    The agent chooses one of four direction IDs and receives seven observation
    values (todo: this value needs to be adjusted when you change the prepare_observations).
    HISSS applies the game rules; this class just forwards information in the right format.
    """
    action_space = gym.spaces.Discrete(4)
    # todo: update the shape (third parameter) to match whatever you return in prepare_observations
    observation_space = gym.spaces.Box(-1., 1., (OBS_SIZE,), dtype=np.float32)
    def __init__(self, kill_reward=KILL_REWARD, blackout=False):
        self.kill_reward = kill_reward
        self.view_radius = VIEW_RADIUS if blackout else None
        self.observe = prepare_blackout if blackout else prepare_observation
        self.game, self.history, self.steps = None, [], 0
        self.pool = deque(maxlen=POOL_SIZE)  # frozen earlier copies of our network

    def add_to_pool(self, policy):
        self.pool.append(policy)

    def reset(self, *, seed=None, options=None):
        """Start a new episode and return (first observation, extra info)."""
        super().reset(seed=seed)
        self.close()
        # Draw a new HISSS seed for each game from the seeded Gymnasium generator.
        # Only score and apples restart here; steps and history span all episodes.
        self.game = new_multi_game(self.np_random.integers(2**31-1), self.view_radius)
        self.score, self.apples = 0., 0
        # Pick who plays each enemy snake this game; snakes left out of the dict play A*.
        self.enemies = {}
        for p in range(1, NUM_PLAYERS):
            if self.pool and self.np_random.random() < SELF_PLAY:
                self.enemies[p] = frozen(self.pool[self.np_random.integers(len(self.pool))], self.observe)
        return self.observe(board_of(self.game, 0)), {}

    def step(self, action):
        """Apply one move and return (next observation, reward, terminated, truncated, info)."""
        reward, dead, ate = step_vs_astar(self.game, action, self.enemies, self.kill_reward)
        self.steps += 1
        self.score += reward
        self.apples += ate
        turns = self.game.turns_played
        capped = not dead and turns >= TURN_LIMIT
        info = {}
        # Both endings finish an episode. Only death rules out future rewards;
        # at the artificial turn limit DQN can still use the final board's Q-value.
        if dead or capped:
            # step_vs_astar also ends the game when we are the last snake alive: that is a win.
            won = dead and self.game.is_player_alive(0)
            info["episode_stats"] = (self.score, self.apples, turns, int(won))
        # After death, seven zeros keep the expected shape; there is no next decision.
        # todo: update the shape (first parameter) to match whatever you return in prepare_observations
        obs = np.zeros(OBS_SIZE, np.float32) if dead else self.observe(board_of(self.game, 0))
        return obs, reward, dead, capped, info

    def close(self):
        if self.game is not None:
            self.game.close()
            self.game = None

from stable_baselines3.common.callbacks import BaseCallback

class Progress(BaseCallback):
    def __init__(self, total, every=1000):
        super().__init__()
        self.total, self.every = total, every
        self.history = []          # (training_step, score, apples, turns, won)
        self.next_print = every

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode_stats" in info:
                self.history.append((self.num_timesteps, *info["episode_stats"]))
        # num_timesteps grows by n_envs per call, so "% every == 0" would rarely hit
        if self.num_timesteps >= self.next_print:
            self.next_print += self.every
            recent = self.history[-20:]
            if recent:
                m = np.mean(recent, axis=0)
                print(f"{self.num_timesteps}/{self.total} | "
                      f"last {len(recent)}: return {m[1]:.2f}, apples {m[2]:.1f}, "
                      f"turns {m[3]:.1f}, win rate {m[4]:.0%}")
        return True

    def _on_rollout_end(self):
        # PPO has just played a rollout and is about to update the network: freeze a copy
        # now (right after an update, deepcopy fails), so later games can use it as an opponent.
        # The envs run in subprocesses, so each one adds the copy to its own pool.
        self.training_env.env_method("add_to_pool", copy.deepcopy(self.model.policy))



N_ENVS = 8

DEFAULTS = dict(learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, ent_coef=0.01, clip_range=0.2, net_width=128,
                kill_reward=KILL_REWARD)

def train(seed, steps, folder, blackout=False, **overrides):
    import torch
    torch.set_num_threads(1)
    cfg = {**DEFAULTS, **overrides}
    env = make_vec_env(SoloEnv, n_envs=N_ENVS, seed=seed, vec_env_cls=SubprocVecEnv,
                       env_kwargs=dict(kill_reward=cfg["kill_reward"], blackout=blackout))
    options = dict(device="cpu",
                   n_steps=256, batch_size=256,   # rollout = 256 * 8 = 2048
                   learning_rate=cfg["learning_rate"], gamma=cfg["gamma"],
                   gae_lambda=cfg["gae_lambda"], clip_range=cfg["clip_range"],
                   ent_coef=cfg["ent_coef"],
                   policy_kwargs=dict(net_arch=[cfg["net_width"]] * 2))
    model = PPO("MlpPolicy", env, seed=seed, **options)

    progress = Progress(steps)
    try:
        model.learn(total_timesteps=steps, callback=progress)
        folder.mkdir(parents=True, exist_ok=True)
        model.save(folder / "ppo.zip")
        with (folder / "training.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["training_step", "episode_return", "apples", "turns", "won"])
            writer.writerows(progress.history)
        return model, progress.history
    finally:
        env.close()


def visualize(model, history, folder, seed, blackout=False):
    """See how training progressed, then watch what the agent learned.

    1. In training.png each faint dot is a completed game, placed at the training
       step where it ended. The games are split into up to 100 groups (at least
       20 games each) along the run; the line is each group's mean and the band
       holds its middle 50%. Win rate is the share of each group's games where
       our snake was the last one alive.
    2. In greedy.gif we play one game. Now we always choose a move with
       the highest predicted Q-value. There are no random exploration moves or
       weight updates, so this replay can look different from the training games
       and should usually perform better.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import EngFormatter
    data = np.array(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for ax, col, label in zip(axes, [3, 4], ["Turns", "Win rate (%)"]):  # columns in history
        if len(data):
            groups = np.array_split(data, max(1, min(100, len(data) // 20)))  # >= 20 games each
            x = [g[:, 0].mean() for g in groups]
            if label != "Win rate (%)":  # a single win is just 0 or 1, so skip dots and band there
                # Fainter dots the more games there are, so they don't merge into a solid blob.
                ax.scatter(data[:, 0], data[:, col], s=2, lw=0, color="#84b9f3",
                           alpha=float(np.clip(2000 / len(data), 0.03, 0.4)), rasterized=True)
                lo, hi = np.array([np.percentile(g[:, col], [25, 75]) for g in groups]).T
                ax.fill_between(x, lo, hi, color="#257de0", alpha=0.3, lw=0, label="Middle 50% of games")
            scale = 100 if label == "Win rate (%)" else 1
            ax.plot(x, [scale * g[:, col].mean() for g in groups], color="#0f4a96", lw=2, label="Mean")
            ax.set_ylim(bottom=0 if scale == 100 else None)
        ax.set_title(label, loc="left", fontweight="bold")
        ax.set_xlabel("Training steps")
        ax.xaxis.set_major_formatter(EngFormatter(sep=""))
        ax.grid(axis="y", color="#e5e5e5")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    if len(data):
        axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle(f"Training progress over {len(data)} exploratory games (dots are single games)")
    fig.savefig(folder/"training.png", dpi=150)
    plt.close(fig)
    observe = prepare_blackout if blackout else prepare_observation
    def greedy(game):
        action, _ = model.predict(observe(board_of(game, 0)), deterministic=True)
        return int(action)
    replay_multi(greedy, seed+1000000, folder/"greedy.gif", "PPO: greedy replay", VIEW_RADIUS if blackout else None)


def test(model, run, seed, steps, cfg, games=200):
    """Play the same fixed test games against three A* snakes and log the result.

    Every run adds one row to results/tests.csv, with the run index and all
    hyperparameters, so each result is tied to its settings.
    """
    def greedy(game):
        action, _ = model.predict(prepare_observation(board_of(game, 0)), deterministic=True)
        return int(action)

    results = np.array(evaluate_multi(greedy, games))  # rows: won, turns, apples, return
    win_rate, turns, apples = results[:, 0].mean(), results[:, 1].mean(), results[:, 2].mean()
    print(f"Test vs A*: win rate {win_rate:.0%} over {games} games, turns {turns:.1f}, apples {apples:.1f}")

    log = Path("results") / "tests.csv"
    new_file = not log.exists()
    with log.open("a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["run", "seed", "steps", "learning_rate", "gamma", "gae_lambda",
                             "ent_coef", "clip_range", "net_width",
                             "win_rate", "turns", "apples", "kill_reward"])
        writer.writerow([run, seed, steps, cfg["learning_rate"], cfg["gamma"], cfg["gae_lambda"],
                         cfg["ent_coef"], cfg["clip_range"], cfg["net_width"],
                         win_rate, turns, apples, cfg["kill_reward"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=int, required=True)     # index from your spreadsheet
    parser.add_argument("--steps", type=int, default=2048000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=DEFAULTS["learning_rate"])
    parser.add_argument("--gamma", type=float, default=DEFAULTS["gamma"])
    parser.add_argument("--gae_lambda", type=float, default=DEFAULTS["gae_lambda"])
    parser.add_argument("--ent_coef", type=float, default=DEFAULTS["ent_coef"])
    parser.add_argument("--clip_range", type=float, default=DEFAULTS["clip_range"])
    parser.add_argument("--net_width", type=int, default=DEFAULTS["net_width"])
    parser.add_argument("--kill_reward", type=float, default=DEFAULTS["kill_reward"])
    parser.add_argument("--blackout", action="store_true")
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % 2048 or args.seed < 0:
        parser.error("Use a positive multiple of 2048 steps and a nonnegative seed.")

    cfg = dict(learning_rate=args.lr, gamma=args.gamma, gae_lambda=args.gae_lambda,
               ent_coef=args.ent_coef, clip_range=args.clip_range, net_width=args.net_width,
               kill_reward=args.kill_reward)
    folder = Path("results") / f"run{args.run}_seed{args.seed}_steps{args.steps}"
    model, history = train(args.seed, args.steps, folder, args.blackout, **cfg)
    visualize(model, history, folder, args.seed, args.blackout)
    if not args.blackout:
        test(model, args.run, args.seed, args.steps, cfg)