"""Learn which direction to move in solo Battlesnake by playing games in HISSS.

Run: python dqn_train.py --seed 0 --steps 20000
Complete the two marked steps in train(). All other code in this file is supplied.
Deep reinforcement learning is pretty easy to do,
once you figured out the state representation and the rewards.
"""
import argparse
import csv
from math import ceil
from pathlib import Path
import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN
from hisss_tools import DELTAS, TURN_LIMIT, new_game, board, advance, replay, TURN_LIMIT
from multi_tools import new_multi_game, board_of, step_vs_astar, replay_multi, evaluate_multi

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

    food = min(b["food"], key=lambda p:(abs(p["x"]-x)+abs(p["y"]-y), p["x"], p["y"]),
               default=s["head"])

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
                     n_enemies / 3], dtype=np.float32)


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
    observation_space = gym.spaces.Box(-1., 1., (18,), dtype=np.float32)
    def __init__(self):
        self.game, self.history, self.steps = None, [], 0

    def reset(self, *, seed=None, options=None):
        """Start a new episode and return (first observation, extra info)."""
        super().reset(seed=seed)
        self.close()
        # Draw a new HISSS seed for each game from the seeded Gymnasium generator.
        # Only score and apples restart here; steps and history span all episodes.
        self.game = new_multi_game(self.np_random.integers(2**31-1))
        self.score, self.apples = 0., 0
        return prepare_observation(board_of(self.game, 0)), {}

    def step(self, action):
        """Apply one move and return (next observation, reward, terminated, truncated, info)."""
        reward, dead, ate = step_vs_astar(self.game, action)
        self.steps += 1
        self.score += reward
        self.apples += ate
        turns = self.game.turns_played
        capped = not dead and turns >= TURN_LIMIT
        # Both endings finish an episode. Only death rules out future rewards;
        # at the artificial turn limit DQN can still use the final board's Q-value.
        if dead or capped:
            # step_vs_astar also ends the game when we are the last snake alive: that is a win.
            won = dead and self.game.is_player_alive(0)
            self.history.append((self.steps, self.score, self.apples, turns, int(won)))
        # After death, seven zeros keep the expected shape; there is no next decision.
        # todo: update the shape (first parameter) to match whatever you return in prepare_observations
        obs = np.zeros(18, np.float32) if dead else prepare_observation(board_of(self.game, 0))
        return obs, reward, dead, capped, {}

    def close(self):
        if self.game is not None:
            self.game.close()
            self.game = None

from stable_baselines3.common.callbacks import BaseCallback

class Progress(BaseCallback):
    def __init__(self, env, total, every=1000):
        super().__init__()
        self.env, self.total, self.every = env, total, every

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            recent = self.env.history[-20:]
            if recent:
                m = np.mean(recent, axis=0)
                print(f"{self.num_timesteps}/{self.total} | eps {self.model.exploration_rate:.2f} | "
                      f"last {len(recent)}: return {m[1]:.2f}, apples {m[2]:.1f}, turns {m[3]:.1f}, "
                      f"win rate {m[4]:.0%}")
        return True

def train(seed, steps, folder):
    """Train one network and return (trained model, history of completed episodes).

    seed selects the random run. steps counts moves across games, not games or
    network updates. folder is where we save the policy and the episode log.

    1. Create one DQN agent. Its MlpPolicy is a feed-forward network: seven
       observations go in and four Q-values come out, one per direction.
    2. Let that same agent play and learn in blocks of up to 1,000 moves.
       Splitting the run into blocks lets us print progress while it trains.
       SB3 stores transitions in a replay buffer, samples earlier experience
       and updates the network. We do not need to write those updates ourselves.
    """
    import torch
    torch.set_num_threads(1)
    env = SoloEnv()
    options = dict(device="cpu", learning_rate=5e-4, buffer_size=100_000, learning_starts=1000,
                   batch_size=64, gamma=0.99, train_freq=4, target_update_interval=500,
                   exploration_fraction=0.3, exploration_initial_eps=1.0, exploration_final_eps=0.05,
                   policy_kwargs=dict(net_arch=[64, 64]))
    model = DQN("MlpPolicy", env, seed=seed, **options)
    try:
        model.learn(total_timesteps=steps, callback=Progress(env, steps))
        folder.mkdir(parents=True, exist_ok=True)
        model.save(folder / "dqn.zip")
        with (folder / "training.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["training_step", "episode_return", "apples", "turns", "won"])
            writer.writerows(env.history)
        evaluate(model, folder)
        return model, env.history
    finally:
        env.close()


def evaluate(model, folder, games=200):
    """Test the trained agent without any random moves and report its real win rate.

    Training games include exploration, so they understate how good the agent is.
    Here it always picks its best move. Results are saved to evaluation.csv.
    """
    def greedy(game):
        action, _ = model.predict(prepare_observation(board_of(game, 0)), deterministic=True)
        return int(action)
    results = evaluate_multi(greedy, games)
    with (folder / "evaluation.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["won", "turns", "apples", "episode_return"])
        writer.writerows(results)
    win_rate, turns = np.mean(results, axis=0)[:2]
    margin = 1.96 * np.sqrt(win_rate * (1 - win_rate) / games)   # 95% confidence interval
    print(f"Greedy test over {games} games: win rate {win_rate:.1%} ± {margin:.1%}, "
          f"mean turns {turns:.0f}")


def visualize(model, history, folder, seed):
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
    def greedy(game):
        action, _ = model.predict(prepare_observation(board_of(game, 0)), deterministic=True)
        return int(action)
    replay_multi(greedy, seed+1000000, folder/"greedy.gif", "DQN: greedy replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % 4 or args.seed < 0:
        parser.error("Use a positive multiple of four steps and a nonnegative seed.")
    # Change --seed to repeat the experiment; each seed and budget gets its own folder.
    folder = Path("results")/f"dqn_seed{args.seed}_steps{args.steps}"
    model, history = train(args.seed, args.steps, folder)
    visualize(model, history, folder, args.seed)