"""4-snake HISSS game: player 0 is the learner, players 1..3 play A*."""
from contextlib import closing
import json
import numpy as np
import hisss
from simulation_tools.hisss_tools import TURN_LIMIT, seed_native, DELTAS
from baseline_agents.astar_agent import astar_move

NUM_PLAYERS = 4
WIN_REWARD = 10.0
KILL_REWARD = 5.0   # bonus for each enemy snake that dies by running into us


def new_multi_game(seed, view_radius=None):
    seed_native(seed)
    if view_radius is None:
        blackout = {}
    else:
        blackout = dict(
            view_radius = view_radius, ec=hisss.game.encoding.BestRestrictedEncodingConfig()
        )
    return hisss.BattleSnakeGame(hisss.BattleSnakeConfig(
        w=11, h=11, num_players=NUM_PLAYERS, min_food=1, food_spawn_chance=15,
        all_actions_legal=True, **blackout))


def board_of(game, player):
    """Battlesnake JSON from one player's point of view. Only call for alive players."""
    return json.loads(hisss.to_battlesnake_json(game, player=player))


def step_vs_astar(game, action, enemies=None, kill_reward=KILL_REWARD):
    """Advance one turn. Returns (reward, terminated, ate) for player 0.

    Player 0 must be alive when this is called (the env ends the episode on death).
    enemies maps a player number to a function board -> move; players without one play A*.
    """
    old_len = game.player_lengths()[0]

    # Pick a move for every snake that is still alive.
    # For each enemy we also remember which cell it is about to move into,
    # so after the move we can check whether it ran into us.
    actions = []
    enemy_next_cell = {}
    for p in game.players_at_turn():        # sorted; this is the order step() expects
        if p == 0:
            actions.append(int(action))
        else:
            enemy_move = (enemies or {}).get(p, astar_move)(board_of(game, p))
            actions.append(enemy_move)
            head_x, head_y = game.player_pos(p)[0]
            dx, dy = DELTAS[enemy_move]
            enemy_next_cell[p] = (int(head_x) + dx, int(head_y) + dy)
    _, done, _ = game.step(tuple(actions))

    if not game.is_player_alive(0):         # includes head-to-head double kills
        return -10.0, True, 0
    ate = int(game.player_lengths()[0] > old_len)

    # Count our kills: an enemy that died this turn after moving into a cell
    # that belongs to our snake. Either it hit our body, or it lost a
    # head-to-head against us. Enemies dying in other ways do not count.
    our_cells = set()
    for x, y in game.player_pos(0):
        our_cells.add((int(x), int(y)))
    kills = 0
    for p, cell in enemy_next_cell.items():
        if not game.is_player_alive(p) and cell in our_cells:
            kills += 1

    reward = kill_reward * kills
    if done:                                # we are alive and everyone else is dead
        return reward + WIN_REWARD, True, ate
    if ate:
        reward += 1.0
    else:
        reward -= 0.01                      # small cost for every turn without an apple
    return reward, False, ate


def evaluate_multi(policy, games=200, first_seed=10_000_000):
    """Play test games and return one (won, turns, apples, return) row per game.

    policy(game) -> action for player 0. The games always use the same seeds,
    so every trained agent (any seed, DQN or PPO) is tested on the exact same games.
    """
    results = []
    for i in range(games):
        with closing(new_multi_game(first_seed + i)) as game:
            apples, total, won = 0, 0., 0
            while game.turns_played < TURN_LIMIT:
                reward, terminated, ate = step_vs_astar(game, policy(game))
                apples += ate
                total += reward
                if terminated:              # we died, or we are the last snake alive
                    won = int(game.is_player_alive(0))
                    break
            results.append((won, game.turns_played, apples, total))
    return results


def replay_multi(policy, seed, gif, title, view_radius=None):
    """Like hisss_tools.replay, but draws all snakes. policy(game) -> action for player 0."""
    from PIL import Image, ImageDraw
    colors = ["#358e9d", "#e07a5f", "#81b29a", "#b185db"]
    frames, apples, total = [], 0, 0.
    real_rng = np.random.default_rng(seed)
    with closing(new_multi_game(seed, view_radius)) as game:
        for turn in range(TURN_LIMIT + 1):
            live = game.is_player_alive(0)
            im = Image.new("RGB", (464, 500), "#edf2f7")
            draw = ImageDraw.Draw(im)
            draw.text((12, 10), title, fill="#15243b")
            tile = lambda x, y: (12 + 40*x, 30 + 40*(10-y), 50 + 40*x, 68 + 40*(10-y))
            for x in range(11):
                for y in range(11):
                    draw.rectangle(tile(x, y), fill="#15243b")
            for fx, fy in game.food_pos():
                a, b, c, d = tile(int(fx), int(fy))
                draw.ellipse((a+8, b+8, c-8, d-8), fill="#ff6375")
            for p in game.players_alive():
                body = game.player_pos(p)           # head first
                for x, y in body:
                    draw.rectangle(tile(x, y), fill=colors[p])
                draw.rectangle(tile(*body[0]), fill="#ffe193")
            draw.text((12, 480), f"Turn {turn} | Apples {apples} | Return {total:.2f}" +
                      (" | eliminated" if not live else " | won" if game.is_terminal() else ""),
                      fill="#15243b")
            frames.append(im)
            if not live or turn == TURN_LIMIT or game.is_terminal():
                break
            action = policy(game)
            seed_native(real_rng.integers(2**31 - 1))
            reward, terminated, ate = step_vs_astar(game, action)
            apples += ate
            total += reward
    gif.parent.mkdir(exist_ok=True, parents=True)
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=110, loop=0)
    print(f"Replay: {turn} turns, {apples} apples, return {total:.2f} -> {gif}")