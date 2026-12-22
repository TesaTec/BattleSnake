"""Blackout copy of multi_tools.py: 15x15 board, each snake only sees 5 cells around its head."""
from contextlib import closing
import json
import numpy as np
import hisss
from simulation_tools.hisss_tools import TURN_LIMIT, seed_native
from baseline_agents.astar_agent import astar_move

NUM_PLAYERS = 4
WIN_REWARD = 1.0


def new_multi_game(seed):
    seed_native(seed)
    return hisss.BattleSnakeGame(hisss.BattleSnakeConfig(
        w=15, h=15, num_players=NUM_PLAYERS, min_food=1, food_spawn_chance=15,
        all_actions_legal=True, view_radius=5,
        ec=hisss.game.encoding.BestRestrictedEncodingConfig()))


def board_of(game, player):
    """Battlesnake JSON from one player's point of view. Only call for alive players."""
    return json.loads(hisss.to_battlesnake_json(game, player=player))


def step_vs_astar(game, action):
    """Advance one turn. Returns (reward, terminated, ate) for player 0.

    Player 0 must be alive when this is called (the env ends the episode on death).
    """
    old_len = game.player_lengths()[0]
    actions = []
    for p in game.players_at_turn():        # sorted; this is the order step() expects
        actions.append(int(action) if p == 0 else astar_move(board_of(game, p)))
    _, done, _ = game.step(tuple(actions))

    if not game.is_player_alive(0):         # includes head-to-head double kills
        return -1.0, True, 0
    ate = int(game.player_lengths()[0] > old_len)
    if done:                                # we are alive and everyone else is dead
        return WIN_REWARD, True, ate
    return (1.0 if ate else -0.01), False, ate


def replay_multi(policy, seed, gif, title):
    """Like hisss_tools.replay, but draws all snakes. policy(game) -> action for player 0."""
    from PIL import Image, ImageDraw
    colors = ["#358e9d", "#e07a5f", "#81b29a", "#b185db"]
    frames, apples, total = [], 0, 0.
    real_rng = np.random.default_rng(seed)
    with closing(new_multi_game(seed)) as game:
        for turn in range(TURN_LIMIT + 1):
            live = game.is_player_alive(0)
            im = Image.new("RGB", (624, 660), "#edf2f7")
            draw = ImageDraw.Draw(im)
            draw.text((12, 10), title, fill="#15243b")
            tile = lambda x, y: (12 + 40*x, 30 + 40*(14-y), 50 + 40*x, 68 + 40*(14-y))
            for x in range(15):
                for y in range(15):
                    draw.rectangle(tile(x, y), fill="#15243b")
            for fx, fy in game.food_pos():
                a, b, c, d = tile(int(fx), int(fy))
                draw.ellipse((a+8, b+8, c-8, d-8), fill="#ff6375")
            for p in game.players_alive():
                body = game.player_pos(p)           # head first
                for x, y in body:
                    draw.rectangle(tile(x, y), fill=colors[p])
                draw.rectangle(tile(*body[0]), fill="#ffe193")
            draw.text((12, 640), f"Turn {turn} | Apples {apples} | Return {total:.2f}" +
                      ("" if live else " | eliminated"), fill="#15243b")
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