"""
Tournament of the snakes

Runs candidates head-to-head against the baseline using HISS.

No Battlesnake servers or CLI process are required. HISS runs the four-player
game in-process, while the existing MCTS model selects every move.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import hisss
from hisss.cpp.lib import CPP_LIB

from montecarlo.algorithm import get_best_move

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs"
GAME_DIR = ROOT / "tournament_games"
CANDIDATE_WINNER_PATH = CONFIG_DIR / "candidate_winner.json"

SNAKE_NAMES = ["Baseline1", "Baseline2", "Baseline3", "Candidate"]

SCREEN_GAMES = 10
FINAL_GAMES = 100
SCREEN_KEEP = 3
CANDIDATE_COUNT = 30

SIMULATION_RANGE = (50, 180)
DEPTH_RANGE = (10, 25)
EXPLORATION_RANGE = (0.4, 2.5)
P95_LIMIT_MS = 350.0 # hvis den gennerelle responstid for 95% af træk er over dette, så er kandidaten for langsom.
ABSOLUTE_LIMIT_MS = 450.0 # hvis bare et move tager længere tid end dette, så er kandidaten for langsom.
RANDOM_SEED = None  # Set an integer to make candidate generation repeatable.
ACTION_TO_HISS = {
    "up": hisss.UP,
    "right": hisss.RIGHT,
    "down": hisss.DOWN,
    "left": hisss.LEFT,
}


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
        f.write("\n")


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return float("inf")
    values = sorted(values)
    index = max(0, min(len(values) - 1, math.ceil(fraction * len(values)) - 1))
    return values[index]


def game_position(name: str, game: dict[str, Any]) -> float:
    if game["draw"]:
        return 2.5
    if game["winner"] == name:
        return 1.0
    snake_stats = game["snakes"]
    if name not in snake_stats:
        return 4.0
    return 1.0 + sum(
        1
        for other_name, other_stats in snake_stats.items()
        if other_name != name
        and other_stats.get("turn", 0) > snake_stats[name].get("turn", 0)
    )


def evaluate(candidate_id: str, candidate_config: dict[str, Any],
             baselines: list[dict[str, Any]], number_of_games: int) -> dict[str, Any]:
    candidate_times: list[float] = []
    candidate_positions: list[float] = []
    candidate_wins = 0

    for game_index in range(number_of_games):
        game_seed = (
            RANDOM_SEED + game_index
            if RANDOM_SEED is not None
            else game_index + 1
        )
        CPP_LIB.lib.set_seed(game_seed)
        game = hisss.BattleSnakeGame(hisss.standard_config())

        try:
            while not game.is_terminal():
                actions = []
                for player in game.players_at_turn():
                    game_state = json.loads(hisss.to_battlesnake_json(game, player))
                    config = (
                        candidate_config
                        if player == 3
                        else baselines[0]["config"]
                    )
                    start = time.perf_counter()
                    move = get_best_move(game_state, config)
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    if player == 3:
                        candidate_times.append(elapsed_ms)
                    action = ACTION_TO_HISS[move]
                    legal_actions = game.available_actions(player)
                    if action not in legal_actions:
                        action = legal_actions[0]
                    actions.append(action)

                game.step(tuple(actions))

                if not game.is_player_alive(3):
                    candidate_positions.append(4.0)
                    break

            if game.is_terminal() and game.is_player_alive(3):
                candidate_positions.append(1.0)
                candidate_wins += 1

            alive = game.players_alive()
            winner = SNAKE_NAMES[alive[0]] if len(alive) == 1 else None
            output_path = GAME_DIR / (
                f"{candidate_id}_{number_of_games}_{game_index + 1:03d}.json"
            )
            write_json(output_path, {
                "winner": winner,
                "turn": game.turns_played,
                "candidate_alive": game.is_player_alive(3),
            })
        finally:
            game.close()

        if (game_index + 1) % 4 == 0:
            print(
                f"  {candidate_id}: {game_index + 1}/{number_of_games} games; "
                f"candidate wins={candidate_wins}",
                flush=True,
            )

    played = len(candidate_positions)
    p95 = percentile(candidate_times, 0.95)
    max_ms = max(candidate_times, default=float("inf"))
    return {
        "id": candidate_id,
        "config": candidate_config,
        "games": played,
        "wins": candidate_wins,
        "win_rate": candidate_wins / max(1, played),
        "average_position": statistics.mean(candidate_positions) if candidate_positions else 0,
        "response_p95_ms": p95,
        "response_max_ms": max_ms,
        "too_slow": p95 > P95_LIMIT_MS or max_ms > ABSOLUTE_LIMIT_MS,
    }


def rank_key(result: dict[str, Any]) -> tuple[float, float]:
    return (
        0.0 if result["too_slow"] else 1.0,
        result["win_rate"],
    )


def mutate(parent: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    return {
        "simulations": max(SIMULATION_RANGE[0], min(SIMULATION_RANGE[1],
            round(parent.get("simulations", 100) * rng.uniform(0.75, 1.30)))),

        "max_depth": max(DEPTH_RANGE[0], min(DEPTH_RANGE[1],
            round(parent.get("max_depth", 15) * rng.uniform(0.75, 1.30)))),
        "exploration_constant": round(
            max(0.4, min(2.5, parent.get("exploration_constant", 1.414) + rng.gauss(0, 0.25))),
            3,
        ),
        "time_limit_ms": 300,
    }


def generate_candidates(baseline: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    result = []
    for i in range(CANDIDATE_COUNT):
        if i % 7 == 6:
            config = {
                "simulations": rng.randint(*SIMULATION_RANGE),
                "max_depth": rng.randint(*DEPTH_RANGE),
                "exploration_constant": round(rng.uniform(0.4, 2.5), 3),
                "time_limit_ms": 300,
            }
        else:
            config = mutate(baseline["config"], rng)
        result.append({
            "id": f"candidate_{time.strftime('%Y%m%d_%H%M%S')}_{i + 1:02d}",
            "config": config,
        })
    return result


def main() -> int:
    rng = random.Random(RANDOM_SEED)
    GAME_DIR.mkdir(parents=True, exist_ok=True)

    baseline_path = CONFIG_DIR / "baseline.json"
    if not baseline_path.exists():
        raise FileNotFoundError(f"Missing baseline config: {baseline_path}")
    baseline = {
        "id": "baseline",
        "config": read_json(baseline_path),
    }
    baselines = [
        {"id": f"baseline_{i}", "config": baseline["config"]}
        for i in range(1, 4)
    ]

    print("Tournament setup: HISS 4-player simulation; three baseline snakes and one candidate.")
    print("\nStages: 30 candidates x 10 games, top 3 x 100 games.")
    print("Up to 600 games per generation. Each candidate is tested against three baselines.\n")

    candidates = generate_candidates(baseline, rng)
    stage_one = []

    for i, candidate in enumerate(candidates, 1):
        print(f"\n[SCREEN {i}/{CANDIDATE_COUNT}] {candidate['id']} -> {candidate['config']}")
        result = evaluate(candidate["id"], candidate["config"], baselines, SCREEN_GAMES)
        stage_one.append(result)
        print(
            f"  {result['wins']} wins | win rate {result['win_rate']:.1%} | "
            f"avg position {result['average_position']:.2f} | "
            f"p95 {result['response_p95_ms']:.1f} ms | max {result['response_max_ms']:.1f} ms"
        )

    stage_one.sort(key=rank_key, reverse=True)
    finalists = [r for r in stage_one if not r["too_slow"]][:SCREEN_KEEP]
    if not finalists:
        print("\nNo candidate passed the response-time limits. No winner saved.")
        return 0

    print(f"\n[FINAL] Replaying top {len(finalists)} candidates for {FINAL_GAMES} games each.")
    final_results = []
    for previous in finalists:
        result = evaluate(previous["id"], previous["config"], baselines, FINAL_GAMES)
        final_results.append(result)

    final_results.sort(key=rank_key, reverse=True)
    best = final_results[0]

    print("\nFinal results:")
    for result in final_results:
        print(
            f"  {result['id']}: wins={result['wins']}, "
            f"win rate={result['win_rate']:.1%}, "
            f"avg position={result['average_position']:.2f}, "
            f"p95={result['response_p95_ms']:.1f} ms, "
            f"max={result['response_max_ms']:.1f} ms"
        )

    if best["too_slow"]:
        print("Best candidate exceeded the response-time limits. No winner saved.")
        return 0

    winner = dict(best["config"])
    winner["metrics"] = {
        "id": best["id"],
        "games": best["games"],
        "wins": best["wins"],
        "win_rate": best["win_rate"],
        "average_position": best["average_position"],
        "response_p95_ms": best["response_p95_ms"],
        "response_max_ms": best["response_max_ms"],
    }
    write_json(CANDIDATE_WINNER_PATH, winner)

    print(
        f"\nSaved winner {best['id']}: "
        f"{best['win_rate']:.1%} win rate, "
        f"{best['average_position']:.2f} average position."
    )
    print(f"Config: {CANDIDATE_WINNER_PATH}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nTournament interrupted. Baseline files were not modified.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nTOURNAMENT ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
