"""
TOURNAMENT OF THE SNAKES

Run THIS FILE FOR BATTLE ROYALE

Requires four running servers:
  8000 -> BATTLESNAKE_CONFIG=configs/champion_a.json
  8001 -> BATTLESNAKE_CONFIG=configs/champion_b.json
  8002 -> BATTLESNAKE_CONFIG=configs/champion_c.json
  8003 -> BATTLESNAKE_CONFIG=configs/candidate.json

Each server must have its own BATTLESNAKE_METRICS path:
  metrics_1.jsonl, metrics_2.jsonl, metrics_3.jsonl, metrics_4.jsonl

main.py must reload its config on every move and write elapsed_ms metrics.
The runner rotates competitors through all four slots for every four-game block.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs"
CANDIDATE_DIR = CONFIG_DIR / "evolution_candidates"
GAME_DIR = ROOT / "tournament_games" 
LEADERBOARD_PATH = ROOT / "leaderboard.json"

PORTS = [8000, 8001, 8002, 8003]
URLS = [f"http://localhost:{p}" for p in PORTS]
SNAKE_NAMES = ["Snake1", "Snake2", "Snake3", "Snake4"]
SLOT_CONFIG_PATHS = [
    CONFIG_DIR / "champion_a.json",
    CONFIG_DIR / "champion_b.json",
    CONFIG_DIR / "champion_c.json",
    CONFIG_DIR / "candidate.json",
]
METRICS_PATHS = [ROOT / f"metrics_{i}.jsonl" for i in range(1, 5)]

SCREEN_GAMES = 20 # 20-game increments are balanced across four slots.
SHORTLIST_GAMES = 52 
FINAL_GAMES = 100
SCREEN_KEEP = 5
SHORTLIST_KEEP = 3

SIMULATION_RANGE = (50, 180)
DEPTH_RANGE = (10, 25)
EXPLORATION_RANGE = (0.4, 2.5)
P95_LIMIT_MS = 500.0 # hvis den gennerelle responstid for 95% af træk er over dette, så er kandidaten for langsom.
ABSOLUTE_LIMIT_MS = 600.0 # hvis bare et move tager længere tid end dette, så er kandidaten for langsom.
CLI_TIMEOUT_MS = 5000 # hvor lang tid skal CLI'en vente på et svar fra serverne, før den fejler. har intet med en enkelt slange at gøre
CLI_PROCESS_TIMEOUT_SECONDS = 90
RANDOM_SEED = None  # Set an integer to make candidate generation repeatable.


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


def clear_metrics() -> None:
    for path in METRICS_PATHS:
        path.write_text("", encoding="utf-8")


def read_metrics() -> list[list[float]]:
    output = []
    for path in METRICS_PATHS:
        values = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    value = float(json.loads(line)["elapsed_ms"])
                    if math.isfinite(value) and value >= 0:
                        values.append(value)
                except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                    pass
        output.append(values)
    return output


def parse_game(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise RuntimeError(f"Battlesnake output file missing: {path}")

    last_snakes: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {}

    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            try:
                item = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(item, dict):
                continue

            state = item.get("state", item)
            if not isinstance(state, dict):
                state = {}
            board = state.get("board", {})
            turn = state.get("turn", item.get("turn", 0))
            snakes = board.get("snakes", []) if isinstance(board, dict) else []

            for snake in snakes if isinstance(snakes, list) else []:
                if isinstance(snake, dict) and snake.get("name"):
                    last_snakes[snake["name"]] = {
                        "turn": int(turn or 0),
                        "length": len(snake.get("body", []) or []),
                    }

            if any(k in item for k in ("winner", "winnerName", "isDraw", "draw")):
                summary = item

    winner = summary.get("winner")
    if isinstance(winner, dict):
        winner = winner.get("name")
    winner = winner or summary.get("winnerName")
    return {
        "winner": winner,
        "draw": bool(summary.get("isDraw", summary.get("draw", False))),
        "snakes": last_snakes,
    }


def game_points(name: str, game: dict[str, Any]) -> float:
    if game["draw"]:
        points = 1.0
    elif game["winner"] == name:
        points = 3.0
    else:
        points = 0.0
    stats = game["snakes"].get(name, {})
    points += min(int(stats.get("turn", 0)), 1000) / 10000.0
    points += min(int(stats.get("length", 0)), 100) / 10000.0
    return points


def evaluate(candidate_id: str, candidate_config: dict[str, Any],
             champions: list[dict[str, Any]], number_of_games: int) -> dict[str, Any]:
    competitors = champions + [{"id": candidate_id, "config": candidate_config}]
    original_files = [p.read_bytes() if p.exists() else None for p in SLOT_CONFIG_PATHS]
    scores = {c["id"]: 0.0 for c in competitors}
    wins = {c["id"]: 0 for c in competitors}
    candidate_times: list[float] = []
    candidate_game_turns: list[int] = []
    draws = 0

    try:
        for game_index in range(number_of_games):
            # slot_to_competitor: rotate every competitor through every server.
            rotation = [(game_index + slot) % 4 for slot in range(4)]
            for slot, competitor_index in enumerate(rotation):
                write_json(
                    SLOT_CONFIG_PATHS[slot],
                    competitors[competitor_index]["config"],
                )

            clear_metrics()
            output_path = GAME_DIR / f"{candidate_id}_{number_of_games}_{game_index + 1:03d}.json"
            if output_path.exists():
                output_path.unlink()

            command = ["battlesnake", "play"]
            for name, url in zip(SNAKE_NAMES, URLS):
                command.extend(["--name", name, "--url", url])
            command += ["--timeout", str(CLI_TIMEOUT_MS), "--output", str(output_path)]

            try:
                proc = subprocess.run(
                    command, cwd=ROOT, capture_output=True, text=True,
                    timeout=CLI_PROCESS_TIMEOUT_SECONDS, check=False,
                )
            except subprocess.TimeoutExpired:
                print(f"  Game {game_index + 1}: CLI timed out; stopping this candidate.")
                candidate_times.append(ABSOLUTE_LIMIT_MS + 1)
                break

            if proc.returncode != 0:
                raise RuntimeError(
                    "Battlesnake CLI failed (check that the CLI is installed and all "
                    f"four servers are running).\n{proc.stderr[-2500:]}"
                )

            game = parse_game(output_path)
            if game["draw"]:
                draws += 1
            for slot, competitor_index in enumerate(rotation):
                competitor_id = competitors[competitor_index]["id"]
                snake_name = SNAKE_NAMES[slot]
                scores[competitor_id] += game_points(snake_name, game)
                if game["winner"] == snake_name:
                    wins[competitor_id] += 1

            candidate_slot = rotation.index(3)
            metrics = read_metrics()
            candidate_times.extend(metrics[candidate_slot])
            candidate_game_turns.append(
                max((v["turn"] for v in game["snakes"].values()), default=0)
            )

            if (game_index + 1) % 4 == 0:
                print(
                    f"  {candidate_id}: {game_index + 1}/{number_of_games} games; "
                    f"candidate wins={wins[candidate_id]}",
                    flush=True,
                )
    finally:
        # Restore the live config files even if the match or CLI fails.
        for path, content in zip(SLOT_CONFIG_PATHS, original_files):
            if content is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(content)

    played = min(number_of_games, len(candidate_game_turns))
    p95 = percentile(candidate_times, 0.95)
    max_ms = max(candidate_times, default=float("inf"))
    return {
        "id": candidate_id,
        "config": candidate_config,
        "games": played,
        "wins": wins[candidate_id],
        "draws": draws,
        "score": scores[candidate_id],
        "average_score": scores[candidate_id] / max(1, played),
        "all_scores": scores,
        "all_wins": wins,
        "average_turns": statistics.mean(candidate_game_turns) if candidate_game_turns else 0,
        "response_p95_ms": p95,
        "response_max_ms": max_ms,
        "too_slow": p95 > P95_LIMIT_MS or max_ms > ABSOLUTE_LIMIT_MS,
    }


def rank_key(result: dict[str, Any]) -> tuple[float, float, int, float]:
    return (
        0.0 if result["too_slow"] else 1.0,
        result["average_score"],
        result["wins"],
        result["average_turns"],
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
        "time_limit_ms": 200,
    }


def generate_candidates(champions: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    parents = [c["config"] for c in champions]
    result = []
    for i in range(20):
        if i % 7 == 6:
            config = {
                "simulations": rng.randint(*SIMULATION_RANGE),
                "max_depth": rng.randint(*DEPTH_RANGE),
                "exploration_constant": round(rng.uniform(0.4, 2.5), 3),
                "time_limit_ms": 200,
            }
        else:
            config = mutate(rng.choice(parents), rng)
        result.append({
            "id": f"candidate_{time.strftime('%Y%m%d_%H%M%S')}_{i + 1:02d}",
            "config": config,
        })
    return result


def main() -> int:
    rng = random.Random(RANDOM_SEED)
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    GAME_DIR.mkdir(parents=True, exist_ok=True)

    specs = [
        ("champion_a", CONFIG_DIR / "champion_a.json"),
        ("champion_b", CONFIG_DIR / "champion_b.json"),
        ("champion_c", CONFIG_DIR / "champion_c.json"),
    ]
    champions = []
    for cid, path in specs:
        if not path.exists():
            raise FileNotFoundError(f"Missing config: {path}")
        champions.append({"id": cid, "path": path, "config": read_json(path)})

    print("Tournament setup:")
    for i, (port, config_path, metrics_path) in enumerate(
        zip(PORTS, SLOT_CONFIG_PATHS, METRICS_PATHS), 1
    ):
        print(f"  Slot {i}: port {port}, config={config_path.name}, metrics={metrics_path.name}")
    print("\nStages: 20 candidates x 20 games, top 5 x 52 games, top 3 x 100 games.")
    print("Up to 660 games per generation. Configs rotate through all four slots.\n")

    candidates = generate_candidates(champions, rng)
    stage_one = []

    for i, candidate in enumerate(candidates, 1):
        print(f"\n[SCREEN {i}/20] {candidate['id']} -> {candidate['config']}")
        result = evaluate(candidate["id"], candidate["config"], champions, SCREEN_GAMES)
        candidate_path = CANDIDATE_DIR / f"{candidate['id']}.json"
        write_json(candidate_path, candidate["config"])
        result["config_path"] = candidate_path
        stage_one.append(result)
        print(
            f"  {result['wins']} wins | avg score {result['average_score']:.4f} | "
            f"p95 {result['response_p95_ms']:.1f} ms | max {result['response_max_ms']:.1f} ms"
        )

    stage_one.sort(key=rank_key, reverse=True)
    shortlist = [r for r in stage_one if not r["too_slow"]][:SCREEN_KEEP]
    if not shortlist:
        print("\nNo candidate passed the response-time limits. Incumbents unchanged.")
        return 0

    print(f"\n[STAGE 2] Replaying top {len(shortlist)} candidates for {SHORTLIST_GAMES} games each.")
    stage_two = []
    for previous in shortlist:
        config = read_json(previous["config_path"])
        result = evaluate(previous["id"], config, champions, SHORTLIST_GAMES)
        result["config_path"] = previous["config_path"]
        stage_two.append(result)

    stage_two.sort(key=rank_key, reverse=True)
    finalists = [r for r in stage_two if not r["too_slow"]][:SHORTLIST_KEEP]
    if not finalists:
        print("\nNo candidate passed stage 2. Incumbents unchanged.")
        return 0

    print(f"\n[FINAL] Replaying top {len(finalists)} candidates for {FINAL_GAMES} games each.")
    final_results = []
    for previous in finalists:
        config = read_json(previous["config_path"])
        result = evaluate(previous["id"], config, champions, FINAL_GAMES)
        result["config_path"] = previous["config_path"]
        final_results.append(result)

    final_results.sort(key=rank_key, reverse=True)
    best = final_results[0]

    print("\nFinal results:")
    for result in final_results:
        print(
            f"  {result['id']}: wins={result['wins']}, "
            f"avg score={result['average_score']:.4f}, "
            f"p95={result['response_p95_ms']:.1f} ms, "
            f"max={result['response_max_ms']:.1f} ms"
        )

    weakest = min(champions, key=lambda c: best["all_scores"].get(c["id"], 0.0))
    candidate_score = best["all_scores"].get(best["id"], 0.0)
    weakest_score = best["all_scores"].get(weakest["id"], 0.0)

    print(
        f"\nBest candidate score: {candidate_score:.4f}; "
        f"weakest incumbent ({weakest['id']}) score: {weakest_score:.4f}"
    )

    if best["too_slow"]:
        print("Best candidate exceeded the response-time limits. No promotion.")
        return 0

    if candidate_score <= weakest_score:
        print("No candidate beat the weakest incumbent. Champion roster unchanged.")
        return 0

    # Preserve the old champion config as a backup and promote the winner.
    backup_path = CONFIG_DIR / f"{weakest['id']}_before_promotion.json"
    write_json(backup_path, weakest["config"])
    write_json(weakest["path"], best["config"])
    promoted_path = CONFIG_DIR / f"{best['id']}_promoted.json"
    write_json(promoted_path, best["config"])

    weakest["config"] = best["config"]
    weakest["id"] = best["id"]

    write_json(LEADERBOARD_PATH, {
        "champions": [
            {
                "id": c["id"],
                "config": str(c["path"].relative_to(ROOT)),
                "score": best["all_scores"].get(c["id"], 0.0),
            }
            for c in champions
        ]
    })

    print(f"\nPROMOTED {best['id']} into {weakest['path'].name}.")
    print(f"Backup of displaced champion: {backup_path}")
    print(f"Winning config copy: {promoted_path}")
    print("\nRestart is not required: the servers reload their config on every move.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nTournament interrupted. Existing champion files restored after the current match.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nTOURNAMENT ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
