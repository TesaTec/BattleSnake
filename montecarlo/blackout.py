"""Blackout (fog of war) support for the original MCTS in algorithm.py.

algorithm.get_best_move is used unchanged. This module keeps what the snake
has seen between turns, builds full-board guesses from it, runs get_best_move
on each guess and takes a majority vote.
"""
import random
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import Optional

from game.state import create_state
from game.movement import DIRECTIONS, get_legal_moves

from .algorithm import get_best_move, get_snake


@dataclass
class BlackoutConfig:
    view_distance: int = 5
    view_metric: str = "chebyshev"   # or "manhattan"; verify against the engine
    samples: int = 4                 # guessed boards per move (majority vote)
    memory: bool = True              # remember food/opponents between turns
    hidden_aware: bool = True        # unseen opponents block a false "win"
    ghost_horizon: int = 15          # forget opponents unseen for longer
    ghost_tries: int = 8             # rejection-sampling attempts per ghost
    food_ttl: Optional[int] = None   # forget unseen food older than this
    num_opponents: int = 3

    @classmethod
    def from_dict(cls, data):
        data = data or {}
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


# what the snake sees 

def is_visible(head, cell, radius, metric="chebyshev"):
    dx = abs(head[0] - cell[0])
    dy = abs(head[1] - cell[1])
    if metric == "manhattan":
        return dx + dy <= radius
    return max(dx, dy) <= radius


def visible_cells(state, head, radius, metric="chebyshev"):
    return {
        (x, y)
        for x in range(state["width"])
        for y in range(state["height"])
        if is_visible(head, (x, y), radius, metric)
    }


def apply_fog(full_state, snake_id, radius=5, metric="chebyshev",
              new_food=(), truncate_bodies=True):
     # Local simulator, not needed for BattleSnake engine as it filters for us
    me = get_snake(full_state, snake_id)
    head = tuple(me["body"][0])
    snakes = []
    for s in full_state["snakes"]:
        if not s["alive"]:
            continue
        if s["id"] == snake_id:
            snakes.append(s)
            continue
        cells = [tuple(p) for p in s["body"]
                 if is_visible(head, tuple(p), radius, metric)]
        if cells:
            snakes.append(dict(s, body=cells if truncate_bodies
                               else [tuple(p) for p in s["body"]]))
    new_food = {tuple(p) for p in new_food}
    food = [tuple(p) for p in full_state.get("food", [])
            if is_visible(head, tuple(p), radius, metric) or tuple(p) in new_food]
    return dict(full_state, you=snake_id, snakes=snakes, food=food)


# What the snake remembers and guesses

def _food_set(state):
    return {tuple(p) for p in state.get("food", [])}


def _pad_body(body, length):
    """Pad a (possibly truncated) body to its known length by stacking the tail."""
    body = list(body)
    while len(body) < length:
        body.append(body[-1])
    return body


def _step_ghost(body, health, rng, blocked, food, width, height):
    """Move a hidden snake one step, heading for the nearest food."""
    head = body[0]
    own = set(body[:-1])
    moves = []
    for dx, dy in DIRECTIONS.values():
        cell = (head[0] + dx, head[1] + dy)
        if (0 <= cell[0] < width and 0 <= cell[1] < height
                and cell not in own and cell not in blocked):
            moves.append(cell)
    if not moves:
        return None
    if food:
        dist = {c: min(abs(c[0] - x) + abs(c[1] - y) for x, y in food) for c in moves}
        best = min(dist.values())
        moves = [c for c in moves if dist[c] == best]
    cell = rng.choice(moves)
    if cell in food:
        food.discard(cell)
        return [cell] + body, 100
    health -= 1
    return ([cell] + body[:-1], health) if health > 0 else None


class Belief:
    """Memory for one game, and samples of full boards drawn from it."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.turn = -1
        self.food = {}        # position -> turn last confirmed
        self.opponents = {}   # id -> last-seen record
        self.visible = set()
        self.head = None

    def update(self, obs, turn=None):
        turn = self.turn + 1 if turn is None else turn
        if turn < self.turn:          # same game id reused: new game
            self.reset()
        me = get_snake(obs, obs["you"])
        self.head = tuple(me["body"][0])
        self.visible = visible_cells(
            obs, self.head, self.cfg.view_distance, self.cfg.view_metric
        )

        seen_food = _food_set(obs)
        for pos in list(self.food):
            gone = pos in self.visible and pos not in seen_food
            stale = (self.cfg.food_ttl is not None
                     and turn - self.food[pos] > self.cfg.food_ttl
                     and pos not in self.visible)
            if gone or stale:
                del self.food[pos]
        for pos in seen_food:
            self.food[pos] = turn

        for s in obs["snakes"]:
            if s["id"] == obs["you"] or not s["alive"]:
                continue
            self.opponents[s["id"]] = {
                "snake": s,
                "body": [tuple(p) for p in s["body"]],
                "health": s["health"],
                "length": s["length"],
                "seen_turn": turn,
            }
        self.turn = turn

    def _place_ghost(self, record, rng, blocked, food, size):
        steps = self.turn - record["seen_turn"]
        if steps > self.cfg.ghost_horizon:
            return None
        width, height = size
        for _ in range(self.cfg.ghost_tries):
            body = _pad_body(record["body"], record["length"])
            health = record["health"]
            local_food = set(food)
            alive = True
            for _ in range(steps):
                result = _step_ghost(body, health, rng, blocked, local_food, width, height)
                if result is None:
                    alive = False
                    break
                body, health = result
            if not alive:
                continue
            cells = set(body)
            # A hidden snake cannot occupy a cell we can currently see.
            if cells & self.visible or cells & blocked:
                continue
            food.intersection_update(local_food)
            return dict(record["snake"], body=body, health=health,
                        length=len(body), alive=True)
        return None

    def sample(self, obs, rng):
        """One full board consistent with what we see and remember."""
        size = (obs["width"], obs["height"])
        snakes = list(obs["snakes"])
        visible_ids = {s["id"] for s in snakes}
        food = set(self.food) if self.cfg.memory else _food_set(obs)
        blocked = {tuple(p) for s in snakes if s["alive"] for p in s["body"]}

        if self.cfg.memory:
            for oid, record in self.opponents.items():
                if oid in visible_ids:
                    continue
                ghost = self._place_ghost(record, rng, blocked, food, size)
                if ghost is not None:
                    snakes.append(ghost)
                    blocked.update(ghost["body"])

        state = dict(obs, snakes=snakes, food=sorted(food))
        if self.cfg.hidden_aware:
            placed = sum(1 for s in snakes if s["id"] != obs["you"] and s["alive"])
            state["hidden_opponents"] = max(0, self.cfg.num_opponents - placed)
        return state


_BELIEFS = OrderedDict()   # (game_id, snake_id) -> Belief
_LOCK = threading.Lock()
_MAX_ENTRIES = 16


def reset_game(game_id):
    """Call from the /end handler."""
    with _LOCK:
        for key in [k for k in _BELIEFS if k[0] == game_id]:
            del _BELIEFS[key]


def _get_belief(game_id, snake_id, cfg):
    key = (game_id, snake_id)
    with _LOCK:
        belief = _BELIEFS.get(key)
        if belief is None or belief.cfg != cfg:
            belief = Belief(cfg)
            _BELIEFS[key] = belief
        _BELIEFS.move_to_end(key)
        while len(_BELIEFS) > _MAX_ENTRIES:
            _BELIEFS.popitem(last=False)
    return belief


def _meta(game_state):
    game = game_state.get("game") or {}
    game_id = game.get("id", game_state.get("game_id", "default"))
    turn = game_state.get("turn")
    return game_id, (int(turn) if turn is not None else None)


def get_best_move_blackout(game_state, config=None):
    """Run the original get_best_move on several guessed boards and vote.

    config["blackout"] holds BlackoutConfig fields. memory=False, samples=1
    is the naive variant, memory=True, samples=1 a single guess, and
    samples>1 a majority vote over guesses (determinization).
    """
    start = time.perf_counter()
    config = dict(config or {})
    bcfg = BlackoutConfig.from_dict(config.get("blackout"))
    deadline = start + max(1.0, float(config.get("time_limit_ms", 350))) / 1000

    obs = create_state(game_state) if "board" in game_state else game_state
    legal = get_legal_moves(obs, obs["you"])
    if not legal:
        return "up"

    game_id, turn = _meta(game_state)
    belief = _get_belief(game_id, obs["you"], bcfg)
    belief.update(obs, turn)

    rng = random.Random()
    samples = bcfg.samples if bcfg.memory else 1
    votes = Counter()

    for i in range(samples):
        slice_ms = (deadline - time.perf_counter()) * 1000 / (samples - i)
        if slice_ms < 1:
            break
        guess = belief.sample(obs, rng)
        move = get_best_move(guess, dict(config, time_limit_ms=slice_ms))
        if move in legal:
            votes[move] += 1

    if not votes:
        return legal[0]
    move, count = votes.most_common(1)[0]
    print(f"BLACKOUT: {sum(votes.values())} votes {dict(votes)}, selected {move}")
    return move