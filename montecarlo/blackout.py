# MCTS_po: our MCTS from algorithm.py for Blackout, where we only see 5 cells from our head.
# Each turn: read the request, remember what we have seen, guess where hidden snakes are, and search the guessed board.
import random
import threading
from collections import OrderedDict
from dataclasses import dataclass

from game.movement import DIRECTIONS, get_legal_moves

from .algorithm import get_best_move, get_snake
from .hisss_tools import HIDDEN


# settings from "blackout" in the config file. memory=false gives the naive agent
@dataclass(frozen=True)
class BlackoutConfig:
    memory: bool = True          # remember food and opponents between turns
    ghost_horizon: int = 10      # how many turns we keep guessing where an unseen snake is
    ghost_tries: int = 8         # attempts to place one hidden snake
    opponent_health: int = 100   # HISSS does not send opponent health
    view_radius: int = 5         # only used if the request does not include it

    @classmethod
    def from_dict(cls, data):
        data = data or {}
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


# turns the fogged request into our board format. Hidden cells (-1,-1) are removed,
# and snakes we cannot see at all are stored in hidden_ids
def read_observation(request, cfg):
    board = request["board"]
    settings = request["game"].get("ruleset", {}).get("settings", {})
    you = request["you"]["id"]
    snakes, hidden_ids = [], []
    for snake in board["snakes"]:
        cells = [(p["x"], p["y"]) for p in snake["body"] if (p["x"], p["y"]) != HIDDEN]
        if snake["id"] == you:
            body = cells + [cells[-1]] * (snake["length"] - len(cells))   # HISSS sends a stacked tail once
            snakes.append({"id": you, "health": snake["health"], "body": body,
                           "length": len(body), "alive": True})
        elif cells:
            snakes.append({"id": snake["id"], "health": cfg.opponent_health, "body": cells,
                           "length": len(cells), "alive": True})
        else:
            hidden_ids.append(snake["id"])
    return {
        "game_id": request["game"]["id"],
        "turn": request["turn"],
        "width": board["width"],
        "height": board["height"],
        "you": you,
        "snakes": snakes,
        "food": [(f["x"], f["y"]) for f in board["food"]],
        "hazards": [],
        "hidden_ids": hidden_ids,
        "view_radius": settings.get("viewRadius") or cfg.view_radius,
        "blackout": True,   # makes strategy.advance_state simulate with HISSS
    }


# finds the cells we can see (manhattan distance)
def visible_cells(width, height, head, radius):
    return {(x, y) for x in range(width) for y in range(height)
            if abs(x - head[0]) + abs(y - head[1]) <= radius}


# what our snake remembers about a game between turns
class Memory:
    def __init__(self, cfg):
        self.cfg = cfg
        self.turn = -1
        self.size = (0, 0)
        self.visible = set()   # cells we can see this turn
        self.food = set()      # food we believe is on the board
        self.opponents = {}    # id -> where and when we last saw the snake

    # updates the memory with what we see this turn
    def update(self, obs):
        if obs["turn"] < self.turn:   # same game id but an earlier turn means a new game
            self.__init__(self.cfg)
        width, height = obs["width"], obs["height"]
        head = get_snake(obs, obs["you"])["body"][0]
        self.size = (width, height)
        self.visible = visible_cells(width, height, head, obs["view_radius"])

        # food we see now, plus remembered food in cells we cannot see
        self.food = {p for p in self.food if p not in self.visible} | set(obs["food"])

        # stores opponents we can see. A snake never gets shorter
        alive = set(obs["hidden_ids"])
        for snake in obs["snakes"]:
            if snake["id"] == obs["you"]:
                continue
            alive.add(snake["id"])
            old = self.opponents.get(snake["id"], {})
            self.opponents[snake["id"]] = {
                "body": list(snake["body"]),
                "length": max(len(snake["body"]), old.get("length", 0)),
                "seen_turn": obs["turn"],
            }
        # HISSS only sends living snakes, so missing ones are dead
        for oid in [oid for oid in self.opponents if oid not in alive]:
            del self.opponents[oid]
        self.turn = obs["turn"]

    # builds a full board from what we see and remember. Hidden snakes are placed as ghosts.
    # hidden_opponents counts the ones we could not place, so the search does not think it has won
    def guess(self, obs, rng):
        snakes = list(obs["snakes"])
        food = set(self.food) if self.cfg.memory else set(obs["food"])
        blocked = {p for s in snakes for p in s["body"]}
        not_placed = 0
        for oid in obs["hidden_ids"]:
            record = self.opponents.get(oid) if self.cfg.memory else None
            ghost = self._ghost(oid, record, rng, blocked, food) if record else None
            if ghost is None:
                not_placed += 1
            else:
                snakes.append(ghost)
                blocked.update(ghost["body"])
        return dict(obs, snakes=snakes, food=sorted(food), hidden_opponents=not_placed)

    # moves a hidden snake from where we last saw it toward the nearest food, one step per turn.
    # Rejected if it ends up somewhere we can see or on top of another snake
    def _ghost(self, oid, record, rng, blocked, food):
        steps = self.turn - record["seen_turn"]
        if steps > self.cfg.ghost_horizon:
            return None
        width, height = self.size
        for _ in range(self.cfg.ghost_tries):
            body = list(record["body"])
            body += [body[-1]] * (record["length"] - len(body))
            ghost_food = set(food)
            for _ in range(steps):
                body = _step_toward_food(body, rng, blocked, ghost_food, width, height)
                if body is None:
                    break
            if body is None or set(body) & (self.visible | blocked):
                continue
            food &= ghost_food   # food the ghost ate is removed
            return {"id": oid, "health": self.cfg.opponent_health, "body": body,
                    "length": len(body), "alive": True}
        return None


# moves the snake one step toward the nearest food
def _step_toward_food(body, rng, blocked, food, width, height):
    head, own = body[0], set(body[:-1])
    options = []
    for dx, dy in DIRECTIONS.values():
        cell = (head[0] + dx, head[1] + dy)
        if 0 <= cell[0] < width and 0 <= cell[1] < height and cell not in own | blocked:
            options.append(cell)
    if not options:
        return None
    if food:
        distance = {c: min(abs(c[0] - x) + abs(c[1] - y) for x, y in food) for c in options}
        options = [c for c in options if distance[c] == min(distance.values())]
    cell = rng.choice(options)
    if cell in food:
        food.discard(cell)
        return [cell] + body
    return [cell] + body[:-1]


# one memory per game and snake, so the server can play several games at once
_MEMORIES = OrderedDict()
_LOCK = threading.Lock()


def _memory_for(game_id, snake_id, cfg):
    key = (game_id, snake_id)
    with _LOCK:
        if key not in _MEMORIES or _MEMORIES[key].cfg != cfg:
            _MEMORIES[key] = Memory(cfg)
        _MEMORIES.move_to_end(key)
        while len(_MEMORIES) > 16:
            _MEMORIES.popitem(last=False)
        return _MEMORIES[key]


# forgets a game when it ends (called from /end)
def reset_game(game_id):
    with _LOCK:
        for key in [k for k in _MEMORIES if k[0] == game_id]:
            del _MEMORIES[key]


# finds the best move in Blackout: read, remember, guess and run MCTS on the guessed board
def get_best_move_blackout(request, config=None):
    config = config or {}
    cfg = BlackoutConfig.from_dict(config.get("blackout"))
    obs = read_observation(request, cfg)
    if not get_legal_moves(obs, obs["you"]):
        return "up"
    memory = _memory_for(obs["game_id"], obs["you"], cfg)
    memory.update(obs)
    return get_best_move(memory.guess(obs, random.Random()), config)
