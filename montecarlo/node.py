from game import get_legal_moves


class Node:
    def __init__(self, state, parent=None, move=None, untried_moves=None):
        self.state = state
        self.parent = parent
        self.move = move

        self.children = []

        self.visits = 0
        self.total_reward = 0.0

        self.untried_moves = (
            get_legal_moves(state, state["you"])
            if untried_moves is None
            else list(untried_moves)
        )

    def is_fully_expanded(self):
        return len(self.untried_moves) == 0

    def average_reward(self):
        if self.visits == 0:
            return 0.0

        return self.total_reward / self.visits
