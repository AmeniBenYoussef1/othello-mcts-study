import math
import random

from agents.budget import Budget


class _Node:
    def __init__(self, state, parent=None, move=None):
        self.state = state
        self.parent = parent
        self.move = move
        self.children = {}
        self.visits = 0
        self.wins = 0.0
        self.untried_moves = None


class MCTSAgent:
    """UCT. If `c_end` is given, the exploration constant goes down from `c`
    at the start of the game to `c_end` when the board is full. It depends on
    the position to play and stays the same during one search.
    """

    def __init__(self, game, n_simulations=None, c=1.4, seed=None, time_limit=None, c_end=None):
        self.game = game
        self.budget = Budget(n_simulations, time_limit)
        self.last_simulations = 0
        self.last_time = 0.0
        self.c = c
        self.c_end = c_end
        self.current_c = c
        self.rng = random.Random(seed)

    def reseed(self, seed):
        self.rng = random.Random(seed)

    def choose_move(self, game, state):
        self.budget.start()
        self.current_c = self._constant(state)
        root = _Node(state)
        root.untried_moves = self._moves_or_pass(state)
        while self.budget.next_simulation():
            node = self._select(root)
            result = self._rollout(node.state)
            self._backpropagate(node, result)
        best_child = max(root.children.values(), key=lambda n: n.visits)
        self.last_root = root  # shown by the app
        self.last_simulations = self.budget.simulations
        self.last_time = self.budget.elapsed()
        return best_child.move

    def _constant(self, state):
        if self.c_end is None:
            return self.c
        placed = self.game.popcount(state[0] | state[1]) - 4  # discs placed since the start
        return self.c - (self.c - self.c_end) * placed / (self.game.num_squares - 4)

    def _moves_or_pass(self, state):
        moves = self.game.legal_move_squares(state)
        return moves if moves else [-1]

    def _select(self, node):
        while not self.game.is_terminal(node.state):
            if node.untried_moves is None:
                node.untried_moves = self._moves_or_pass(node.state)
            if node.untried_moves:
                move = node.untried_moves.pop(self.rng.randrange(len(node.untried_moves)))
                if move == -1:
                    child_state = self.game.apply_pass(node.state)
                else:
                    child_state = self.game.apply_move(node.state, move)
                child = _Node(child_state, parent=node, move=move)
                node.children[move] = child
                return child
            node = self._best_uct_child(node)
        return node

    def _best_uct_child(self, node):
        log_n = math.log(node.visits)

        def uct(child):
            exploit = 1 - (child.wins / child.visits)
            explore = self.current_c * math.sqrt(log_n / child.visits)
            return exploit + explore

        return max(node.children.values(), key=uct)

    def _rollout(self, state):
        """Finish the game at random. Return the result for the player to
        move in `state` (not for the player to move at the end of the game).
        """
        rollout_state = state
        sign = 1
        while not self.game.is_terminal(rollout_state):
            moves = self.game.legal_move_squares(rollout_state)
            if moves:
                rollout_state = self.game.apply_move(rollout_state, self.rng.choice(moves))
            else:
                rollout_state = self.game.apply_pass(rollout_state)
            sign = -sign  # the other player is now to move
        return sign * self.game.result(rollout_state)

    def _backpropagate(self, node, result):
        while node is not None:
            node.visits += 1
            node.wins += (result + 1) / 2
            result = -result
            node = node.parent
