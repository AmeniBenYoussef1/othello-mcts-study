import random

from agents.budget import Budget


class _Node:
    def __init__(self, state, colour, moves):
        self.state = state
        self.colour = colour  # 0 = player to move at the root, 1 = the other
        self.moves = moves  # legal moves in random order, [-1] for a pass
        self.children = {}
        self.visits = 0
        self.wins = 0.0  # for the player to move in this node
        # (colour, move) -> [playouts, wins of that colour], for every
        # simulation through this node where that colour played that move
        # here or later.
        self.amaf = {}


def grave_score(n, mean, n_amaf, amaf_mean, bias):
    """Mix the mean of a move with its AMAF mean."""
    if n + n_amaf == 0:
        return float("inf")  # nothing is known about this move: try it first
    beta = n_amaf / (n_amaf + n + bias * n_amaf * n)
    return (1 - beta) * mean + beta * amaf_mean


class GraveAgent:
    """Generalized Rapid Action Value Estimation (Cazenave, 2015)."""

    def __init__(self, game, n_simulations=None, ref=50, bias=1e-5, seed=None, time_limit=None):
        self.game = game
        self.budget = Budget(n_simulations, time_limit)
        self.last_simulations = 0
        self.last_time = 0.0
        self.ref = ref
        self.bias = bias
        self.rng = random.Random(seed)

    def reseed(self, seed):
        self.rng = random.Random(seed)

    def choose_move(self, game, state):
        root = self.search(state)
        move = max(root.children, key=lambda m: root.children[m].visits)
        self.last_time = self.budget.elapsed()  # include the choice of the move
        return move

    def search(self, state):
        self.budget.start()
        root = self._new_node(state, colour=0)
        while self.budget.next_simulation():
            path, played = self._descend(root)
            score_0 = self._rollout(path[-1], played)
            self._backpropagate(path, played, score_0)
        self.last_root = root  # shown by the app
        self.last_simulations = self.budget.simulations
        self.last_time = self.budget.elapsed()
        return root

    def _new_node(self, state, colour):
        moves = self.game.legal_move_squares(state) or [-1]
        self.rng.shuffle(moves)  # equal scores are then broken at random
        return _Node(state, colour, moves)

    def _play(self, state, move):
        return self.game.apply_pass(state) if move == -1 else self.game.apply_move(state, move)

    def _descend(self, root):
        """Go down the tree and add one new node. Return the nodes visited
        and the (colour, move) pairs played.
        """
        node, ref_node = root, root
        path, played = [root], []
        while not self.game.is_terminal(node.state):
            if node.visits > self.ref:
                ref_node = node  # closest node with enough playouts
            move = self._select_move(node, ref_node)
            played.append((node.colour, move))
            is_new = move not in node.children
            if is_new:
                child_state = self._play(node.state, move)
                node.children[move] = self._new_node(child_state, 1 - node.colour)
            node = node.children[move]
            path.append(node)
            if is_new:
                break
        return path, played

    def _select_move(self, node, ref_node):
        def score(move):
            child = node.children.get(move)
            n = child.visits if child else 0
            mean = 1 - child.wins / n if n else 0.0  # child.wins is for the opponent
            n_amaf, amaf_wins = ref_node.amaf.get((node.colour, move), (0, 0.0))
            amaf_mean = amaf_wins / n_amaf if n_amaf else 0.0
            return grave_score(n, mean, n_amaf, amaf_mean, self.bias)

        return max(node.moves, key=score)

    def _rollout(self, node, played):
        """Finish the game at random, adding the moves to `played`. Return
        the score (1, 0.5 or 0) of colour 0.
        """
        state, colour = node.state, node.colour
        while not self.game.is_terminal(state):
            moves = self.game.legal_move_squares(state)
            move = self.rng.choice(moves) if moves else -1
            played.append((colour, move))
            state = self._play(state, move)
            colour = 1 - colour
        score = (self.game.result(state) + 1) / 2
        return score if colour == 0 else 1 - score

    def _backpropagate(self, path, played, score_0):
        scores = (score_0, 1 - score_0)
        for depth, node in enumerate(path):
            node.visits += 1
            node.wins += scores[node.colour]
            for key in played[depth:]:  # moves played from this node onwards
                colour, move = key
                if move != -1:
                    stats = node.amaf.setdefault(key, [0, 0.0])
                    stats[0] += 1
                    stats[1] += scores[colour]
