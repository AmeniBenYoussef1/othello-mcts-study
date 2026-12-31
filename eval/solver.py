"""Exact endgame solver: win (1), draw (0) or loss (-1)."""


def solve(game, state, alpha=-1, beta=1, table=None):
    """Best result the player to move can force, by alpha-beta."""
    if table is None:
        table = {}
    if game.is_terminal(state):
        return game.result(state)
    key = (state, alpha, beta)
    if key in table:
        return table[key]

    moves = game.legal_move_squares(state)
    if not moves:
        best = -solve(game, game.apply_pass(state), -beta, -alpha, table)
    else:
        children = [game.apply_move(state, m) for m in moves]
        # Positions where the opponent has few replies are searched first:
        # they are quicker and often good, which gives more cut-offs.
        children.sort(key=lambda child: game.popcount(game.legal_moves(child)))
        best = -1
        for child in children:
            best = max(best, -solve(game, child, -beta, -max(alpha, best), table))
            if best >= beta:
                break
    table[key] = best
    return best


def move_values(game, state):
    """Exact result of every legal move, for the player to move."""
    table = {}
    return {m: -solve(game, game.apply_move(state, m), table=table)
            for m in game.legal_move_squares(state)}
