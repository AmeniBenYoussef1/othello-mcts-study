"""Random openings, so that deterministic agents do not repeat one game."""

import csv
import random

# Share of openings for each number of random moves. There are few distinct
# short openings (60 of 4 moves without symmetric copies), so longer ones
# are used more often.
LENGTH_SHARES = {4: 0.1, 5: 0.3, 6: 0.6}


def _transform(bitboard, n, k):
    """Apply symmetry k (0..7) of the square to a bitboard."""
    out = 0
    for sq in range(n * n):
        if (bitboard >> sq) & 1:
            r, c = divmod(sq, n)
            if k & 1:
                r = n - 1 - r
            if k & 2:
                c = n - 1 - c
            if k & 4:
                r, c = c, r
            out |= 1 << (r * n + c)
    return out


def canonical_position(game, state):
    """Same value for all positions that are symmetric copies of each other."""
    me, opp, _ = state
    return min((_transform(me, game.n, k), _transform(opp, game.n, k)) for k in range(8))


def opening_state(game, opening):
    """Position reached after playing the moves of an opening."""
    state = game.initial_state()
    for sq in opening:
        state = game.apply_move(state, sq)
    return state


def _random_opening(game, length, rng):
    """Play `length` random moves. Return None if a player gets stuck."""
    state = game.initial_state()
    opening = []
    for _ in range(length):
        moves = game.legal_move_squares(state)
        if not moves:
            return None
        sq = rng.choice(moves)
        opening.append(sq)
        state = game.apply_move(state, sq)
    return tuple(opening) if game.legal_moves(state) else None


def generate_openings(game, count, seed, exclude=(), max_tries=100_000):
    """Return `count` openings (tuples of moves), all different even after
    symmetry, and different from the openings in `exclude`.
    """
    rng = random.Random(seed)
    seen = {canonical_position(game, opening_state(game, o)) for o in exclude}

    n_four = round(LENGTH_SHARES[4] * count)
    n_five = round(LENGTH_SHARES[5] * count)
    lengths = [4] * n_four + [5] * n_five + [6] * (count - n_four - n_five)

    openings = []
    for length in lengths:
        for _ in range(max_tries):
            opening = _random_opening(game, length, rng)
            if opening is None:
                continue
            key = canonical_position(game, opening_state(game, opening))
            if key not in seen:
                seen.add(key)
                openings.append(opening)
                break
        else:
            raise ValueError(f"not enough distinct openings of {length} moves")
    return openings


def save_openings(openings, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["opening_id", "moves"])
        for i, opening in enumerate(openings):
            writer.writerow([i, " ".join(map(str, opening))])


def load_openings(path):
    with open(path, newline="") as f:
        return [tuple(int(m) for m in row["moves"].split()) for row in csv.DictReader(f)]
