import random

import run_step6
from engine.othello import Othello
from eval.solver import move_values, solve

GAME = Othello(n=6)


def _brute_force(state):
    if GAME.is_terminal(state):
        return GAME.result(state)
    moves = GAME.legal_move_squares(state)
    if not moves:
        return -_brute_force(GAME.apply_pass(state))
    return max(-_brute_force(GAME.apply_move(state, m)) for m in moves)


def test_solver_agrees_with_brute_force():
    rng = random.Random(0)
    results = []
    while len(results) < 60:
        state = run_step6.random_position(GAME, rng.choice((3, 4, 5, 6)), rng)
        if state is None:
            continue
        values = {m: -_brute_force(GAME.apply_move(state, m)) for m in GAME.legal_move_squares(state)}
        assert move_values(GAME, state) == values
        assert solve(GAME, state) == max(values.values())
        results.append(max(values.values()))
    assert {-1, 0, 1} == set(results)  # losses, draws and wins were all tested


def test_kept_positions_have_good_and_bad_moves():
    positions = run_step6.make_positions(GAME, per_size=1)
    assert [empties for empties, _, _ in positions] == [8, 9, 10, 11, 12]
    for empties, (me, opp, _), values in positions:
        assert 36 - GAME.popcount(me | opp) == empties
        assert len(set(values.values())) > 1
