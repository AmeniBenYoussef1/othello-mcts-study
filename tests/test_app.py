import random

import demo.app as app

GAME = app.game


class Recorder:
    """AI that plays its first legal move and remembers whose turn it was."""

    def __init__(self):
        self.calls = 0

    def choose_move(self, game, state):
        self.calls += 1
        return game.legal_move_squares(state)[0]


def _positions_after_a_human_move(white_must_pass):
    rng = random.Random(0)
    found = []
    while len(found) < 5:
        state, ply = GAME.initial_state(), 0
        while not GAME.is_terminal(state):
            moves = GAME.legal_move_squares(state)
            state = GAME.apply_move(state, rng.choice(moves)) if moves else GAME.apply_pass(state)
            ply += 1
            if ply % 2 == 1 and moves and not GAME.is_terminal(state):
                if (GAME.legal_moves(state) == 0) == white_must_pass:
                    found.append((state, ply))
                    break
    return found


def test_ai_does_not_play_for_the_human_when_it_must_pass():
    checked = 0
    for state, ply in _positions_after_a_human_move(white_must_pass=True):
        after_pass = GAME.apply_pass(state)
        if GAME.is_terminal(after_pass):
            continue
        ai = Recorder()
        assert app.advance_to_human(state, ply, ai) == (after_pass, ply + 1, None)
        assert ai.calls == 0
        checked += 1
    assert checked > 0


def test_it_is_always_the_humans_turn_afterwards():
    for state, ply in _positions_after_a_human_move(white_must_pass=False):
        new_state, new_ply, move = app.advance_to_human(state, ply, Recorder())
        assert move is not None
        assert GAME.is_terminal(new_state) or (new_ply % 2 == 0 and GAME.legal_moves(new_state))


def test_play_with_every_algorithm_fills_the_search_table():
    state = GAME.initial_state()
    sq = GAME.legal_move_squares(state)[0]
    for algorithm in app.ALGORITHMS:
        out = app.play(sq, state, 0, None, None, algorithm, 0.05, [], "")
        table = out[-2]
        assert out[1] == 2 and out[2] == sq
        assert abs(sum(row[2] for row in table) - 1) < 0.02  # shares of visits
        assert all(row[3] is None or 0 <= row[3] <= 1 for row in table)
