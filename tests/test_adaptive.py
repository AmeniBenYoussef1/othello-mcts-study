import pytest

from agents import MCTSAgent
from engine.othello import Othello

GAME = Othello(n=6)


def test_constant_goes_down_in_a_straight_line():
    agent = MCTSAgent(GAME, c=1.4, c_end=0.2)
    for placed, expected in [(0, 1.4), (16, 0.8), (32, 0.2)]:
        state = ((1 << (placed + 4)) - 1, 0, False)
        assert agent._constant(state) == pytest.approx(expected)


def test_fixed_constant_by_default():
    agent = MCTSAgent(GAME, c=0.7)
    assert agent._constant(((1 << 20) - 1, 0, False)) == 0.7


def test_equal_start_and_end_play_like_the_fixed_constant():
    state = GAME.initial_state()
    for seed in range(5):
        fixed = MCTSAgent(GAME, n_simulations=100, c=0.7, seed=seed)
        same = MCTSAgent(GAME, n_simulations=100, c=0.7, c_end=0.7, seed=seed)
        fixed.choose_move(GAME, state), same.choose_move(GAME, state)
        assert [c.visits for c in fixed.last_root.children.values()] == \
               [c.visits for c in same.last_root.children.values()]


def test_the_search_uses_the_current_constant():
    agent = MCTSAgent(GAME, n_simulations=5, c=1.4, c_end=0.2, seed=0)
    state = GAME.initial_state()
    state = GAME.apply_move(state, GAME.legal_move_squares(state)[0])
    agent.choose_move(GAME, state)
    assert agent.current_c == pytest.approx(1.4 - 1.2 / 32)
