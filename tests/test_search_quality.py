"""Do the search algorithms find good moves, and not only legal ones?"""

import random

import pytest
import torch

from agents import GraveAgent, MCTSAgent, RandomAgent
from agents.neural_mcts_agent import NeuralMCTSAgent
from engine.othello import Othello
from eval.openings import generate_openings
from eval.tournament import play_match
from model.network import OthelloNet

GAME = Othello(n=6)


class RecordingRandom(random.Random):
    """Random generator that remembers the moves it chose."""

    def __init__(self, seed):
        super().__init__(seed)
        self.chosen = []

    def choice(self, moves):
        move = super().choice(moves)
        self.chosen.append(move)
        return move


def _replay(state, chosen):
    """Replay a playout with fixed colours. Return (result for the player to
    move in `state`, number of plies, number of passes).
    """
    chosen = list(chosen)
    discs = [state[0], state[1]]  # colour 0 is to move in `state`
    colour = plies = passes = 0
    passed_last = state[2]
    while not GAME.is_terminal((discs[colour], discs[1 - colour], passed_last)):
        current = (discs[colour], discs[1 - colour], passed_last)
        if GAME.legal_moves(current):
            sq = chosen.pop(0)
            flips = GAME._flips(current, sq)
            discs[colour] |= flips | (1 << sq)
            discs[1 - colour] &= ~flips
            passed_last = False
        else:
            passes += 1
            passed_last = True
        colour = 1 - colour
        plies += 1
    mine, theirs = GAME.popcount(discs[0]), GAME.popcount(discs[1])
    return (mine > theirs) - (mine < theirs), plies, passes


def test_uct_playout_result_is_for_the_player_to_move():
    seen = set()
    for seed in range(200):
        agent = MCTSAgent(GAME)
        agent.rng = RecordingRandom(seed)
        state = GAME.initial_state()
        if seed % 2:  # start from an odd position half of the time
            state = GAME.apply_move(state, GAME.legal_move_squares(state)[0])
        result = agent._rollout(state)
        expected, plies, passes = _replay(state, agent.rng.chosen)
        assert result == expected
        if result != 0:
            seen.add((plies % 2, passes > 0))
    assert len(seen) == 4  # odd and even lengths, with and without a pass


def test_uct_clearly_beats_random():
    openings = generate_openings(GAME, 15, seed=2)
    result = play_match(GAME, MCTSAgent(GAME, n_simulations=50), RandomAgent(), openings)
    assert sum(result["pair_scores"]) / 15 >= 0.85


def _solve(state):
    """Exact result for the player to move, by brute force."""
    if GAME.is_terminal(state):
        return GAME.result(state)
    moves = GAME.legal_move_squares(state)
    if not moves:
        return -_solve(GAME.apply_pass(state))
    return max(-_solve(GAME.apply_move(state, m)) for m in moves)


@pytest.fixture(scope="module")
def solved_endgames():
    """30 positions with 5 empty squares where only some moves are best."""
    rng = random.Random(0)
    positions = []
    while len(positions) < 30:
        state = GAME.initial_state()
        while not GAME.is_terminal(state) and 36 - GAME.popcount(state[0] | state[1]) > 5:
            moves = GAME.legal_move_squares(state)
            state = GAME.apply_move(state, rng.choice(moves)) if moves else GAME.apply_pass(state)
        if GAME.is_terminal(state):
            continue
        values = {m: -_solve(GAME.apply_move(state, m)) for m in GAME.legal_move_squares(state)}
        if len(set(values.values())) > 1:
            positions.append((state, {m for m, v in values.items() if v == max(values.values())}))
    return positions


def _puct():
    torch.manual_seed(0)
    return NeuralMCTSAgent(GAME, OthelloNet(n=6, channels=8, n_blocks=1), n_simulations=300)


@pytest.mark.parametrize("make_agent, minimum", [
    (lambda: MCTSAgent(GAME, n_simulations=300, seed=0), 27),
    (_puct, 27),
    (lambda: GraveAgent(GAME, n_simulations=300, seed=0), 24),  # no exploration term
], ids=["UCT", "PUCT", "GRAVE"])
def test_finds_best_moves_in_solved_endgames(make_agent, minimum, solved_endgames):
    agent = make_agent()
    found = sum(agent.choose_move(GAME, state) in best for state, best in solved_endgames)
    assert found >= minimum
