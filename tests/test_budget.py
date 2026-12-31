import csv

import pytest
import torch

import agents.budget
from agents import MCTSAgent, MinimaxAgent
from agents.budget import Budget
from agents.neural_mcts_agent import NeuralMCTSAgent
from engine.othello import Othello
from eval.openings import generate_openings
from eval.tournament import play_match, save_games
from model.network import OthelloNet

GAME = Othello(n=6)
START = GAME.initial_state()


def make_uct(**kwargs):
    return MCTSAgent(GAME, seed=0, **kwargs)


def make_puct(**kwargs):
    torch.manual_seed(0)
    return NeuralMCTSAgent(GAME, OthelloNet(n=6, channels=8, n_blocks=1), **kwargs)


both_agents = pytest.mark.parametrize("make_agent", [make_uct, make_puct])


class FakeClock:
    """Clock that moves forward by one second each time it is read."""

    def __init__(self):
        self.now = 0

    def __call__(self):
        self.now += 1
        return self.now


@pytest.fixture
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(agents.budget, "perf_counter", fake)
    return fake


@both_agents
@pytest.mark.parametrize("n", [1, 7, 50])
def test_exact_number_of_simulations(make_agent, n, monkeypatch):
    agent = make_agent(n_simulations=n)
    # Count the simulations independently of the budget: one backup each.
    calls = []
    original = agent._backpropagate
    monkeypatch.setattr(agent, "_backpropagate", lambda *a: (calls.append(1), original(*a)))
    agent.choose_move(GAME, START)
    assert len(calls) == n
    assert agent.last_simulations == n


@both_agents
def test_default_is_200_simulations(make_agent):
    agent = make_agent()
    agent.choose_move(GAME, START)
    assert agent.last_simulations == 200


@both_agents
def test_search_stops_when_the_time_is_used(make_agent, clock):
    agent = make_agent(time_limit=10)
    agent.choose_move(GAME, START)
    # The first simulation is free, then the clock reads 1, 2, ... 10.
    assert agent.last_simulations == 10
    assert 10 <= agent.last_time <= 12


@both_agents
def test_counters_restart_at_each_move(make_agent, clock):
    agent = make_agent(time_limit=10)
    agent.choose_move(GAME, START)
    agent.choose_move(GAME, START)
    assert agent.last_simulations == 10


@both_agents
def test_very_small_time_limit_still_gives_a_legal_move(make_agent, clock):
    agent = make_agent(time_limit=0.001)
    assert agent.choose_move(GAME, START) in GAME.legal_move_squares(START)
    assert agent.last_simulations == 1


def test_puct_time_includes_the_root_expansion(clock, monkeypatch):
    agent = make_puct(time_limit=50)
    original = agent._expand

    def slow_expand(node, add_noise=False):
        if node.parent is None:
            clock.now += 100  # the root expansion alone uses up the time
        return original(node, add_noise)

    monkeypatch.setattr(agent, "_expand", slow_expand)
    agent.choose_move(GAME, START)
    assert agent.last_simulations == 1
    assert agent.last_time >= 100


@both_agents
def test_time_limit_with_the_real_clock(make_agent):
    # Only a lower bound: this stays true on a slow or busy computer.
    agent = make_agent(time_limit=0.02)
    agent.choose_move(GAME, START)
    assert agent.last_time >= 0.02


@both_agents
def test_giving_both_limits_is_an_error(make_agent):
    with pytest.raises(ValueError):
        make_agent(n_simulations=10, time_limit=1.0)


@pytest.mark.parametrize("limits", [{"n_simulations": 0}, {"time_limit": 0}, {"time_limit": -1}])
def test_impossible_limits_are_errors(limits):
    with pytest.raises(ValueError):
        Budget(**limits)


def test_uct_same_seed_and_simulations_give_the_same_moves():
    openings = generate_openings(GAME, 2, seed=0)

    def moves():
        result = play_match(GAME, MCTSAgent(GAME, n_simulations=20), MCTSAgent(GAME, n_simulations=10), openings)
        return [row["moves"] for row in result["games"]]

    assert moves() == moves()


def test_csv_records_simulations_and_time(tmp_path):
    openings = generate_openings(GAME, 2, seed=1)
    result = play_match(GAME, make_uct(n_simulations=15), MinimaxAgent(GAME, depth=1), openings)
    save_games({("UCT", "Minimax"): result}, tmp_path / "games.csv")
    with open(tmp_path / "games.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        assert int(row["searches_a"]) > 0
        assert int(row["simulations_a"]) == 15 * int(row["searches_a"])
        assert float(row["time_a"]) > 0
        assert row["searches_b"] == row["simulations_b"] == row["time_b"] == ""
