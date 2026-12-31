import pytest

import agents.budget
from agents import GraveAgent, RandomAgent
from agents.grave_agent import grave_score
from engine.othello import Othello
from eval.openings import generate_openings, opening_state
from eval.tournament import play_match

GAME = Othello(n=6)
START = GAME.initial_state()


def test_formula_matches_values_worked_out_by_hand():
    # beta = 30 / (30 + 10 + 0.1 * 30 * 10) = 30 / 70
    assert grave_score(10, 0.2, 30, 0.9, bias=0.1) == pytest.approx((40 * 0.2 + 30 * 0.9) / 70)
    assert grave_score(10, 0.2, 0, 0.0, bias=0.1) == 0.2  # no AMAF: only the mean
    assert grave_score(0, 0.0, 30, 0.9, bias=0.1) == 0.9  # never tried: only AMAF
    assert grave_score(0, 0.0, 0, 0.0, bias=0.1) == float("inf")


def test_amaf_goes_to_the_right_colour_and_node():
    agent = GraveAgent(GAME)
    root, child = agent._new_node(START, 0), agent._new_node(START, 1)
    # Colour 0 plays 5, colour 1 plays 6, colour 0 passes, colour 1 plays 7.
    agent._backpropagate([root, child], [(0, 5), (1, 6), (0, -1), (1, 7)], score_0=1)
    assert root.amaf == {(0, 5): [1, 1], (1, 6): [1, 0], (1, 7): [1, 0]}
    assert child.amaf == {(1, 6): [1, 0], (1, 7): [1, 0]}  # not the earlier move 5
    assert (root.visits, root.wins) == (1, 1)
    assert (child.visits, child.wins) == (1, 0)


def _pass_position():
    """X to move cannot play, but O can (O takes X with a disc at square 2)."""
    return (1 << 1, 1 << 0, False)


def test_colour_changes_after_a_pass():
    state = _pass_position()
    assert GAME.legal_move_squares(state) == []
    agent = GraveAgent(GAME, n_simulations=20, seed=0)
    root = agent.search(state)
    assert list(root.children) == [-1]
    # Colour 1 plays square 2 and then owns every disc: colour 0 always loses.
    assert root.children[-1].colour == 1
    assert root.wins == 0
    assert set(root.amaf) == {(1, 2)}
    assert root.amaf[(1, 2)] == [20, 20]


def test_tree_statistics_are_consistent():
    root = GraveAgent(GAME, n_simulations=300, ref=20, seed=1).search(START)
    todo = [root]
    while todo:
        node = todo.pop()
        children = list(node.children.items())
        assert 0 <= node.wins <= node.visits
        for move, child in children:
            assert child.colour == 1 - node.colour
            if move != -1:
                # Playing the move here is one of its AMAF playouts.
                assert node.amaf[(node.colour, move)][0] >= child.visits
        assert sum(c.visits for _, c in children) in (node.visits, node.visits - 1)
        todo += [c for _, c in children]


def test_uses_closest_ancestor_with_more_than_ref_playouts(monkeypatch):
    agent = GraveAgent(GAME, ref=50, seed=0)
    root = agent._new_node(START, 0)
    first = root.moves[0]
    child = agent._new_node(GAME.apply_move(START, first), 1)
    root.children[first] = child
    root.visits, child.visits = 100, 0
    root.amaf[(0, first)] = [1, 1.0]  # makes the search go through `child`
    for m in root.moves[1:]:
        root.amaf[(0, m)] = [1, 0.0]

    used = []
    original = agent._select_move
    monkeypatch.setattr(agent, "_select_move", lambda n, r: (used.append((n, r)), original(n, r))[1])

    for visits, expected in [(50, root), (51, child)]:  # strictly more than ref
        used.clear()
        child.visits = visits
        child.wins = 0.0
        agent._descend(root)
        assert used[1][0] is child
        assert used[1][1] is expected


def test_root_is_used_when_nobody_has_enough_playouts(monkeypatch):
    agent = GraveAgent(GAME, n_simulations=50, ref=50, seed=0)
    refs = []
    original = agent._select_move
    monkeypatch.setattr(agent, "_select_move", lambda n, r: (refs.append(r), original(n, r))[1])
    root = agent.search(START)
    assert all(r is root for r in refs)


def test_grave_always_plays_legal_moves():
    agent = GraveAgent(GAME, n_simulations=30, ref=5, seed=0)
    for opening in generate_openings(GAME, 10, seed=1):
        state = opening_state(GAME, opening)
        assert agent.choose_move(GAME, state) in GAME.legal_move_squares(state)


def test_simulation_budget_and_default():
    for kwargs, expected in [({"n_simulations": 1}, 1), ({"n_simulations": 37}, 37), ({}, 200)]:
        agent = GraveAgent(GAME, seed=0, **kwargs)
        root = agent.search(START)
        assert agent.last_simulations == root.visits == expected


def test_time_budget_with_a_fake_clock(monkeypatch):
    ticks = iter(range(1, 10_000))
    monkeypatch.setattr(agents.budget, "perf_counter", lambda: next(ticks))
    agent = GraveAgent(GAME, time_limit=10, seed=0)
    agent.choose_move(GAME, START)
    assert agent.last_simulations == 10
    assert agent.last_time >= 10


def test_same_seed_gives_the_same_search():
    def visits(seed):
        root = GraveAgent(GAME, n_simulations=100, seed=seed).search(START)
        return {m: c.visits for m, c in root.children.items()}

    assert visits(1) == visits(1)


def test_grave_clearly_beats_random():
    openings = generate_openings(GAME, 10, seed=2)
    result = play_match(GAME, GraveAgent(GAME, n_simulations=50), RandomAgent(), openings)
    assert sum(result["pair_scores"]) / 10 >= 0.8
