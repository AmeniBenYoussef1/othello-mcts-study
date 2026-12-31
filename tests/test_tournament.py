import csv
import random

from agents import GreedyAgent, MCTSAgent, MinimaxAgent, PositionalAgent, RandomAgent
from engine.othello import Othello
from eval.elo import bootstrap_winrate_ci
from eval.openings import (
    canonical_position, generate_openings, load_openings, opening_state, save_openings,
)
from eval.tournament import play_game, play_match, save_games
from selfplay.loop import run_generation
from selfplay.replay_buffer import ReplayBuffer
from model.network import OthelloNet

GAME = Othello(n=6)


def _count_discs_by_colour(moves):
    """Replay a game while tracking Black and White directly (no swapping)."""
    black, white, _ = GAME.initial_state()
    black_to_move = True
    for sq in moves:
        if sq != -1:
            me, opp = (black, white) if black_to_move else (white, black)
            flips = GAME._flips((me, opp, False), sq)
            me, opp = me | flips | (1 << sq), opp & ~flips
            black, white = (me, opp) if black_to_move else (opp, me)
        black_to_move = not black_to_move
    return GAME.popcount(black), GAME.popcount(white)


def test_winner_is_correct_with_odd_and_even_number_of_plies():
    odd = even = 0
    for seed in range(60):
        first, second, moves = play_game(GAME, RandomAgent(seed), RandomAgent(seed + 1000))
        assert (first, second) == _count_discs_by_colour(moves)
        if first != second:
            odd += len(moves) % 2
            even += 1 - len(moves) % 2
    assert odd > 0 and even > 0  # both cases were really tested


def test_openings_are_legal_and_have_4_to_6_moves():
    openings = generate_openings(GAME, 50, seed=1)
    assert len(openings) == 50
    assert {len(o) for o in openings} == {4, 5, 6}
    for opening in openings:
        state = opening_state(GAME, opening)  # raises if a move is illegal
        assert GAME.legal_moves(state)


def test_canonical_position_is_the_same_for_symmetric_openings():
    # The four first moves of Othello are symmetric copies of each other.
    first_moves = GAME.legal_move_squares(GAME.initial_state())
    assert len({canonical_position(GAME, opening_state(GAME, (m,))) for m in first_moves}) == 1


def test_no_duplicate_openings_inside_or_between_sets():
    final = generate_openings(GAME, 200, seed=1)
    tuning = generate_openings(GAME, 100, seed=2, exclude=final)
    keys = {canonical_position(GAME, opening_state(GAME, o)) for o in final + tuning}
    assert len(keys) == 300


def test_openings_depend_only_on_the_seed():
    assert generate_openings(GAME, 20, seed=3) == generate_openings(GAME, 20, seed=3)
    assert generate_openings(GAME, 20, seed=3) != generate_openings(GAME, 20, seed=4)


def test_openings_survive_saving_and_loading(tmp_path):
    openings = generate_openings(GAME, 10, seed=5)
    save_openings(openings, tmp_path / "openings.csv")
    assert load_openings(tmp_path / "openings.csv") == openings


def test_each_opening_is_played_twice_with_colours_swapped():
    openings = generate_openings(GAME, 5, seed=6)
    result = play_match(GAME, MinimaxAgent(GAME, depth=1), GreedyAgent(), openings)
    assert result["n_games"] == 10
    for i, opening in enumerate(openings):
        pair = result["games"][2 * i: 2 * i + 2]
        assert [row["a_plays_first"] for row in pair] == [True, False]
        for row in pair:
            assert tuple(map(int, row["moves"].split()))[: len(opening)] == opening


def test_swapping_the_agents_gives_the_opposite_result():
    openings = generate_openings(GAME, 20, seed=7)
    a, b = PositionalAgent(GAME), GreedyAgent()
    ab, ba = play_match(GAME, a, b, openings), play_match(GAME, b, a, openings)
    assert (ab["wins_a"], ab["wins_b"], ab["draws"]) == (ba["wins_b"], ba["wins_a"], ba["draws"])


def test_same_seed_gives_the_same_games():
    openings = generate_openings(GAME, 3, seed=8)

    def games(seed):
        a, b = MCTSAgent(GAME, n_simulations=10), RandomAgent()
        return [row["moves"] for row in play_match(GAME, a, b, openings, seed=seed)["games"]]

    assert games(1) == games(1)
    assert games(1) != games(2)


def test_deterministic_agents_play_varied_games():
    a, b = MinimaxAgent(GAME, depth=2), PositionalAgent(GAME)
    openings = generate_openings(GAME, 20, seed=9)
    result = play_match(GAME, a, b, openings)
    assert len({row["moves"] for row in result["games"]}) == 40


def test_csv_has_one_line_per_game(tmp_path):
    openings = generate_openings(GAME, 4, seed=10)
    result = play_match(GAME, PositionalAgent(GAME), GreedyAgent(), openings)
    save_games({("P", "G"): result}, tmp_path / "games.csv")
    with open(tmp_path / "games.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    assert sum(float(row["score_a"]) for row in rows) == result["wins_a"] + result["draws"] / 2


def test_bootstrap_resamples_pairs_not_games():
    # Every pair is one win and one loss: the pair score never varies, so the
    # interval has zero width. Resampling single games would not give this.
    assert bootstrap_winrate_ci([0.5] * 20, seed=0) == (0.5, 0.5)


def test_training_generation_still_runs():
    random.seed(0)
    result = run_generation(
        GAME, OthelloNet(n=6, channels=8, n_blocks=1), ReplayBuffer(),
        games_per_generation=1, n_simulations=4, train_steps=2, batch_size=8,
        eval_games=4, eval_simulations=4,
    )
    assert result["match_result"]["n_games"] == 4
