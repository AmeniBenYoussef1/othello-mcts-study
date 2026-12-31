import csv
import json

import pytest

import eval.experiment as experiment
from engine.othello import Othello
from eval.openings import generate_openings, save_openings
from eval.tournament import play_opening
import run_step3

GAME = Othello(n=6)
UCT = {"type": "UCT", "c": 1.0, "n_simulations": 8}
GRAVE = {"type": "GRAVE", "ref": 5, "bias": 0.01, "n_simulations": 8}


def _without_time(rows):
    return [{k: v for k, v in row.items() if not k.startswith("time_")} for row in rows]


def test_parallel_match_gives_the_same_games_as_one_process():
    openings = generate_openings(GAME, 4, seed=0)
    one = experiment.play_settings(GRAVE, UCT, openings, seed=1, processes=1)
    two = experiment.play_settings(GRAVE, UCT, openings, seed=1, processes=2)
    assert _without_time(one["games"]) == _without_time(two["games"])


def test_a_game_does_not_depend_on_the_games_played_before():
    openings = generate_openings(GAME, 3, seed=0)
    match = experiment.play_settings(GRAVE, UCT, openings, seed=1)
    a, b = experiment.make_agent(GAME, GRAVE), experiment.make_agent(GAME, UCT)
    alone = play_opening(GAME, a, b, 2, openings[2], seed=1)
    assert _without_time(alone) == _without_time(match["games"][4:])
    assert len({row["seed"] for row in match["games"]}) == 6


def test_timed_match_refuses_several_processes():
    with pytest.raises(ValueError, match="one process"):
        experiment.play_settings({"type": "UCT", "time_limit": 0.1}, UCT, [()], processes=2)


@pytest.fixture
def match(tmp_path):
    openings_file = str(tmp_path / "openings.csv")
    save_openings(generate_openings(GAME, 2, seed=0), openings_file)
    path = tmp_path / "games" / "match.csv"

    def run(settings_a=GRAVE, commit="abc"):
        return experiment.run_match(str(path), settings_a, UCT, openings_file, 1, 1, commit)

    return path, run


def test_finished_match_is_not_replayed_or_duplicated(match, monkeypatch):
    path, run = match
    first = run()
    content = path.read_bytes()

    def fail(*args, **kwargs):
        raise AssertionError("the match was played again")

    monkeypatch.setattr(experiment, "play_settings", fail)
    again = run(commit="later commit")
    assert path.read_bytes() == content
    assert again["pair_scores"] == first["pair_scores"]
    for _ in range(2):  # the summary is rebuilt, never extended
        assert len(experiment.write_summary(str(path.parent.parent))) == 1


def test_interrupted_match_is_played_again_completely(match):
    path, run = match
    path.parent.mkdir()
    (path.parent / "match.csv.tmp").write_text("partial file left by a stopped run")
    assert run()["n_games"] == 4
    with open(path, newline="") as f:
        assert len(list(csv.DictReader(f))) == 4


def test_saved_file_contains_settings_and_commit(match):
    path, run = match
    run()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            assert json.loads(row["settings_a"]) == GRAVE
            assert json.loads(row["settings_b"]) == UCT
            assert row["commit"] == "abc"
            assert row["match_seed"] == "1"


def test_changed_settings_are_not_mixed_with_an_old_file(match):
    _, run = match
    run()
    with pytest.raises(ValueError, match="other settings"):
        run(settings_a={**GRAVE, "bias": 0.5})


def test_tuning_stops_when_the_best_value_is_at_the_edge():
    assert run_step3.best_value("c", {1: 0.4, 2: 0.6, 3: 0.5}, []) == 2
    for rates in ({1: 0.7, 2: 0.6, 3: 0.5}, {1: 0.4, 2: 0.6, 3: 0.7}):
        with pytest.raises(SystemExit):
            run_step3.best_value("c", rates, [])
    assert run_step3.best_value("c", {1: 0.7, 2: 0.6}, ["c"]) == 1
