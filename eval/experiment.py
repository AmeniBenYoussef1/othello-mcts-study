"""Run matches described by settings, save them, and resume after a stop.

An agent is described by a dict such as
{"type": "UCT", "c": 1.4, "n_simulations": 200}. Each match has one CSV file
holding its games, all settings and the commit of the code.
"""

import csv
import json
import multiprocessing
import os
import platform
import subprocess

from agents import GraveAgent, MCTSAgent
from engine.othello import Othello
from eval.elo import bootstrap_winrate_ci, elo_diff_from_winrate
from eval.openings import load_openings
from eval.tournament import CSV_FIELDS, play_opening, summarise

AGENT_TYPES = {"UCT": MCTSAgent, "GRAVE": GraveAgent}  # PUCT: see make_agent
MATCH_FIELDS = ["settings_a", "settings_b", "openings_file", "match_seed"]
RUN_FIELDS = ["commit", "processes", "machine"]


def make_agent(game, settings):
    options = {k: v for k, v in settings.items() if k != "type"}
    if settings["type"] == "PUCT":
        # Imported here so that UCT and GRAVE runs do not need torch.
        import torch
        from agents.neural_mcts_agent import NeuralMCTSAgent
        from model.checkpoint import load_checkpoint
        torch.set_num_threads(1)  # one core, like UCT and GRAVE
        network, _ = load_checkpoint(options.pop("checkpoint"))
        return NeuralMCTSAgent(game, network, **options)
    return AGENT_TYPES[settings["type"]](game, **options)


def physical_cores():
    if platform.system() == "Windows":
        command = "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"
        out = subprocess.run(["powershell", "-NoProfile", "-Command", command],
                             capture_output=True, text=True, check=True)
        return int(out.stdout)
    return max(1, os.cpu_count() // 2)  # rough guess on other systems


def committed_code_version():
    """Hash of the current commit. Refuse to run code that is not committed,
    because the hash would then not describe what was really run.
    """
    changed = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all", "--",
         "*.py", "results/openings_*.csv", "results/*/settings.json", "*.pt"],
        capture_output=True, text=True, check=True).stdout
    if changed:
        raise SystemExit("commit these files first:\n" + changed)
    return subprocess.run(["git", "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


# --- Playing, in one or several processes --------------------------------- #

_worker = {}


def _start_worker(settings_a, settings_b, seed):
    game = Othello(n=6)
    _worker.update(game=game, a=make_agent(game, settings_a), b=make_agent(game, settings_b), seed=seed)


def _play_one(task):
    opening_id, opening = task
    return play_opening(_worker["game"], _worker["a"], _worker["b"], opening_id, opening, _worker["seed"])


def play_settings(settings_a, settings_b, openings, seed=0, processes=1):
    """Like play_match, but from settings. Several processes give the same
    games as one, and are refused when an agent has a time limit.
    """
    timed = "time_limit" in settings_a or "time_limit" in settings_b
    if timed and processes > 1:
        raise ValueError("matches with a time limit must use one process")
    tasks = list(enumerate(openings))
    if processes == 1:
        _start_worker(settings_a, settings_b, seed)
        pairs = [_play_one(task) for task in tasks]
    else:
        with multiprocessing.Pool(processes, _start_worker, (settings_a, settings_b, seed)) as pool:
            pairs = pool.map(_play_one, tasks, chunksize=1)  # keeps the order
    return summarise([row for pair in pairs for row in pair])


# --- Saving and resuming --------------------------------------------------- #

def load_match(path):
    with open(path, newline="") as f:
        return summarise(list(csv.DictReader(f)))


def run_match(path, settings_a, settings_b, openings_file, seed, processes, commit):
    """Play a match and save it, or load it if it is already finished."""
    match = {
        "settings_a": json.dumps(settings_a, sort_keys=True),
        "settings_b": json.dumps(settings_b, sort_keys=True),
        "openings_file": openings_file,
        "match_seed": str(seed),
    }
    if os.path.exists(path):
        result = load_match(path)
        saved = {k: result["games"][0][k] for k in MATCH_FIELDS}
        if saved != match:
            raise ValueError(f"{path} was made with other settings: {saved}")
        return result

    result = play_settings(settings_a, settings_b, load_openings(openings_file), seed, processes)
    run = {"commit": commit, "processes": processes,
           "machine": f"{platform.processor()}, Python {platform.python_version()}"}
    # The file gets its final name only once complete, so a stopped run never
    # leaves a partial match that looks finished.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", newline="") as f:
        fields = [k for k in CSV_FIELDS if k not in ("agent_a", "agent_b")]
        writer = csv.DictWriter(f, fields + MATCH_FIELDS + RUN_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in result["games"]:
            writer.writerow({**row, **match, **run})
    os.replace(path + ".tmp", path)
    return load_match(path)


def win_rate(result):
    return sum(result["pair_scores"]) / len(result["pair_scores"])


def _per_move(result, column, side):
    searches = sum(int(row[f"searches_{side}"]) for row in result["games"])
    return sum(float(row[f"{column}_{side}"]) for row in result["games"]) / searches


def write_summary(folder):
    """Rebuild summary.csv from the finished matches (one line per match)."""
    rows = []
    for name in sorted(os.listdir(os.path.join(folder, "games"))):
        if not name.endswith(".csv"):
            continue
        result = load_match(os.path.join(folder, "games", name))
        rate = win_rate(result)
        lo, hi = bootstrap_winrate_ci(result["pair_scores"], seed=0)
        first = result["games"][0]
        rows.append({
            "match": name[:-4],
            "games": result["n_games"],
            "wins_a": result["wins_a"], "wins_b": result["wins_b"], "draws": result["draws"],
            "win_rate_a": round(rate, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
            "elo_diff": round(elo_diff_from_winrate(rate), 1),
            "sims_per_move_a": round(_per_move(result, "simulations", "a"), 1),
            "sims_per_move_b": round(_per_move(result, "simulations", "b"), 1),
            "seconds_per_move_a": round(_per_move(result, "time", "a"), 4),
            "seconds_per_move_b": round(_per_move(result, "time", "b"), 4),
            **{k: first[k] for k in MATCH_FIELDS + RUN_FIELDS},
        })
    with open(os.path.join(folder, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows
