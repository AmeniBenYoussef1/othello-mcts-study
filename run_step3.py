"""Step 3: tune UCT and GRAVE, then compare them.

    python run_step3.py tune     (tuning openings, 200 simulations per move)
    python run_step3.py final    (final openings, settings already fixed)

Both can be stopped and started again: finished matches are not replayed.
If the best value of a setting is the smallest or largest one tested, tuning
stops, so that a value can be added to the list below. To keep such a value
anyway, add for example: --accept-edge c
"""

import argparse
import json
import os
import time

from eval.elo import bootstrap_winrate_ci
from eval.experiment import (
    committed_code_version, physical_cores, run_match, win_rate, write_summary,
)

FOLDER = "results/step3"
SETTINGS_FILE = f"{FOLDER}/settings.json"
PROCESSES = 4

TUNING_OPENINGS = "results/openings_tuning.csv"
TUNING_SEED = 3
TUNING_SIMULATIONS = 200
REFERENCE_C = 1.4
C_VALUES = [0.1, 0.2, 0.4, 0.7, 1.0, 1.4, 2.0]
BIAS_VALUES = [0, 1e-5, 1e-3, 1e-2, 1e-1]
DEFAULT_REF = 50
REF_VALUES = [10, 25, 50, 100]

FINAL_OPENINGS = "results/openings_final.csv"
FINAL_SEED = 4
FINAL_BUDGETS = [
    {"n_simulations": 50}, {"n_simulations": 200}, {"n_simulations": 800},
    {"time_limit": 0.1}, {"time_limit": 0.5},
]


def play(name, settings_a, settings_b, openings, seed, processes, commit):
    start = time.time()
    result = run_match(f"{FOLDER}/games/{name}.csv", settings_a, settings_b,
                       openings, seed, processes, commit)
    write_summary(FOLDER)
    lo, hi = bootstrap_winrate_ci(result["pair_scores"], seed=0)
    print(f"{name}: win rate {win_rate(result):.3f} [{lo:.3f}, {hi:.3f}] "
          f"({time.time() - start:.0f} s)", flush=True)
    return win_rate(result)


def best_value(setting, rates, accepted):
    """Value with the highest win rate. Stop if it is at the edge."""
    best = max(rates, key=rates.get)
    print(f"best {setting}: {best}", flush=True)
    if best in (min(rates), max(rates)) and setting not in accepted:
        raise SystemExit(f"STOP: the best {setting} is at the edge of the values tested")
    return best


def tune(commit, accepted):
    budget = {"n_simulations": TUNING_SIMULATIONS}

    def match(name, a, b):
        return play(name, {**a, **budget}, {**b, **budget}, TUNING_OPENINGS, TUNING_SEED, PROCESSES, commit)

    reference = {"type": "UCT", "c": REFERENCE_C}
    rates = {REFERENCE_C: 0.5}  # the reference against itself
    for c in C_VALUES:
        if c != REFERENCE_C:
            rates[c] = match(f"tune_c_{c}", {"type": "UCT", "c": c}, reference)
    uct = {"type": "UCT", "c": best_value("c", rates, accepted)}

    def grave_rate(ref, bias):
        name = f"tune_grave_ref_{ref}_bias_{bias}_vs_c_{uct['c']}"
        return match(name, {"type": "GRAVE", "ref": ref, "bias": bias}, uct)

    bias = best_value("bias", {b: grave_rate(DEFAULT_REF, b) for b in BIAS_VALUES}, accepted)
    ref = best_value("ref", {r: grave_rate(r, bias) for r in REF_VALUES}, accepted)

    with open(SETTINGS_FILE, "w", newline="\n") as f:
        json.dump({"UCT": uct, "GRAVE": {"type": "GRAVE", "ref": ref, "bias": bias}}, f, indent=2)
        f.write("\n")
    print(f"saved {SETTINGS_FILE}: commit it before the final comparison")


def final(commit):
    if not os.path.exists(SETTINGS_FILE):
        raise SystemExit("run the tuning first")
    with open(SETTINGS_FILE) as f:
        settings = json.load(f)
    for budget in FINAL_BUDGETS:
        timed = "time_limit" in budget
        label = f"{budget['time_limit']}s" if timed else f"{budget['n_simulations']}sims"
        play(f"final_grave_vs_uct_{label}", {**settings["GRAVE"], **budget}, {**settings["UCT"], **budget},
             FINAL_OPENINGS, FINAL_SEED, 1 if timed else PROCESSES, commit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tune", "final"])
    parser.add_argument("--accept-edge", nargs="*", default=[], choices=["c", "bias", "ref"])
    args = parser.parse_args()

    commit_hash = committed_code_version()
    cores = physical_cores()
    print(f"commit {commit_hash}, {cores} physical cores, {PROCESSES} processes", flush=True)
    if PROCESSES >= cores:
        raise SystemExit("PROCESSES must be smaller than the number of physical cores")
    if args.stage == "tune":
        tune(commit_hash, args.accept_edge)
    else:
        final(commit_hash)
