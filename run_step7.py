"""Step 7 (reduced): does a decreasing exploration constant help UCT?

c(t) = c_start - (c_start - c_end) * t / 32, with t the discs placed. Four
pairs are tuned against the best fixed constant on the tuning openings, then
the best pair plays it once on the final openings. 200 simulations per move.
"""

import json

from eval.elo import bootstrap_winrate_ci
from eval.experiment import committed_code_version, run_match, win_rate, write_summary

FOLDER = "results/step7"
PROCESSES = 4
BUDGET = {"n_simulations": 200}
PAIRS = [(0.7, 0.2), (1.0, 0.4), (1.4, 0.2), (2.0, 0.4)]  # (c_start, c_end)


def main():
    commit = committed_code_version()
    with open("results/step3/settings.json") as f:
        fixed = {**json.load(f)["UCT"], **BUDGET}

    def match(stage, pair, openings, seed):
        name = f"{stage}_c_{pair[0]}_to_{pair[1]}_vs_{fixed['c']}"
        adaptive = {"type": "UCT", "c": pair[0], "c_end": pair[1], **BUDGET}
        result = run_match(f"{FOLDER}/games/{name}.csv", adaptive, fixed, openings, seed, PROCESSES, commit)
        write_summary(FOLDER)
        lo, hi = bootstrap_winrate_ci(result["pair_scores"], seed=0)
        print(f"{name}: win rate {win_rate(result):.3f} [{lo:.3f}, {hi:.3f}]", flush=True)
        return win_rate(result)

    rates = {pair: match("tune", pair, "results/openings_tuning.csv", 7) for pair in PAIRS}
    match("final", max(rates, key=rates.get), "results/openings_final.csv", 8)


if __name__ == "__main__":
    main()
