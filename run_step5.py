"""Step 5: PUCT with the trained network against UCT and GRAVE.

UCT and GRAVE keep the settings chosen in step 3. `c_puct` was not tuned.
Can be stopped and started again: finished matches are not replayed.
"""

import json
import time

from eval.elo import bootstrap_winrate_ci
from eval.experiment import committed_code_version, run_match, win_rate, write_summary

FOLDER = "results/step5"
PROCESSES = 4
C_PUCT = 1.5
TUNING, FINAL, HALF = (f"results/openings_{name}.csv" for name in ("tuning", "final", "final_half"))


def main():
    commit = committed_code_version()
    with open("results/step3/settings.json") as f:
        tuned = json.load(f)
    puct = {"type": "PUCT", "checkpoint": "checkpoint_strong.pt", "c_puct": C_PUCT}
    untrained = {**puct, "checkpoint": "checkpoint_untrained.pt"}

    matches = [
        # name, opponent, budget, openings, seed, processes
        ("trained_vs_untrained_100sims", untrained, {"n_simulations": 100}, TUNING, 3, PROCESSES),
        ("final_puct_vs_uct_200sims", tuned["UCT"], {"n_simulations": 200}, FINAL, 4, PROCESSES),
        ("final_puct_vs_grave_200sims", tuned["GRAVE"], {"n_simulations": 200}, FINAL, 4, PROCESSES),
        ("final_puct_vs_uct_0.1s", tuned["UCT"], {"time_limit": 0.1}, HALF, 4, 1),
        ("final_puct_vs_grave_0.1s", tuned["GRAVE"], {"time_limit": 0.1}, HALF, 4, 1),
    ]
    for name, opponent, budget, openings, seed, processes in matches:
        start = time.time()
        result = run_match(f"{FOLDER}/games/{name}.csv", {**puct, **budget}, {**opponent, **budget},
                           openings, seed, processes, commit)
        write_summary(FOLDER)
        lo, hi = bootstrap_winrate_ci(result["pair_scores"], seed=0)
        print(f"{name}: win rate {win_rate(result):.3f} [{lo:.3f}, {hi:.3f}] "
              f"({time.time() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
