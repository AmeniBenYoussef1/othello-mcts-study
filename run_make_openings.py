"""Create the two opening sets used by all experiments."""

import os

from engine.othello import Othello
from eval.openings import generate_openings, save_openings

game = Othello(n=6)
final = generate_openings(game, 200, seed=2026)
tuning = generate_openings(game, 100, seed=2027, exclude=final)

os.makedirs("results", exist_ok=True)
save_openings(final, "results/openings_final.csv")
save_openings(tuning, "results/openings_tuning.csv")
# Every second final opening, for the slowest matches of step 5.
save_openings(final[::2], "results/openings_final_half.csv")
print(f"saved {len(final)} final openings and {len(tuning)} tuning openings")
