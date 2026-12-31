"""Check of step 1: two deterministic agents must now play varied games."""

from agents import MinimaxAgent, PositionalAgent
from engine.othello import Othello
from eval.elo import bootstrap_winrate_ci
from eval.openings import load_openings
from eval.tournament import play_match, save_games

OUTPUT = "results/step1_fairness_check.csv"

game = Othello(n=6)
minimax, positional = MinimaxAgent(game, depth=2), PositionalAgent(game)


def report(label, result):
    distinct = len({row["moves"] for row in result["games"]})
    print(f"{label}: {distinct} different games out of {result['n_games']}")


# Before: an empty opening means that every game starts from the same position.
report("without openings", play_match(game, minimax, positional, [()] * 100))

result = play_match(game, minimax, positional, load_openings("results/openings_tuning.csv"))
report("with openings", result)

save_games({("Minimax depth 2", "Positional"): result}, OUTPUT)
win_rate = sum(result["pair_scores"]) / len(result["pair_scores"])
lo, hi = bootstrap_winrate_ci(result["pair_scores"], seed=0)
odd = sum(len(row["moves"].split()) % 2 for row in result["games"])
print(f"Minimax win rate: {win_rate:.3f}, 95% interval [{lo:.3f}, {hi:.3f}]")
print(f"games with an odd number of plies: {odd}")
print(f"saved {OUTPUT}")
