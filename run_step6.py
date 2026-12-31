"""Step 6: how often does each algorithm keep the best outcome in endgames?

Positions come from random games and have 8 to 12 empty squares. Only
positions where some moves are best and others are not are kept.
"""

import csv
import json
import os
import random

from engine.othello import Othello
from eval.elo import bootstrap_winrate_ci
from eval.experiment import committed_code_version, make_agent
from eval.solver import move_values

FOLDER = "results/step6"
SEED = 6
EMPTY_SQUARES = (8, 9, 10, 11, 12)
POSITIONS_PER_SIZE = 40
BUDGETS = (50, 200, 800)


def random_position(game, empties, rng):
    """A position with `empties` empty squares, or None if the game ends."""
    state = game.initial_state()
    while not game.is_terminal(state):
        moves = game.legal_move_squares(state)
        if game.num_squares - game.popcount(state[0] | state[1]) == empties and moves:
            return state
        state = game.apply_move(state, rng.choice(moves)) if moves else game.apply_pass(state)
    return None


def make_positions(game, per_size, seed=SEED):
    rng = random.Random(seed)
    positions, seen = [], set()
    for empties in EMPTY_SQUARES:
        kept = 0
        while kept < per_size:
            state = random_position(game, empties, rng)
            if state is None or state[:2] in seen:
                continue
            values = move_values(game, state)
            if len(set(values.values())) > 1:
                seen.add(state[:2])
                positions.append((empties, state, values))
                kept += 1
    return positions


def main():
    commit = committed_code_version()
    game = Othello(n=6)
    with open("results/step3/settings.json") as f:
        agents = json.load(f)
    agents["PUCT"] = {"type": "PUCT", "checkpoint": "checkpoint_strong.pt", "c_puct": 1.5}
    positions = make_positions(game, POSITIONS_PER_SIZE)
    print(f"{len(positions)} positions solved", flush=True)

    rows, summary = [], []

    def add(name, settings, budget, chosen_scores):
        rate = sum(chosen_scores) / len(chosen_scores)
        lo, hi = bootstrap_winrate_ci(chosen_scores, seed=0)
        summary.append({"agent": name, "n_simulations": budget, "positions": len(chosen_scores),
                        "optimal_share": round(rate, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                        "settings": settings, "commit": commit})
        print(f"{name} {budget}: {rate:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)

    # Exact expected score of a player choosing uniformly at random.
    add("Random", "", "", [sum(v == max(vs.values()) for v in vs.values()) / len(vs) for _, _, vs in positions])
    for budget in BUDGETS:
        for name, settings in agents.items():
            agent = make_agent(game, {**settings, "n_simulations": budget})
            scores = []
            for i, (empties, state, values) in enumerate(positions):
                agent.reseed(random.Random(f"{SEED}-{i}").getrandbits(32))
                move = agent.choose_move(game, state)
                scores.append(float(values[move] == max(values.values())))
                rows.append({"position": i, "empties": empties, "me": state[0], "opp": state[1],
                             "values": json.dumps(values), "agent": name, "n_simulations": budget,
                             "move": move, "optimal": int(scores[-1])})
            add(name, json.dumps(settings, sort_keys=True), budget, scores)

    os.makedirs(FOLDER, exist_ok=True)
    for path, data in ((f"{FOLDER}/decisions.csv", rows), (f"{FOLDER}/summary.csv", summary)):
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, data[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    main()
