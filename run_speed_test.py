"""Measure the speed of UCT and PUCT and how far they exceed a time limit.

Run it alone, with no other program using the processor. About one minute.
"""

import csv
import platform
import random

import torch

from agents import MCTSAgent
from agents.neural_mcts_agent import NeuralMCTSAgent
from engine.othello import Othello
from model.network import OthelloNet

OUTPUT = "results/step2_speed.csv"
DEVICE = "cpu"
TORCH_THREADS = 1  # UCT uses one processor core, so PUCT gets one as well
DISCS_PLACED = (4, 14, 24)
POSITIONS_PER_STAGE = 3
BUDGETS = [{"n_simulations": 800}, {"time_limit": 0.1}, {"time_limit": 0.5}, {"time_limit": 2.0}]

torch.set_num_threads(TORCH_THREADS)
torch.manual_seed(0)
rng = random.Random(0)
game = Othello(n=6)
# The speed does not depend on how well the network is trained.
network = OthelloNet(n=6, channels=64, n_blocks=5)


def random_position(discs_placed):
    while True:
        state = game.initial_state()
        for _ in range(discs_placed):
            moves = game.legal_move_squares(state)
            if not moves:
                break
            state = game.apply_move(state, rng.choice(moves))
        else:
            if game.legal_moves(state):
                return state


def make_agent(name, budget):
    if name == "UCT":
        return MCTSAgent(game, seed=0, **budget)
    return NeuralMCTSAgent(game, network, device=DEVICE, **budget)


machine = {
    "processor": platform.processor(),
    "system": f"{platform.system()} {platform.release()}",
    "python": platform.python_version(),
    "torch": torch.__version__,
    "device": DEVICE,
    "torch_threads": torch.get_num_threads(),
}
positions = [(d, random_position(d)) for d in DISCS_PLACED for _ in range(POSITIONS_PER_STAGE)]

rows = []
for name in ("UCT", "PUCT 64x5"):
    make_agent(name, {"n_simulations": 200}).choose_move(game, positions[0][1])  # warm-up
    for budget in BUDGETS:
        agent = make_agent(name, budget)
        for discs_placed, state in positions:
            agent.choose_move(game, state)
            limit = budget.get("time_limit")
            rows.append({
                "agent": name,
                "n_simulations": budget.get("n_simulations", ""),
                "time_limit": limit or "",
                "discs_placed": discs_placed,
                "simulations": agent.last_simulations,
                "time": round(agent.last_time, 6),
                "overrun_ms": round(1000 * (agent.last_time - limit), 3) if limit else "",
                **machine,
            })

with open(OUTPUT, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

print(machine)
for name in ("UCT", "PUCT 64x5"):
    mine = [r for r in rows if r["agent"] == name]
    for d in DISCS_PLACED:
        stage = [r for r in mine if r["discs_placed"] == d]
        speed = sum(r["simulations"] for r in stage) / sum(r["time"] for r in stage)
        print(f"{name}, {d} discs placed: {speed:.0f} simulations per second")
    for limit in (0.1, 0.5, 2.0):
        timed = [r for r in mine if r["time_limit"] == limit]
        sims = [r["simulations"] for r in timed]
        print(f"{name}, {limit} s: {min(sims)} to {max(sims)} simulations, "
              f"largest overrun {max(r['overrun_ms'] for r in timed):.1f} ms")
print(f"saved {OUTPUT}")
