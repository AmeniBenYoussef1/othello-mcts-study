"""Train the network by self-play, in several processes.

    python run_strong_training.py --minutes 60

It can be stopped and started again: the network, the replay buffer and the
generation number are saved after each generation. Each new network is kept
without a selection match, as in AlphaZero (Silver et al., 2018), which
leaves more time for self-play.
"""

import argparse
import csv
import multiprocessing
import os
import random
import subprocess
import time

import torch

from agents.neural_mcts_agent import NeuralMCTSAgent
from engine.othello import Othello
from model.checkpoint import load_checkpoint, save_checkpoint
from model.network import OthelloNet
from model.train import train_on_buffer
from selfplay.replay_buffer import ReplayBuffer
from selfplay.self_play import play_self_play_game

CHECKPOINT = "checkpoint_strong.pt"
UNTRAINED = "checkpoint_untrained.pt"
BUFFER = "replay_buffer.npz"
LOG = "results/step4/training_log.csv"

SEED = 4
CONFIG = {
    "channels": 32,
    "n_blocks": 3,
    "games_per_generation": 60,
    "n_simulations": 100,
    "temperature_moves": 10,
    "train_steps": 200,
    "batch_size": 128,
    "lr": 1e-3,
    "processes": 5,
}


def seed_for(*parts):
    """A seed that depends only on the generation and game numbers."""
    return random.Random("-".join(map(str, (SEED, *parts)))).getrandbits(32)


def self_play_task(task):
    weights, config, seed = task
    torch.set_num_threads(1)
    game = Othello(n=6)
    network = OthelloNet(n=6, channels=config["channels"], n_blocks=config["n_blocks"])
    network.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    agent = NeuralMCTSAgent(game, network, n_simulations=config["n_simulations"], seed=seed)
    return play_self_play_game(game, agent, temperature_moves=config["temperature_moves"])


def run_one_generation(pool, network, buffer, generation, config):
    """Self-play, then training. Return the last policy and value losses."""
    weights = {k: v.numpy() for k, v in network.state_dict().items()}
    tasks = [(weights, config, seed_for(generation, i)) for i in range(config["games_per_generation"])]
    for examples in pool.map(self_play_task, tasks, chunksize=1):
        buffer.add_game(examples, n=6)
    random.seed(seed_for(generation, "training"))
    history = train_on_buffer(network, buffer, n_steps=config["train_steps"],
                              batch_size=config["batch_size"], lr=config["lr"])
    last = history[-50:]
    return [sum(h[i] for h in last) / len(last) for i in (0, 1)]


def main(minutes):
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    torch.manual_seed(SEED)
    buffer = ReplayBuffer()
    sizes = {"channels": CONFIG["channels"], "n_blocks": CONFIG["n_blocks"]}
    if os.path.exists(CHECKPOINT):
        network, payload = load_checkpoint(CHECKPOINT)
        buffer.load(BUFFER)
        generation = payload["generation"]
        print(f"resuming after generation {generation}, {len(buffer)} examples", flush=True)
    else:
        network, generation = OthelloNet(n=6, **sizes), 0
        save_checkpoint(network, UNTRAINED, **sizes, extra={"generation": 0})
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        with open(LOG, "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerow(
                ["generation", "seconds", "games", "buffer", "policy_loss", "value_loss", "commit", *CONFIG])
    network.eval()

    end = time.time() + 60 * minutes
    with multiprocessing.Pool(CONFIG["processes"]) as pool:
        while time.time() < end:
            start = time.time()
            generation += 1
            policy_loss, value_loss = run_one_generation(pool, network, buffer, generation, CONFIG)
            buffer.save(BUFFER)
            save_checkpoint(network, CHECKPOINT + ".tmp", **sizes, extra={"generation": generation})
            os.replace(CHECKPOINT + ".tmp", CHECKPOINT)
            row = [generation, round(time.time() - start, 1), CONFIG["games_per_generation"], len(buffer),
                   round(policy_loss, 4), round(value_loss, 4), commit, *CONFIG.values()]
            with open(LOG, "a", newline="") as f:
                csv.writer(f, lineterminator="\n").writerow(row)
            print(*row[:6], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=60)
    main(parser.parse_args().minutes)
