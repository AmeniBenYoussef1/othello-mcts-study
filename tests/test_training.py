import multiprocessing.dummy

import numpy as np
import torch

import run_strong_training as training
from agents.neural_mcts_agent import NeuralMCTSAgent
from engine.othello import Othello
from model.checkpoint import save_checkpoint
from model.network import OthelloNet
from selfplay.replay_buffer import ReplayBuffer
from selfplay.self_play import play_self_play_game

GAME = Othello(n=6)
START = GAME.initial_state()


def _agent(**kwargs):
    torch.manual_seed(0)
    return NeuralMCTSAgent(GAME, OthelloNet(n=6, channels=8, n_blocks=1), **kwargs)


def test_first_simulation_follows_the_largest_prior(monkeypatch):
    for favourite in GAME.legal_move_squares(START):
        agent = _agent(n_simulations=1)
        priors = {m: 0.7 if m == favourite else 0.1 for m in GAME.legal_move_squares(START)}
        original = agent._evaluate
        monkeypatch.setattr(agent, "_evaluate",
                            lambda s, a=original, p=priors: (p, 0.0) if s == START else a(s))
        assert agent.choose_move(GAME, START) == favourite


def test_self_play_depends_only_on_the_seed():
    def policies(seed):
        examples = play_self_play_game(GAME, _agent(n_simulations=8, seed=seed))
        return [e[1].tolist() for e in examples]

    assert policies(1) == policies(1)
    assert policies(1) != policies(2)


def test_replay_buffer_survives_saving_and_loading(tmp_path):
    buffer = ReplayBuffer()
    buffer.add_game(play_self_play_game(GAME, _agent(n_simulations=4, seed=0)), n=6)
    buffer.save(str(tmp_path / "buffer.npz"))
    loaded = ReplayBuffer()
    loaded.load(str(tmp_path / "buffer.npz"))
    assert len(loaded) == len(buffer) > 0
    for (p1, pi1, z1), (p2, pi2, z2) in zip(buffer.buffer, loaded.buffer):
        assert np.array_equal(p1, p2) and np.array_equal(pi1, pi2) and z1 == z2


def test_one_generation_changes_the_network_and_fills_the_buffer():
    config = {**training.CONFIG, "channels": 8, "n_blocks": 1, "games_per_generation": 2,
              "n_simulations": 4, "train_steps": 3, "batch_size": 8}
    torch.manual_seed(0)
    network, buffer = OthelloNet(n=6, channels=8, n_blocks=1), ReplayBuffer()
    before = network.policy_fc.weight.detach().clone()
    with multiprocessing.dummy.Pool(1) as pool:
        losses = training.run_one_generation(pool, network, buffer, 1, config)
    assert len(buffer) > 0 and all(np.isfinite(losses))
    assert not torch.equal(before, network.policy_fc.weight)


def test_experiment_can_build_puct(tmp_path):
    from eval.experiment import make_agent
    path = str(tmp_path / "net.pt")
    save_checkpoint(OthelloNet(n=6, channels=8, n_blocks=1), path, channels=8, n_blocks=1)
    agent = make_agent(GAME, {"type": "PUCT", "checkpoint": path, "c_puct": 1.5, "n_simulations": 5})
    assert agent.choose_move(GAME, START) in GAME.legal_move_squares(START)
    assert agent.last_simulations == 5
