"""OthelloZero app: play, look inside the search, and read the results."""

import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import gradio as gr
import pandas as pd

from agents import GraveAgent, MCTSAgent
from agents.neural_mcts_agent import NeuralMCTSAgent
from engine.othello import Othello
from model.checkpoint import load_checkpoint

BOARD_SIZE = 6
CHECKPOINT_PATH = os.environ.get("OTHELLOZERO_CHECKPOINT", os.path.join(ROOT, "checkpoint_strong.pt"))

BOARD_CSS = """
.score-card {
    text-align: center; padding: 14px; border-radius: 10px;
    font-size: 22px; font-weight: 700;
}
.score-black { background: #111111 !important; color: #f5f5f5 !important; border: 2px solid #2dd4bf; }
.score-white { background: #f5f5f5 !important; color: #111111 !important; border: 2px solid #d4d4d4; }
.status-bar {
    text-align: center !important; padding: 10px !important; border-radius: 8px !important;
    background: #1a1a1a !important; color: #eee !important; font-weight: 600 !important;
}
/* Gradio puts the class on a box and on the text inside it. */
.score-card .score-card, .status-bar .status-bar { border: none !important; padding: 0 !important; }
.score-black *, .status-bar * { color: #f5f5f5 !important; }
.score-white * { color: #111111 !important; }
.board { gap: 0px !important; }
.board-row { gap: 0px !important; justify-content: center !important; }
.cell {
    min-width: 64px !important; width: 64px !important; height: 64px !important; max-width: 64px !important;
    font-size: 34px !important; padding: 0 !important; border-radius: 0 !important;
    background: #e8c547 !important; border: 1px solid #b89530 !important;
}
.cell-black {
    color: #111111 !important;
    text-shadow: -2px -2px 3px rgba(255,255,255,0.25), 2px 2px 4px rgba(0,0,0,0.6) !important;
}
.cell-white {
    color: #fdfdfd !important;
    text-shadow: -2px -2px 3px rgba(255,255,255,0.9), 2px 2px 4px rgba(0,0,0,0.4) !important;
}
.cell-legal {
    background: #f3dd84 !important; color: #a5842a !important; font-size: 16px !important;
}
.cell-legal:hover { background: #f7e6a0 !important; }
.cell-last-black { box-shadow: inset 0 0 0 4px #38bdf8 !important; }
.cell-last-white { box-shadow: inset 0 0 0 4px #c084fc !important; }
"""

game = Othello(n=BOARD_SIZE)
ALGORITHMS = ["UCT", "GRAVE"]
if os.path.exists(CHECKPOINT_PATH):
    ALGORITHMS.append("PUCT")
MOVE_COLUMNS = ["Move", "Visits", "Share of visits", "Estimated win rate"]


def make_agent(algorithm, seconds):
    if algorithm == "PUCT":
        return NeuralMCTSAgent(game, load_checkpoint(CHECKPOINT_PATH)[0], time_limit=seconds)
    with open(os.path.join(ROOT, "results", "step3", "settings.json")) as f:
        settings = json.load(f)[algorithm]
    options = {k: v for k, v in settings.items() if k != "type"}
    return {"UCT": MCTSAgent, "GRAVE": GraveAgent}[algorithm](game, time_limit=seconds, **options)


def square_name(sq):
    return "pass" if sq == -1 else "ABCDEF"[sq % BOARD_SIZE] + str(sq // BOARD_SIZE + 1)


def move_table(agent, algorithm):
    """Visits and value of each move at the root of the last search."""
    rows = []
    for move, child in agent.last_root.children.items():
        if not child.visits:
            win_rate = None
        elif algorithm == "PUCT":
            win_rate = round((1 - child.q) / 2, 3)  # values go from -1 to 1
        else:
            win_rate = round(1 - child.wins / child.visits, 3)
        rows.append([square_name(move), child.visits,
                     round(child.visits / agent.last_simulations, 3), win_rate])
    return sorted(rows, key=lambda row: -row[1])


# --- Game ------------------------------------------------------------------ #
# `ply` counts moves and passes: Black (the human) plays when it is even.

def split_colors(state, ply):
    a, b, _ = state
    return (a, b) if ply % 2 == 0 else (b, a)


def cell_content(state, ply, sq, last_black, last_white):
    black_bits, white_bits = split_colors(state, ply)
    classes = ["cell"]
    label = ""
    if (black_bits >> sq) & 1:
        label, classes = "⚫", classes + ["cell-black"]
    elif (white_bits >> sq) & 1:
        label, classes = "⚪", classes + ["cell-white"]
    elif ply % 2 == 0 and sq in game.legal_move_squares(state):
        label, classes = "•", classes + ["cell-legal"]
    if sq == last_black:
        classes.append("cell-last-black")
    if sq == last_white:
        classes.append("cell-last-white")
    return label, classes


def board_updates(state, ply, last_black, last_white):
    updates = []
    for sq in range(game.num_squares):
        label, classes = cell_content(state, ply, sq, last_black, last_white)
        updates.append(gr.update(value=label, elem_classes=classes))
    return updates


def score_text(state, ply):
    black_bits, white_bits = split_colors(state, ply)
    return f"Black (you): {game.popcount(black_bits)}", f"White (AI): {game.popcount(white_bits)}"


def status_text(state, ply):
    if not game.is_terminal(state):
        return "Your turn (Black): click a marked square."
    black, white = (game.popcount(b) for b in split_colors(state, ply))
    return "You win!" if black > white else "The AI wins." if black < white else "Draw."


def advance_to_human(state, ply, agent):
    """Play passes and AI moves until the human can move or the game ends.
    Return the state, the ply and the last AI move (None if it did not play).
    """
    ai_move = None
    while not game.is_terminal(state):
        if not game.legal_moves(state):
            state = game.apply_pass(state)
        elif ply % 2 == 1:
            ai_move = agent.choose_move(game, state)
            state = game.apply_move(state, ai_move)
        else:
            break
        ply += 1
    return state, ply, ai_move


def play(sq, state, ply, last_black, last_white, algorithm, seconds, table, summary):
    if not game.is_terminal(state) and sq in game.legal_move_squares(state):
        agent = make_agent(algorithm, seconds)
        state, ply, ai_move = advance_to_human(game.apply_move(state, sq), ply + 1, agent)
        last_black = sq
        if ai_move is not None:
            last_white = ai_move
            table = move_table(agent, algorithm)
            summary = (f"{algorithm} played **{square_name(ai_move)}** after "
                       f"{agent.last_simulations} simulations in {agent.last_time:.2f} s.")
    return (state, ply, last_black, last_white, *board_updates(state, ply, last_black, last_white),
            status_text(state, ply), *score_text(state, ply), table, summary)


def new_game():
    state = game.initial_state()
    return (state, 0, None, None, *board_updates(state, 0, None, None),
            status_text(state, 0), *score_text(state, 0), [], NO_SEARCH)


# --- Results --------------------------------------------------------------- #

def match_label(name):
    """final_puct_vs_uct_200sims -> PUCT vs UCT, 200 sims"""
    first, _, second, budget = name[len("final_"):].split("_")
    return f"{first.upper()} vs {second.upper()}, " + budget.replace("sims", " sims").replace("0.1s", "0.1 s")


def match_results():
    """Final matches of steps 3 and 5, read from the CSV files."""
    rows = []
    for step in ("step3", "step5"):
        path = os.path.join(ROOT, "results", step, "summary.csv")
        if os.path.exists(path):
            with open(path, newline="") as f:
                rows += [r for r in csv.DictReader(f) if r["match"].startswith("final_")]
    return pd.DataFrame([{
        "Match (first against second)": match_label(r["match"]),
        "Games": int(r["games"]), "Win rate": float(r["win_rate_a"]),
        "95% low": float(r["ci_low"]), "95% high": float(r["ci_high"]),
    } for r in rows], columns=["Match (first against second)", "Games", "Win rate", "95% low", "95% high"])


def endgame_results():
    columns = ["Algorithm", "Simulations", "Best move kept", "95% low", "95% high"]
    path = os.path.join(ROOT, "results", "step6", "summary.csv")
    if not os.path.exists(path):
        return pd.DataFrame(columns=columns)
    with open(path, newline="") as f:
        return pd.DataFrame([[r["agent"], r["n_simulations"] or "-", float(r["optimal_share"]),
                              float(r["ci_low"]), float(r["ci_high"])] for r in csv.DictReader(f)], columns=columns)


NO_SEARCH = "Play a move first: this tab shows the last search of the AI."

with gr.Blocks(title="OthelloZero") as demo:
    gr.Markdown("# OthelloZero: Monte Carlo search in 6x6 Othello")
    start = game.initial_state()
    state, ply_state = gr.State(start), gr.State(0)
    last_black_state, last_white_state = gr.State(None), gr.State(None)

    with gr.Tab("Play"):
        with gr.Row():
            algorithm = gr.Dropdown(ALGORITHMS, value=ALGORITHMS[-1], label="Algorithm")
            seconds = gr.Slider(0.1, 5, value=0.5, step=0.1, label="Thinking time (seconds)")
        with gr.Row():
            black_score = gr.Markdown(score_text(start, 0)[0], elem_classes=["score-card", "score-black"])
            white_score = gr.Markdown(score_text(start, 0)[1], elem_classes=["score-card", "score-white"])
        status = gr.Markdown(status_text(start, 0), elem_classes=["status-bar"])
        buttons = []
        with gr.Column(elem_classes=["board"]):
            for r in range(BOARD_SIZE):
                with gr.Row(elem_classes=["board-row"]):
                    for c in range(BOARD_SIZE):
                        label, classes = cell_content(start, 0, r * BOARD_SIZE + c, None, None)
                        buttons.append(gr.Button(label, elem_classes=classes))
        reset = gr.Button("New game")

    with gr.Tab("Inside the AI"):
        search_summary = gr.Markdown(NO_SEARCH)
        search_table = gr.Dataframe(headers=MOVE_COLUMNS, value=[], interactive=False)

    with gr.Tab("Results"):
        gr.Markdown("Win rate of the first algorithm (a draw counts 0.5). 0.5 means equal strength.")
        gr.BarPlot(match_results(), x="Match (first against second)", y="Win rate", y_lim=[0, 1],
                   x_label_angle=-40, height=380)
        gr.Dataframe(match_results(), interactive=False)
        gr.Markdown("Share of solved endgames where the chosen move keeps the best outcome.")
        gr.Dataframe(endgame_results(), interactive=False)

    outputs = [state, ply_state, last_black_state, last_white_state, *buttons,
               status, black_score, white_score, search_table, search_summary]
    inputs = [state, ply_state, last_black_state, last_white_state, algorithm, seconds, search_table, search_summary]
    for sq, button in enumerate(buttons):
        button.click(lambda *args, sq=sq: play(sq, *args), inputs=inputs, outputs=outputs)
    reset.click(new_game, outputs=outputs)

if __name__ == "__main__":
    demo.launch(css=BOARD_CSS)
