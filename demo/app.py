"""OthelloZero app: play, look inside the search, and read the results."""

import csv
import json
import os
import random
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

STYLE_PATH = os.path.join(ROOT, "demo", "style.css")

game = Othello(n=BOARD_SIZE)
ALGORITHMS = ["UCT", "GRAVE"]
if os.path.exists(CHECKPOINT_PATH):
    ALGORITHMS.append("PUCT")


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


def score_html(state, ply):
    black, white = (game.popcount(b) for b in split_colors(state, ply))
    return (f'<div class="scores"><div><div class="disc black"></div><div><b>{black}</b><span>You</span></div></div>'
            f'<div><div class="disc white"></div><div><b>{white}</b><span>AI</span></div></div></div>')


def status_text(state, ply):
    if not game.is_terminal(state):
        return "Your turn: click a marked square."
    black, white = (game.popcount(b) for b in split_colors(state, ply))
    return "You win!" if black > white else "The AI wins." if black < white else "Draw."


def status_html(state, ply):
    return f'<div class="status" role="status">{status_text(state, ply)}</div>'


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
            summary = (f"{algorithm} played <b>{square_name(ai_move)}</b> after "
                       f"{agent.last_simulations} simulations in {agent.last_time:.2f} s.")
    return (state, ply, last_black, last_white, *board_updates(state, ply, last_black, last_white),
            status_html(state, ply), score_html(state, ply), table, summary)


def new_game():
    state = game.initial_state()
    return (state, 0, None, None, *board_updates(state, 0, None, None),
            status_html(state, 0), score_html(state, 0), [], NO_SEARCH)


# --- Results --------------------------------------------------------------- #

def match_label(name):
    """final_puct_vs_uct_200sims -> PUCT vs UCT, 200 sims"""
    first, _, second, budget = name[len("final_"):].split("_")
    return f"{first.upper()} vs {second.upper()}, " + budget.replace("sims", " sims").replace("0.1s", "0.1 s")


def match_order(label):
    """PUCT first, then by budget: time before simulations, small before large."""
    players, budget = label.split(", ")
    amount, unit = budget.split()
    return (["PUCT vs UCT", "PUCT vs GRAVE", "GRAVE vs UCT"].index(players), unit, float(amount))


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


# --- Pages (HTML) ----------------------------------------------------------- #

NO_SEARCH = "Play a move first: this page shows the last search of the AI."


def sample_board():
    """Picture of the home page: a position reached by random legal moves."""
    rng = random.Random(3)
    state, ply = game.initial_state(), 0
    while ply < 16 and game.legal_moves(state):
        state = game.apply_move(state, rng.choice(game.legal_move_squares(state)))
        ply += 1
    black, white = split_colors(state, ply)
    cells = ""
    for sq in range(game.num_squares):
        color = "black" if (black >> sq) & 1 else "white" if (white >> sq) & 1 else None
        cells += f'<div><div class="disc {color}"></div></div>' if color else "<div></div>"
    return f'<div class="mini" aria-hidden="true">{cells}</div>'


def search_html(table, summary):
    """The last search: share of visits on the board, then the list of moves."""
    if not table:
        return f"<h2>Inside the AI</h2><p>{NO_SEARCH}</p>"
    shares = {row[0]: row[2] for row in table}
    cells = ""
    for sq in range(game.num_squares):
        share = shares.get(square_name(sq))
        cells += "<div></div>" if share is None else f'<div class="seen" style="--share:{share:.0%}">{share:.0%}</div>'
    rows = ""
    for i, (move, visits, share, win_rate) in enumerate(table):
        value = "-" if win_rate is None else f"{win_rate:.0%}"
        rows += (f'<tr class="{"best" if i == 0 else ""}"><td>{move}</td>'
                 f'<td style="width:50%"><div class="bar" style="width:{share:.1%}"></div></td>'
                 f"<td>{visits}</td><td>{value}</td></tr>")
    return (f"<h2>Inside the AI</h2><p>{summary} It plays the move it visited most.</p>"
            f'<div class="inside"><div class="mini">{cells}</div><table class="moves">'
            f"<tr><th>Move</th><th>Share of visits</th><th>Visits</th><th>Estimated win rate</th></tr>{rows}</table></div>")


def results_html():
    matches = match_results()
    label = matches.columns[0]
    lines = ""
    for _, m in matches.sort_values(label, key=lambda names: names.map(match_order)).iterrows():
        low, high = m["95% low"], m["95% high"]
        lines += (f'<div class="line {m[label].split()[0].lower()}"><span>{m[label]}</span><div class="track">'
                  f'<i style="left:{low:.1%};width:{high - low:.1%}"></i><u style="left:{m["Win rate"]:.1%}"></u></div>'
                  f'<span><b>{m["Win rate"]:.1%}</b> <small>{low:.0%} to {high:.0%}</small></span></div>')
    big = ""
    for name in ("PUCT vs UCT, 200 sims", "PUCT vs GRAVE, 200 sims"):
        for rate in matches.loc[matches[label] == name, "Win rate"]:
            big += f'<div class="big"><b>{rate:.0%}</b>{name.split(",")[0]}</div>'
    endgames = endgame_results()
    budgets, random_text = "", ""
    for budget in dict.fromkeys(endgames["Simulations"]):
        group = endgames[endgames["Simulations"] == budget]
        if budget == "-":
            random_text = f' A random move is right {group["Best move kept"].iloc[0]:.0%} of the time.'
            continue
        bars = "".join(f'<div class="share {e["Algorithm"].lower()}"><span>{e["Algorithm"]}</span>'
                       f'<div><div class="bar" style="width:{e["Best move kept"]:.1%}"></div></div>'
                       f'<b>{e["Best move kept"]:.1%}</b></div>' for _, e in group.iterrows())
        budgets += f"<div><h3>{budget} simulations</h3>{bars}</div>"
    return (f'<div class="headline"><div><h2>What is learning worth?</h2><p>Win rate of PUCT, the algorithm with a '
            f"neural network, with 200 simulations per move for each player. A draw counts one half.</p></div>{big}</div>"
            f"<h2>Every final match</h2><p>Win rate of the first algorithm. The bar around each point is its 95% interval. "
            f"If it crosses the dashed line, no difference was detected.</p>"
            f'<div class="plot">{lines}<div class="line"><span></span><div class="scale"><span>0%</span><span>50%</span>'
            f"<span>100%</span></div></div></div>"
            f"<h2>Right moves in solved endgames</h2><p>Share of endgames where the chosen move keeps the best possible "
            f'result.{random_text}</p><div class="budgets">{budgets}</div>')


OPPONENTS = {
    "UCT": "Finishes the game at random many times, and explores the moves that win most often.",
    "GRAVE": "Also plays at random, but reuses what it learns about a move wherever that move is played later.",
    "PUCT": "Guided by a neural network that learned by playing against itself.",
}


def opponent_html(name):
    """Card of the home page, with a result read from the CSV files."""
    matches = match_results()
    rates = matches.loc[matches.iloc[:, 0] == f"{name} vs UCT, 200 sims", "Win rate"]
    fact = f"{rates.iloc[0]:.0%} win rate against UCT, with 200 simulations." if len(rates) else "The reference of the study."
    return f'<h3>{name}</h3><p>{OPPONENTS[name]}</p><p class="fact">{fact}</p>'


def make_theme():
    """Colours of the Gradio widgets, the same in light and dark mode."""
    colors = {"body_background_fill": "#12303F", "body_text_color": "#F1F7F4", "body_text_color_subdued": "#B5CCD3",
              "background_fill_primary": "#12303F", "background_fill_secondary": "#214C63",
              "block_background_fill": "#214C63", "block_label_text_color": "#B5CCD3", "block_title_text_color": "#F1F7F4",
              "border_color_primary": "#37647B", "input_background_fill": "#12303F", "color_accent": "#D0E3AB",
              "color_accent_soft": "#37647B", "slider_color": "#71D0C5", "button_secondary_background_fill": "#214C63",
              "button_secondary_text_color": "#F1F7F4"}
    dark = {f"{name}_dark": color for name, color in colors.items() if name != "color_accent"}
    return gr.themes.Base(font=[gr.themes.GoogleFont("Outfit"), "Segoe UI", "sans-serif"]).set(**colors, **dark)


with gr.Blocks(title="OthelloZero") as demo:
    start = game.initial_state()
    state, ply_state = gr.State(start), gr.State(0)
    last_black_state, last_white_state = gr.State(None), gr.State(None)
    search_table, search_summary = gr.State([]), gr.State(NO_SEARCH)

    with gr.Tabs(elem_classes=["nav"]) as tabs:
        with gr.Tab("Home", id="home"):
            with gr.Row(elem_classes=["hero"]):
                with gr.Column():
                    gr.HTML("<h1>Othello<span>Zero</span></h1><p>Play Othello on a 6x6 board against three Monte Carlo "
                            "algorithms. Two know only the rules. One has learned.</p>"
                            "<p>Trap the discs of your opponent between yours to flip them. "
                            "The player with the most discs at the end wins.</p>", padding=False)
                    start_button = gr.Button("Play now", elem_classes=["cta"])
                with gr.Column():
                    gr.HTML(sample_board(), padding=False)
            gr.HTML("<h2>Choose your opponent</h2>", padding=False)
            opponent_buttons = {}
            with gr.Row():
                for name in ALGORITHMS:
                    with gr.Column(elem_classes=["opponent", name.lower()], min_width=240):
                        gr.HTML(opponent_html(name), padding=False)
                        opponent_buttons[name] = gr.Button(f"Play against {name}", elem_classes=["cta"])

        with gr.Tab("Play", id="play"):
            with gr.Row():
                with gr.Column(scale=3, min_width=330):
                    buttons = []
                    with gr.Column(elem_classes=["board"]):
                        gr.HTML('<div class="letters">' + "".join(f"<span>{x}</span>" for x in "ABCDEF") + "</div>", padding=False)
                        for r in range(BOARD_SIZE):
                            with gr.Row(elem_classes=["board-row"]):
                                for c in range(BOARD_SIZE):
                                    label, classes = cell_content(start, 0, r * BOARD_SIZE + c, None, None)
                                    buttons.append(gr.Button(label, elem_classes=classes))
                with gr.Column(scale=2, min_width=300):
                    status = gr.HTML(status_html(start, 0), padding=False)
                    scores = gr.HTML(score_html(start, 0), padding=False)
                    algorithm = gr.Dropdown(ALGORITHMS, value=ALGORITHMS[-1], label="Opponent")
                    seconds = gr.Slider(0.1, 5, value=0.5, step=0.1, label="Thinking time (seconds)")
                    reset = gr.Button("New game", elem_classes=["cta"])

        with gr.Tab("Inside the AI", id="inside"):
            search_view = gr.HTML(search_html([], NO_SEARCH), padding=False)

        with gr.Tab("Results", id="results"):
            gr.HTML(results_html(), padding=False)

    outputs = [state, ply_state, last_black_state, last_white_state, *buttons,
               status, scores, search_table, search_summary]
    inputs = [state, ply_state, last_black_state, last_white_state, algorithm, seconds, search_table, search_summary]
    for sq, button in enumerate(buttons):
        button.click(lambda *args, sq=sq: play(sq, *args), inputs=inputs, outputs=outputs, show_progress_on=status)
    reset.click(new_game, outputs=outputs, show_progress="hidden")
    search_table.change(search_html, [search_table, search_summary], search_view, show_progress="hidden")
    start_button.click(lambda: gr.Tabs(selected="play"), outputs=tabs, show_progress="hidden")
    for name, button in opponent_buttons.items():
        button.click(lambda name=name: (gr.Tabs(selected="play"), name, *new_game()),
                     outputs=[tabs, algorithm, *outputs], show_progress="hidden")

if __name__ == "__main__":
    demo.launch(css_paths=STYLE_PATH, theme=make_theme())
