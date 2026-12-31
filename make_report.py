"""Build docs/report.html and docs/report.pdf.

The text is in docs/report_template.html. Every {{...}} in it is replaced by a
number, table or figure computed here from the CSV files of results/. The
build stops if a result is missing. The PDF is printed by Chrome or Edge.
"""

import csv
import json
import os
import re
import subprocess

from eval.elo import fit_bradley_terry

ALGORITHMS = {"UCT": "#257de0", "GRAVE": "#f47230", "PUCT": "#00b894"}
BROWSERS = [
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
]


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


MATCHES = {r["match"]: r for step in ("step3", "step5", "step7") for r in read(f"results/{step}/summary.csv")}
ENDGAMES = {(r["agent"], r["n_simulations"]): r for r in read("results/step6/summary.csv")}
TRAINING = read("results/step4/training_log.csv")


def percent(x):
    return f"{100 * float(x):.1f}%"


def rate(row, key="win_rate_a"):
    return f"{percent(row[key])} [{percent(row['ci_low'])}, {percent(row['ci_high'])}]"


def match_table(*names):
    body = "".join(
        f"<tr><td>{label}</td><td>{MATCHES[m]['games']}</td>"
        f"<td>{MATCHES[m]['wins_a']} / {MATCHES[m]['draws']} / {MATCHES[m]['wins_b']}</td>"
        f"<td>{rate(MATCHES[m])}</td><td>{float(MATCHES[m]['elo_diff']):+.0f}</td></tr>"
        for m, label in names)
    return ("<table><tr><th>Match</th><th>Games</th><th>Won / drawn / lost</th>"
            f"<th>Win rate [95% interval]</th><th>Elo gap</th></tr>{body}</table>")


FINAL_MATCHES = [
    ("final_grave_vs_uct_50sims", "GRAVE against UCT, 50 simulations"),
    ("final_grave_vs_uct_200sims", "GRAVE against UCT, 200 simulations"),
    ("final_grave_vs_uct_800sims", "GRAVE against UCT, 800 simulations"),
    ("final_grave_vs_uct_0.1s", "GRAVE against UCT, 0.1 s"),
    ("final_puct_vs_uct_200sims", "PUCT against UCT, 200 simulations"),
    ("final_puct_vs_uct_0.1s", "PUCT against UCT, 0.1 s"),
    ("final_puct_vs_grave_200sims", "PUCT against GRAVE, 200 simulations"),
    ("final_puct_vs_grave_0.1s", "PUCT against GRAVE, 0.1 s"),
]


def text(x, y, content, anchor="start", colour="#52525b", size=12):
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{colour}" font-size="{size}">{content}</text>'


def match_figure():
    """Win rate of the first algorithm, with its interval, for each match."""
    left, width, row = 250, 330, 26
    height = row * len(FINAL_MATCHES)

    def x(v):
        return left + width * float(v)

    parts = []
    for v in (0, 0.25, 0.5, 0.75, 1):
        dark = v == 0.5
        parts.append(f'<line x1="{x(v)}" x2="{x(v)}" y1="0" y2="{height}" stroke="{"#71717a" if dark else "#e4e4e7"}"/>')
        parts.append(text(x(v), height + 16, f"{v:.0%}", "middle"))
    for i, (m, label) in enumerate(FINAL_MATCHES):
        r, y = MATCHES[m], row * (i + 0.5)
        parts.append(text(left - 14, y + 4, label, "end", "#18181b"))
        parts.append(f'<line x1="{x(r["ci_low"])}" x2="{x(r["ci_high"])}" y1="{y}" y2="{y}" stroke="#257de0" stroke-width="2"/>')
        parts.append(f'<circle cx="{x(r["win_rate_a"])}" cy="{y}" r="4.5" fill="#257de0"/>')
        parts.append(text(left + width + 14, y + 4, percent(r["win_rate_a"]), "start", "#18181b"))
    return f'<svg viewBox="0 0 650 {height + 24}">{"".join(parts)}</svg>'


def endgame_figure():
    """Share of best moves for each algorithm and budget."""
    left, width, height = 50, 440, 200
    budgets = ["50", "200", "800"]
    low = 0.4

    def x(i):
        return left + 30 + i * (width - 60) / 2

    def y(v):
        return height * (1 - (float(v) - low) / (1 - low))

    parts = []
    for v in (0.4, 0.6, 0.8, 1.0):
        parts.append(f'<line x1="{left}" x2="{left + width}" y1="{y(v)}" y2="{y(v)}" stroke="#e4e4e7"/>')
        parts.append(text(left - 8, y(v) + 4, f"{v:.0%}", "end"))
    chance = ENDGAMES["Random", ""]["optimal_share"]
    parts.append(f'<line x1="{left}" x2="{left + width}" y1="{y(chance)}" y2="{y(chance)}" stroke="#71717a" stroke-dasharray="4 4"/>')
    parts.append(text(left + width + 8, y(chance) + 4, "random move"))
    for k, (name, colour) in enumerate(ALGORITHMS.items()):
        points = [(x(i) + 7 * (k - 1), ENDGAMES[name, b]) for i, b in enumerate(budgets)]
        line = " ".join(f"{px},{y(r['optimal_share'])}" for px, r in points)
        parts.append(f'<polyline points="{line}" fill="none" stroke="{colour}" stroke-width="2"/>')
        for px, r in points:
            parts.append(f'<line x1="{px}" x2="{px}" y1="{y(r["ci_low"])}" y2="{y(r["ci_high"])}" stroke="{colour}" stroke-width="1.5"/>')
            parts.append(f'<circle cx="{px}" cy="{y(r["optimal_share"])}" r="4.5" fill="{colour}" stroke="#fff" stroke-width="1.5"/>')
        parts.append(f'<circle cx="{left + 40 + 90 * k}" cy="{-16}" r="4.5" fill="{colour}"/>')
        parts.append(text(left + 50 + 90 * k, -12, name, "start", "#18181b"))
    for i, b in enumerate(budgets):
        parts.append(text(x(i), height + 18, f"{b} simulations", "middle"))
    return f'<svg viewBox="0 -28 600 {height + 54}">{"".join(parts)}</svg>'


def endgame_table():
    body = "".join(
        f"<tr><td>{name}</td>" + "".join(f"<td>{rate(ENDGAMES[name, b], 'optimal_share')}</td>" for b in ("50", "200", "800")) + "</tr>"
        for name in ALGORITHMS)
    return f"<table><tr><th>Algorithm</th><th>50 simulations</th><th>200 simulations</th><th>800 simulations</th></tr>{body}</table>"


def elo_table():
    """Bradley-Terry ratings from the three matches of each budget, UCT = 0."""
    body = ""
    for budget, label in (("200sims", "200 simulations"), ("0.1s", "0.1 s")):
        pairs = {}
        for a, b in (("GRAVE", "UCT"), ("PUCT", "UCT"), ("PUCT", "GRAVE")):
            r = MATCHES[f"final_{a.lower()}_vs_{b.lower()}_{budget}"]
            pairs[a, b] = {k: int(r[k]) for k in ("wins_a", "wins_b", "draws")}
        elo = fit_bradley_terry(pairs)
        body += f"<tr><td>{label}</td>" + "".join(f"<td>{elo[n] - elo['UCT']:+.0f}</td>" for n in ALGORITHMS) + "</tr>"
    return "<table><tr><th>Budget</th>" + "".join(f"<th>{n}</th>" for n in ALGORITHMS) + f"</tr>{body}</table>"


def tuning_table(step, prefix):
    """All values tested for some settings, in the order of the values."""
    rows = []
    for r in read(f"results/{step}/summary.csv"):
        if r["match"].startswith(prefix):
            settings = {k: v for k, v in json.loads(r["settings_a"]).items() if k not in ("type", "n_simulations")}
            rows.append((sorted(settings.items()), r))
    body = "".join(f"<tr><td>{', '.join(f'{k} = {v:g}' for k, v in s)}</td><td>{rate(r)}</td></tr>"
                   for s, r in sorted(rows, key=lambda row: row[0]))
    return f"<table><tr><th>Setting</th><th>Win rate [95% interval]</th></tr>{body}</table>"


VALUES = {
    "match_figure": match_figure, "endgame_figure": endgame_figure, "endgame_table": endgame_table,
    "elo_table": elo_table,
    "final_table": lambda: match_table(*FINAL_MATCHES),
    "generations": lambda: TRAINING[-1]["generation"],
    "self_play_games": lambda: str(sum(int(r["games"]) for r in TRAINING)),
    "training_minutes": lambda: f"{sum(float(r['seconds']) for r in TRAINING) / 60:.0f}",
    "first_policy_loss": lambda: f"{float(TRAINING[0]['policy_loss']):.2f}",
    "last_policy_loss": lambda: f"{float(TRAINING[-1]['policy_loss']):.2f}",
    "first_value_loss": lambda: f"{float(TRAINING[0]['value_loss']):.2f}",
    "last_value_loss": lambda: f"{float(TRAINING[-1]['value_loss']):.2f}",
    "chance": lambda: percent(ENDGAMES["Random", ""]["optimal_share"]),
}


def value(key):
    kind, _, name = key.partition(":")
    if kind == "match":
        return rate(MATCHES[name])
    if kind == "sims":  # average simulations per move of the two players
        r = MATCHES[name]
        return f"{float(r['sims_per_move_a']):.0f} against {float(r['sims_per_move_b']):.0f}"
    if kind == "endgame":
        agent, budget = name.split("/")
        return rate(ENDGAMES[agent, budget], "optimal_share")
    if kind == "tuning":
        return tuning_table(*name.split("/"))
    return VALUES[key]()


def main():
    with open("docs/report_template.html", encoding="utf8") as f:
        html = re.sub(r"\{\{(.+?)\}\}", lambda m: value(m[1]), f.read())
    with open("docs/report.html", "w", encoding="utf8", newline="\n") as f:
        f.write(html)
    browser = next(b for b in BROWSERS if os.path.exists(b))
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={os.path.abspath('docs/report.pdf')}",
                    "file:///" + os.path.abspath("docs/report.html").replace("\\", "/")],
                   check=True, capture_output=True, timeout=90)
    print("saved docs/report.html and docs/report.pdf")


if __name__ == "__main__":
    main()
