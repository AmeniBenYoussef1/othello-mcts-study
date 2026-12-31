"""Build docs/report/main.tex from docs/report/template.tex.

Every <<...>> of the template is replaced by a number, table or figure
computed here from the CSV files of results/. The build stops if a result is
missing. Compile main.tex with LaTeX (pdflatex, twice) or on Overleaf.
"""

import csv
import json
import random
import re

from eval.elo import fit_bradley_terry

ALGORITHMS = ["UCT", "GRAVE", "PUCT"]


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


MATCHES = {r["match"]: r for step in ("step3", "step5", "step7") for r in read(f"results/{step}/summary.csv")}
ENDGAMES = {(r["agent"], r["n_simulations"]): r for r in read("results/step6/summary.csv")}
DECISIONS = read("results/step6/decisions.csv")
TRAINING = read("results/step4/training_log.csv")

FINAL_MATCHES = [
    ("final_puct_vs_uct_200sims", "PUCT vs UCT, 200 simulations"),
    ("final_puct_vs_uct_0.1s", "PUCT vs UCT, 0.1 s"),
    ("final_puct_vs_grave_200sims", "PUCT vs GRAVE, 200 simulations"),
    ("final_puct_vs_grave_0.1s", "PUCT vs GRAVE, 0.1 s"),
    ("final_grave_vs_uct_50sims", "GRAVE vs UCT, 50 simulations"),
    ("final_grave_vs_uct_200sims", "GRAVE vs UCT, 200 simulations"),
    ("final_grave_vs_uct_800sims", "GRAVE vs UCT, 800 simulations"),
    ("final_grave_vs_uct_0.1s", "GRAVE vs UCT, 0.1 s"),
]


def percent(x):
    return f"{100 * float(x):.1f}\\%"


def rate(row, key="win_rate_a"):
    return f"{percent(row[key])} [{100 * float(row['ci_low']):.1f}, {100 * float(row['ci_high']):.1f}]"


def table(header, rows, columns):
    """A table in the style of the report. The first column is stretched."""
    lines = [" & ".join(f"\\textbf{{{h}}}" for h in header) + "\\\\", "\\midrule"]
    lines += [" & ".join(row) + "\\\\" for row in rows]
    return ("\\rowcolors{2}{rowlight}{white}\n\\begin{tabularx}{\\textwidth}{@{}" + columns + "@{}}\n\\toprule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabularx}")


def final_table():
    rows = []
    for m, label in FINAL_MATCHES:
        r = MATCHES[m]
        rows.append([label.replace("simulations", "sims"), r["games"], f"{r['wins_a']} / {r['draws']} / {r['wins_b']}", rate(r),
                     f"${float(r['elo_diff']):+.0f}$"])
    return table(["Match", "Games", "Won / drawn / lost", "Win rate", "Elo gap"], rows, "L r c c r")


def tuning_table(step, prefix):
    """All values tested for some settings, in the order of the values."""
    names = {"c": "$c$", "ref": "\\emph{ref}", "bias": "\\emph{bias}"}
    if step == "step7":
        names = {"c": "$c_{\\mathrm{start}}$", "c_end": "$c_{\\mathrm{end}}$"}
    rows = []
    for r in read(f"results/{step}/summary.csv"):
        if r["match"].startswith(prefix):
            settings = json.loads(r["settings_a"])
            rows.append(([settings[k] for k in names if k in settings],
                         [", ".join(f"{names[k]} = {settings[k]:g}" for k in names if k in settings), rate(r)]))
    return table(["Setting", "Win rate"], [row for _, row in sorted(rows)], "L r")


def endgame_table():
    rows = [[a] + [rate(ENDGAMES[a, b], "optimal_share") for b in ("50", "200", "800")] for a in ALGORITHMS]
    return table(["Algorithm", "50 simulations", "200 simulations", "800 simulations"], rows, "L c c c")


def elo_table():
    """Bradley-Terry ratings from the three matches of each budget, UCT = 0."""
    rows = []
    for budget, label in (("200sims", "200 simulations"), ("0.1s", "0.1 s")):
        pairs = {}
        for a, b in (("GRAVE", "UCT"), ("PUCT", "UCT"), ("PUCT", "GRAVE")):
            r = MATCHES[f"final_{a.lower()}_vs_{b.lower()}_{budget}"]
            pairs[a, b] = {k: int(r[k]) for k in ("wins_a", "wins_b", "draws")}
        elo = fit_bradley_terry(pairs)
        rows.append([label] + [f"${elo[a] - elo['UCT']:+.0f}$" if a != "UCT" else "0" for a in ALGORITHMS])
    return table(["Budget", *ALGORITHMS], rows, "L r r r")


def match_figure():
    """Win rate of the first algorithm, with its interval, for each match."""
    width, row, n = 6.2, 0.62, len(FINAL_MATCHES)
    lines = ["\\begin{tikzpicture}[font=\\sffamily\\footnotesize]"]
    for v in (0, 0.25, 0.5, 0.75, 1):
        style = "midgrey,line width=0.9pt" if v == 0.5 else "black!12"
        lines.append(f"\\draw[{style}] ({v * width:.3f},0.3) -- ({v * width:.3f},{-row * n + 0.2:.3f}) node[below,text=darkblue] {{{v * 100:.0f}\\%}};")
    for i, (m, label) in enumerate(FINAL_MATCHES):
        r, y = MATCHES[m], -row * i
        x, lo, hi = (width * float(r[k]) for k in ("win_rate_a", "ci_low", "ci_high"))
        lines.append(f"\\node[left] at (-0.2,{y:.2f}) {{{label}}};")
        lines.append(f"\\draw[seriesUCT,line width=1.4pt] ({lo:.3f},{y:.2f}) -- ({hi:.3f},{y:.2f});")
        lines.append(f"\\fill[seriesUCT] ({x:.3f},{y:.2f}) circle (2.4pt);")
        lines.append(f"\\node[right] at ({width + 0.2},{y:.2f}) {{{percent(r['win_rate_a'])}}};")
    return "\n".join(lines + ["\\end{tikzpicture}"])


def endgame_figure():
    """Share of correct decisions for each algorithm and budget."""
    height, low, step = 5.0, 0.4, 4.0

    def y(v):
        return height * (float(v) - low) / (1 - low)

    lines = ["\\begin{tikzpicture}[font=\\sffamily\\footnotesize]"]
    for v in (0.4, 0.6, 0.8, 1.0):
        lines.append(f"\\draw[black!12] (-1,{y(v):.3f}) node[left,text=darkblue] {{{v * 100:.0f}\\%}} -- (9,{y(v):.3f});")
    chance = y(ENDGAMES["Random", ""]["optimal_share"])
    lines.append(f"\\draw[midgrey,dashed] (-1,{chance:.3f}) -- (9,{chance:.3f}) node[right] {{random move}};")
    for i, b in enumerate(("50", "200", "800")):
        lines.append(f"\\node[below] at ({i * step},-0.1) {{{b} simulations}};")
    for k, a in enumerate(ALGORITHMS):
        points = [(i * step + 0.16 * (k - 1), ENDGAMES[a, b]) for i, b in enumerate(("50", "200", "800"))]
        path = " -- ".join(f"({x:.2f},{y(r['optimal_share']):.3f})" for x, r in points)
        lines.append(f"\\draw[series{a},line width=1.2pt] {path};")
        for x, r in points:
            lines.append(f"\\draw[series{a},line width=0.9pt] ({x:.2f},{y(r['ci_low']):.3f}) -- ({x:.2f},{y(r['ci_high']):.3f});")
            lines.append(f"\\filldraw[fill=series{a},draw=white,line width=0.8pt] ({x:.2f},{y(r['optimal_share']):.3f}) circle (2.8pt);")
        lines.append(f"\\fill[series{a}] ({2 * k + 1.6},{height + 0.65}) circle (2.6pt) node[right=3pt,text=darkblue] {{{a}}};")
    return "\n".join(lines + ["\\end{tikzpicture}"])


def paired_difference(a, b, budget):
    """Difference between two algorithms on the same endgames, in points."""
    chosen = {name: [int(r["optimal"]) for r in DECISIONS if r["agent"] == name and r["n_simulations"] == budget]
              for name in (a, b)}
    gaps = [x - y for x, y in zip(chosen[a], chosen[b])]
    rng = random.Random(0)
    samples = sorted(sum(rng.choices(gaps, k=len(gaps))) / len(gaps) for _ in range(4000))
    return f"{100 * sum(gaps) / len(gaps):.1f} points [{100 * samples[100]:.1f}, {100 * samples[3899]:.1f}]"


VALUES = {
    "match_figure": match_figure, "endgame_figure": endgame_figure, "final_table": final_table,
    "endgame_table": endgame_table, "elo_table": elo_table,
    "generations": lambda: TRAINING[-1]["generation"],
    "self_play_games": lambda: str(sum(int(r["games"]) for r in TRAINING)),
    "training_minutes": lambda: f"{sum(float(r['seconds']) for r in TRAINING) / 60:.0f}",
    "first_policy_loss": lambda: f"{float(TRAINING[0]['policy_loss']):.2f}",
    "last_policy_loss": lambda: f"{float(TRAINING[-1]['policy_loss']):.2f}",
    "first_value_loss": lambda: f"{float(TRAINING[0]['value_loss']):.2f}",
    "last_value_loss": lambda: f"{float(TRAINING[-1]['value_loss']):.2f}",
    "chance": lambda: percent(ENDGAMES["Random", ""]["optimal_share"]),
    "slowdown": lambda: "{:.1f}".format(float(MATCHES["final_puct_vs_uct_200sims"]["seconds_per_move_a"])
                                        / float(MATCHES["final_puct_vs_uct_200sims"]["seconds_per_move_b"])),
    "odd_games": lambda: str(sum(len(r["moves"].split()) % 2 for r in read("results/step1_fairness_check.csv"))),
    "invalid_grave": lambda: percent(next(r for r in read("results/invalid_uct_bug/summary.csv")
                                          if "grave" in r["match"])["win_rate_a"]),
}


def value(key):
    kind, _, name = key.partition(":")
    if kind == "match":
        return rate(MATCHES[name])
    if kind == "games":
        return MATCHES[name]["games"]
    if kind == "elo":
        return f"{float(MATCHES[name]['elo_diff']):+.0f}"
    if kind == "sims":  # average simulations per move of the two players
        r = MATCHES[name]
        return f"{float(r['sims_per_move_a']):.0f} against {float(r['sims_per_move_b']):.0f}"
    if kind == "endgame":
        return rate(ENDGAMES[tuple(name.split("/"))], "optimal_share")
    if kind == "paired":
        return paired_difference(*name.split("/"))
    if kind == "tuning":
        return tuning_table(*name.split("/"))
    return VALUES[key]()


def update_readme():
    """Write the table of final matches between the two marks of README.md."""
    lines = ["| Match | Games | Win rate | 95% interval |", "|---|---|---|---|"]
    for m, label in FINAL_MATCHES:
        r = MATCHES[m]
        lines.append(f"| {label} | {r['games']} | {100 * float(r['win_rate_a']):.1f}% | "
                     f"{100 * float(r['ci_low']):.1f}% to {100 * float(r['ci_high']):.1f}% |")
    with open("README.md", encoding="utf8") as f:
        before, rest = f.read().split("<!-- results:start -->")
    after = rest.split("<!-- results:end -->")[1]
    with open("README.md", "w", encoding="utf8", newline="\n") as f:
        f.write(before + "<!-- results:start -->\n" + "\n".join(lines) + "\n<!-- results:end -->" + after)
    print("updated the results table of README.md")


def main():
    with open("docs/report/template.tex", encoding="utf8") as f:
        text = f.read()
    if "%%" in text:
        raise SystemExit("the template still has unwritten sections (%%...%%)")
    text = re.sub(r"<<(.+?)>>", lambda m: value(m[1]), text)
    with open("docs/report/main.tex", "w", encoding="utf8", newline="\n") as f:
        f.write(text)
    print("saved docs/report/main.tex")
    update_readme()


if __name__ == "__main__":
    main()
