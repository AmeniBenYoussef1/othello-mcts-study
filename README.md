# Learned knowledge in Monte Carlo search: 6x6 Othello

<img src="docs/images/app_home.png" width="100%" alt="Home page of the OthelloZero app: a 6x6 board and the three opponents UCT, GRAVE and PUCT">

How much does learned knowledge add to Monte Carlo search? This project
compares three algorithms on 6x6 Othello:

- **UCT** and **GRAVE**, which use random playouts and learn nothing before the game;
- **PUCT**, which is guided by a neural network trained by self-play.

The full report is in [docs/report/report.pdf](docs/report/report.pdf).

## Results

Win rate of the first algorithm in the final matches (a draw counts 0.5),
with 95% bootstrap intervals. This table is written by `make_report.py` from
the CSV files.

<!-- results:start -->
| Match | Games | Win rate | 95% interval |
|---|---|---|---|
| PUCT vs UCT, 200 simulations | 400 | 90.0% | 87.1% to 92.5% |
| PUCT vs UCT, 0.1 s | 200 | 88.0% | 83.8% to 92.0% |
| PUCT vs GRAVE, 200 simulations | 400 | 91.0% | 88.4% to 93.5% |
| PUCT vs GRAVE, 0.1 s | 200 | 87.5% | 83.2% to 91.5% |
| GRAVE vs UCT, 50 simulations | 400 | 49.0% | 44.6% to 53.5% |
| GRAVE vs UCT, 200 simulations | 400 | 35.6% | 31.6% to 39.5% |
| GRAVE vs UCT, 800 simulations | 400 | 33.9% | 30.2% to 37.5% |
| GRAVE vs UCT, 0.1 s | 400 | 47.5% | 43.1% to 51.9% |
<!-- results:end -->

The report also covers decisions in solved endgames, a decreasing exploration
constant and the limits of the study.

## Installation

```bash
python -m venv venv
venv\Scripts\activate          # Windows (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
```

## Usage

```bash
pytest tests/ -v               # run the tests
python demo/app.py             # start the app, then open the link it prints
```

## The app

**Play**: play against the algorithm of your choice. Your last move has a white
frame and the last move of the AI a blue one.

<img src="docs/images/app_play.png" width="100%" alt="Play page: a game against PUCT, with the legal moves marked">

**Inside the AI**: the visits and value of each move in the last search.

<img src="docs/images/app_inside.png" width="100%" alt="Inside the AI page: share of visits of each move, on the board and in a table">

**Results**: the final matches and the endgames, read from the CSV files.

<img src="docs/images/app_results.png" width="100%" alt="Results page: win rate of each final match with its interval, and right moves in solved endgames">

## Reproducing the results

| Command | What it does | Output |
|---|---|---|
| `python run_make_openings.py` | creates the tuning and final openings | `results/openings_*.csv` |
| `python run_fairness_check.py` | checks the match protocol | `results/step1_fairness_check.csv` |
| `python run_speed_test.py` | measures the speed of UCT and PUCT | `results/step2_speed.csv` |
| `python run_step3.py tune --accept-edge bias` | tunes UCT and GRAVE | `results/step3/` |
| `python run_step3.py final` | GRAVE against UCT | `results/step3/` |
| `python run_strong_training.py --minutes 45` | trains the network | `results/step4/`, `checkpoint_strong.pt` |
| `python run_step5.py` | PUCT against UCT and GRAVE | `results/step5/` |
| `python run_step6.py` | decisions in solved endgames | `results/step6/` |
| `python run_step7.py` | decreasing exploration constant | `results/step7/` |
| `python make_report.py` | fills the report and the table above | `docs/report/main.tex` |

Finished matches are not played again. To redo them, first move the files of
the matching `games/` folder. To train again from zero, first move the
checkpoints. Games with a time limit cannot be replayed exactly, because the
number of simulations depends on the computer.

`results/invalid_uct_bug/` holds old results made wrong by a bug in UCT. They
are kept for information only and must not be used.

## Structure

```
engine/      rules of the game (bitboards)
agents/      UCT, GRAVE, PUCT and simple agents
model/       PyTorch network and training
selfplay/    self-play games and replay buffer
eval/        openings, matches, Elo, endgame solver
demo/        Gradio app
tests/       unit tests
results/     raw results (CSV)
docs/        specification, progress and report
```
