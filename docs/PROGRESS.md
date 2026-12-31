# Progress

| Step | Work | Status |
|---|---|---|
| 0 | Set up repository, run existing tests | Done (32 tests passed) |
| 1 | Fair evaluation with paired openings | Done (45 tests pass) |
| 2 | Simulation and time budgets | To do |
| 3 | GRAVE | To do |
| 4 | Fix known bugs, train the network | To do |
| 5 | PUCT in the tournament | To do |
| 6 | Endgame solver and decision quality | To do |
| 7 | Adaptive constant | To do |
| 8 | App | To do |
| 9 | Report and README | To do |

## Setup used
Windows 11, Python 3.13.14, torch 2.14.0 (CPU build), Intel i5-11400H (6 cores), 16 GB RAM.

## Commands
- Install: `pip install -r requirements.txt`
- Tests: `pytest tests/ -v`
- Opening sets: `python run_make_openings.py` writes `results/openings_final.csv` (200) and `results/openings_tuning.csv` (100)
- Step 1 check: `python run_fairness_check.py` writes `results/step1_fairness_check.csv`

## Step 1: fair evaluation
- The winner is now correct when a game contains passes.
- Every opening is played twice with colours swapped, and each game has its own saved seed.
- The 95% interval resamples opening pairs.
- Check, Minimax depth 2 against Positional: 2 different games out of 200 without openings, 198 with the tuning openings.

## Known problems, not fixed yet
- `checkpoint_gen1.pt` was selected with the old, wrong match code. It will be replaced in step 4.
- `demo/app.py`: when the AI has to pass, it plays the human's move instead. Planned for step 8.
- `demo/app.py`: Gradio 6 expects `css` in `launch()`, not in `Blocks()`. Planned for step 8.
