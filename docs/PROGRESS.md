# Progress

| Step | Work | Status |
|---|---|---|
| 0 | Set up repository, run existing tests | Done (32 tests passed) |
| 1 | Fair evaluation with paired openings | Done (45 tests pass) |
| 2 | Simulation and time budgets | Done (69 tests pass) |
| 3 | GRAVE | In progress: tuned (93 tests pass), final comparison running |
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
- Step 2 speed: `python run_speed_test.py` writes `results/step2_speed.csv` (about one minute, run it alone)
- Step 3 tuning: `python run_step3.py tune --accept-edge bias`, then commit `results/step3/settings.json`
- Step 3 comparison: `python run_step3.py final`

## Step 1: fair evaluation
- The winner is now correct when a game contains passes.
- Every opening is played twice with colours swapped, and each game has its own saved seed.
- The 95% interval resamples opening pairs.
- Check, Minimax depth 2 against Positional: 2 different games out of 200 without openings, 198 with the tuning openings.

## Step 2: simulation and time budgets
- UCT and PUCT take `n_simulations` or `time_limit` (seconds). The default is still 200 simulations.
- Time covers the whole `choose_move`, including PUCT's root expansion. It is checked between simulations.
- Each search reports `last_simulations` and `last_time`; the match CSV stores the totals per game.
- Speed test (1 torch thread, CPU, untrained 64x5 network), measured again after the UCT fix of step 3: the largest overrun was 0.8 ms for UCT and 1.9 ms for PUCT.
- With a fixed budget, moves were identical to the code before this step (UCT's moves changed later, with the fix of step 3).
- Rule: timed matches never run several games in parallel, and torch uses one thread.
- Games with a time limit cannot be replayed exactly, because the number of simulations depends on the computer.

## Step 3: GRAVE
- `agents/grave_agent.py`: GRAVE with the same budgets and reports as UCT.
- `eval/experiment.py`: plays matches from settings, in several processes for fixed simulations only.
- One CSV per match in `results/step3/games/`, with settings, seed and commit. `results/step3/summary.csv` is rebuilt from them.
- A stopped run can be started again: finished matches are skipped, an unfinished match is replayed from its start.
- Tuning stops if the best value is the smallest or largest tested.
- The final comparison only starts when the code and the chosen settings are committed.

- Bug found during the first tuning: UCT gave the playout result to the wrong player after an odd number of plies. It is fixed and tested. The first tuning is invalid and kept in `results/invalid_uct_bug/`.
- GRAVE sometimes misses the best move in solved endgames, because its formula has no exploration term. Changing `bias` or doing more simulations did not remove this. To be measured properly in step 6.

- Tuning (200 games per value, 200 simulations, tuning openings): UCT `c=0.7`, GRAVE `ref=50` and `bias=1e-5`. All values are in `results/step3/summary.csv`.
- UCT `c=0.7` beat every other value tested. The four `ref` values cannot be separated, nor can most `bias` values.
- GRAVE scored below 50% against the tuned UCT at every setting tested.
- These settings are fixed before the final openings are used, and will not be changed afterwards.

## Known problems, not fixed yet
- `checkpoint_gen1.pt` was selected with the old, wrong match code. It will be replaced in step 4.
- `demo/app.py`: when the AI has to pass, it plays the human's move instead. Planned for step 8.
- `demo/app.py`: Gradio 6 expects `css` in `launch()`, not in `Blocks()`. Planned for step 8.
