# Progress

| Step | Work | Status |
|---|---|---|
| 0 | Set up repository, run existing tests | Done (32 tests passed) |
| 1 | Fair evaluation with paired openings | Done (45 tests pass) |
| 2 | Simulation and time budgets | Done (69 tests pass) |
| 3 | GRAVE | Done |
| 4 | Fix known bugs, train the network | Done |
| 5 | PUCT in the tournament | Done, with reduced budgets |
| 6 | Endgame solver and decision quality | Done |
| 7 | Adaptive constant | Done for UCT only |
| 8 | App | Done |
| 9 | Report and README | Done |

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
- Step 4 training: `python run_strong_training.py` (continues from its checkpoint and saved positions)
- Steps 5, 6 and 7: `python run_step5.py`, `python run_step6.py`, `python run_step7.py`
- Report: `python make_report.py`, then compile `docs/report/main.tex` with LaTeX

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
- GRAVE sometimes misses the best move in solved endgames, because its formula has no exploration term. Changing `bias` or doing more simulations did not remove this. Measured in step 6.

- Tuning (200 games per value, 200 simulations, tuning openings): UCT `c=0.7`, GRAVE `ref=50` and `bias=1e-5`. All values are in `results/step3/summary.csv`.
- UCT `c=0.7` beat every other value tested. The four `ref` values cannot be separated, nor can most `bias` values.
- GRAVE scored below 50% against the tuned UCT at every setting tested.
- These settings are fixed before the final openings are used, and will not be changed afterwards.

- Final comparison: no difference detected with UCT at 50 simulations and at 0.1 s; GRAVE is weaker at 200 and 800 simulations.

## Steps 4 to 8
- The root of PUCT now has a visit before the first selection, so the priors are used from the start.
- Training saves its positions and can be resumed. The trained network clearly beats the untrained one.
- PUCT beats UCT and GRAVE at 200 simulations and at 0.1 s per move.
- The solver matches a brute-force search in the tests. It is used on 200 endgames.
- A decreasing constant showed no detectable advantage for UCT.
- App: it passes correctly when the AI has no move, and shows the last search and the results.
- App design: home page, four pages and one colour palette, in `demo/style.css`. The game and the algorithms did not change.

All numbers are in `results/` and in the report.

## Not done, compared with the specification
- PUCT was only tested at 200 simulations and 0.1 s. Budgets of 0.5 s and 2 s were not run.
- `c_puct` was not tuned, and the adaptive constant was not tested for PUCT.
