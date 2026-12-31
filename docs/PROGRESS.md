# Progress

| Step | Work | Status |
|---|---|---|
| 0 | Set up repository, run existing tests | Tests pass (32 of 32) |
| 1 | Fair evaluation with paired openings | To do |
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

## Problems found in step 0, not fixed yet
- `eval/tournament.py` assumes the first player is to move at the end of the game. This is false when a game contains an odd number of passes, so the winner is then swapped. Planned for step 1.
- `selfplay/loop.py` uses the same match code to decide whether a new network is kept, so that decision is unreliable too.
- `demo/app.py`: when the AI has to pass, it plays the human's move instead. Planned for step 8.
- `demo/app.py`: Gradio 6 expects `css` in `launch()`, not in `Blocks()`. Planned for step 8.
