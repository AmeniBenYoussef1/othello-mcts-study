# Project specification

**Title:** How much does learned knowledge add to Monte Carlo search in 6x6 Othello?
**Course:** Monte Carlo Search and Games, Prof. Tristan Cazenave

## 1. Goal
Compare UCT and GRAVE (random playouts, no learned knowledge) with PUCT (guided by a network trained by self-play), starting from the existing OthelloZero code.

Questions:
1. How much stronger is PUCT than UCT and GRAVE at equal simulations, and at equal time per move?
2. How often does each algorithm choose an optimal move in solved endgames?
3. Does an exploration constant that decreases during the game beat a tuned fixed one?

## 2. Scope
- **Core:** fair evaluation, UCT, GRAVE, PUCT, experiments, report.
- **Then:** endgame solver, adaptive constant, app.
- **Out of scope:** PPA, NMCS, NRPA, 8x8 experiments.

## 3. Specifications

### Algorithms
All share one interface: `choose_move(game, state)` with a budget in simulations **or** seconds. Each search reports simulations done and time used.
- **UCT:** existing `MCTSAgent`. Tune `c`.
- **GRAVE:** AMAF statistics keyed by (colour, move), taken from the closest ancestor with more than `ref` playouts. `beta = nA / (nA + n + bias * nA * n)`, `score = (1 - beta) * mean + beta * amaf_mean`. Start with `ref=50`, `bias=1e-5`, then tune.
- **PUCT:** existing `NeuralMCTSAgent`. Tune `c_puct`. No root noise in evaluation.

### Evaluation protocol
- Openings of 4 to 6 random moves, without duplicates (including symmetric ones).
- Each opening is played twice, colours swapped.
- Separate opening sets for tuning and for final results.
- At least 200 openings (400 games) per main matchup, if compute time allows.
- Win rate (draw = 0.5), 95% bootstrap interval resampling opening pairs, Elo by Bradley-Terry.
- Fixed seeds, same machine for all timed runs.
- Raw results saved to CSV.

### Endgame solver
- Exact alpha-beta returning win, draw or loss.
- At least 200 positions with about 8 to 12 empty squares, keeping only positions where some moves are optimal and others are not.
- Metric: share of positions where the chosen move keeps the best outcome.

### Adaptive exploration
- `c(t) = c_start - (c_start - c_end) * t / 32`, where `t` = number of discs placed since the start.
- Applies to UCT and PUCT only.
- Tune on the tuning openings, then compare once with the best fixed `c` on the final openings.

### App (Gradio)
Tabs: **Play** (choose algorithm and thinking time), **Inside the AI** (visits and value per legal move), **Results** (tables and charts read from CSV).

## 4. Steps
| Step | Work | Done when |
|---|---|---|
| 0 | Set up repository, run existing tests | All tests pass |
| 1 | Fair evaluation with paired openings | Deterministic agents produce varied games |
| 2 | Simulation and time budgets for all agents | Tests check both limits |
| 3 | GRAVE | Tests pass; tuned; compared with UCT |
| 4 | Fix known bugs, train the network for several generations | It beats the untrained network clearly |
| 5 | Add PUCT to the tournament | Results at several budgets saved |
| 6 | Endgame solver and decision quality | Solver checked against brute force |
| 7 | Adaptive constant | Fixed vs adaptive result saved |
| 8 | App | All three tabs work |
| 9 | Report and README | Every number traceable to a CSV file |

## 5. Budgets to test
- Simulations per move: 50, 200, 800.
- Time per move: 0.1 s, 0.5 s, 2 s.

Measure speed first and reduce these if the full run is too long.

## 6. Risks
- **Training is slow:** start it early, save checkpoints and the replay buffer.
- **Weak network:** report it honestly, with the number of generations and games.
- **Too much work:** finish the core first.

## 7. Deliverables
Source code with tests, raw CSV results, trained checkpoint, report, app.

## 8. Report outline
Introduction and question, related work, algorithms, protocol, results, discussion and limits, conclusion, references.
