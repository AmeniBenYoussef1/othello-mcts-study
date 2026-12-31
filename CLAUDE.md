# CLAUDE.md

## Project
Study of how much learned knowledge adds to Monte Carlo search in 6x6 Othello (UCT, GRAVE, PUCT). Full specification: `docs/SPECIFICATION.md`. Read it before starting.

## Layout
`engine/` rules (bitboards) · `agents/` · `model/` network · `selfplay/` · `eval/` · `demo/` · `tests/` · `results/` CSV (to create)

## Commands
- Install: `pip install -r requirements.txt`
- Tests: `pytest tests/ -v`
- App: `python demo/app.py`

## Conventions
- A state is `(me, opp, passed_last)` from the mover's point of view; pass is `-1`.
- A value is always from the point of view of the player to move; flip the sign at each ply.
- Seed every random generator used in experiments.

## Known problems to fix
1. (Fixed in step 1) `eval/tournament.py`: every game started from the same position and the winner was swapped after an odd number of passes. The old results in README.md are invalid.
2. (Fixed) `agents/neural_mcts_agent.py`: the root has 0 visits at the first selection, so priors are ignored there.
3. (Fixed) `demo/app.py` loads `checkpoint_gen1.pt`, but long training saves `checkpoint_strong.pt`.
4. (Fixed) `run_strong_training.py` does not save the replay buffer, so resuming starts empty.

## Working rules
- Do one step of the specification at a time. Show a short plan, wait for my approval, then code.
- Add tests for each new feature and run all tests before saying a step is done.
- After each step, explain in simple words what changed and why. I must be able to defend every part to my professor.
- Never invent or hand-edit results. Every reported number comes from a script and a CSV file.
- Ask before adding a dependency, starting a run longer than 30 minutes, or changing the research question.
- Keep the code simple and readable.

## Git rules
- `.claude/settings.json` must contain `{"attribution": {"commit": "", "pr": "", "sessionUrl": false}}`.
- No Co-Authored-By lines, no "Generated with Claude" text and no session links in commits, pull requests, code comments or the README.
- Commit with the existing git name and email. Do not change the git config.
- Keep the whole existing history: no rebase, amend, squash, reset or force push. Only add new commits.
- Show the commit message before committing, and do not push until approved.
