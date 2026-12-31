# Invalid results: do not use

These seven matches were played with a bug in UCT (`agents/mcts_agent.py`, commits
`41ab7ab` and `6772a9c`). The result of a random playout was given to the wrong
player when the playout had an odd number of plies. UCT was therefore much too
weak, so its tuning and its comparison with GRAVE mean nothing.

The files are kept only to show how the bug was noticed: GRAVE won 88.7% of its
games, and changing `c` had almost no effect.
