import csv
import random

CSV_FIELDS = [
    "agent_a", "agent_b", "opening_id", "opening", "a_plays_first",
    "seed", "moves", "discs_a", "discs_b", "score_a",
    "searches_a", "simulations_a", "time_a",
    "searches_b", "simulations_b", "time_b",
]


class _Recorder:
    """Pass moves through to an agent and add up what its searches used."""

    def __init__(self, agent):
        self.agent = agent
        self.searches = 0
        self.simulations = 0
        self.time = 0.0

    def choose_move(self, game, state):
        move = self.agent.choose_move(game, state)
        if hasattr(self.agent, "last_simulations"):
            self.searches += 1
            self.simulations += self.agent.last_simulations
            self.time += self.agent.last_time
        return move

    def columns(self, side):
        """CSV columns, left empty for agents that do not search."""
        if not hasattr(self.agent, "last_simulations"):
            return {f"searches_{side}": "", f"simulations_{side}": "", f"time_{side}": ""}
        return {
            f"searches_{side}": self.searches,
            f"simulations_{side}": self.simulations,
            f"time_{side}": round(self.time, 6),
        }


def play_game(game, first_agent, second_agent, opening=()):
    """Play one game that starts with the given opening moves.

    Returns (discs of the first player, discs of the second player, moves).
    """
    state = game.initial_state()
    agents = (first_agent, second_agent)
    turn = 0  # 0 when the first player is to move, 1 for the second player
    played = []
    while not game.is_terminal(state):
        if len(played) < len(opening):
            sq = opening[len(played)]
            state = game.apply_move(state, sq)
        elif game.legal_moves(state):
            sq = agents[turn].choose_move(game, state)
            state = game.apply_move(state, sq)
        else:
            sq = -1
            state = game.apply_pass(state)
        played.append(sq)
        turn = 1 - turn

    # The final state belongs to the player to move. After an odd number of
    # plies (possible because of passes) that is the second player.
    me, opp, _ = state
    discs = (game.popcount(me), game.popcount(opp))
    first_discs, second_discs = discs if turn == 0 else discs[::-1]
    return first_discs, second_discs, played


def _reseed(agent, seed):
    """Agents that use random numbers have a `reseed` method."""
    if hasattr(agent, "reseed"):
        agent.reseed(seed)


def play_opening(game, agent_a, agent_b, opening_id, opening, seed=0):
    """Play one opening twice, swapping colours. Return one row per game.

    The seed of a game depends only on (seed, opening_id, colour), so the
    game is the same whatever was played before and in whichever process.
    """
    rows = []
    for a_plays_first in (True, False):
        game_seed = random.Random(f"{seed}-{opening_id}-{a_plays_first}").getrandbits(32)
        _reseed(agent_a, 2 * game_seed)
        _reseed(agent_b, 2 * game_seed + 1)

        a, b = _Recorder(agent_a), _Recorder(agent_b)
        if a_plays_first:
            discs_a, discs_b, moves = play_game(game, a, b, opening)
        else:
            discs_b, discs_a, moves = play_game(game, b, a, opening)

        rows.append({
            "opening_id": opening_id,
            "opening": " ".join(map(str, opening)),
            "a_plays_first": a_plays_first,
            "seed": game_seed,
            "moves": " ".join(map(str, moves)),
            "discs_a": discs_a,
            "discs_b": discs_b,
            "score_a": 0.5 if discs_a == discs_b else float(discs_a > discs_b),
            **a.columns("a"),
            **b.columns("b"),
        })
    return rows


def summarise(rows):
    """Totals of a match. The two games of an opening must be neighbours."""
    scores = [float(row["score_a"]) for row in rows]
    return {
        "wins_a": scores.count(1.0),
        "wins_b": scores.count(0.0),
        "draws": scores.count(0.5),
        "n_games": len(rows),
        # Average score of A on each opening: the unit used by the bootstrap.
        "pair_scores": [(scores[i] + scores[i + 1]) / 2 for i in range(0, len(scores), 2)],
        "games": rows,
    }


def play_match(game, agent_a, agent_b, openings, seed=0):
    """Play every opening twice, one game after the other.

    `agent_a` and `agent_b` must be two separate objects. Never run several
    matches at the same time when agents have a time limit: they would slow
    each other down.
    """
    rows = []
    for opening_id, opening in enumerate(openings):
        rows += play_opening(game, agent_a, agent_b, opening_id, opening, seed)
    return summarise(rows)


def save_games(pairwise_results, path):
    """Write one CSV line per game. Keys of the dict are (name_a, name_b)."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for (name_a, name_b), result in pairwise_results.items():
            for row in result["games"]:
                writer.writerow({"agent_a": name_a, "agent_b": name_b, **row})
