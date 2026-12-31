import csv
import random

CSV_FIELDS = [
    "agent_a", "agent_b", "opening_id", "opening", "a_plays_first",
    "seed", "moves", "discs_a", "discs_b", "score_a",
]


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


def play_match(game, agent_a, agent_b, openings, seed=0):
    """Play every opening twice, swapping colours between the two games.

    `agent_a` and `agent_b` must be two separate objects. Each game has its
    own seed, so it can be replayed without playing the previous ones.
    """
    rows = []
    for opening_id, opening in enumerate(openings):
        for a_plays_first in (True, False):
            game_seed = random.Random(f"{seed}-{opening_id}-{a_plays_first}").getrandbits(32)
            _reseed(agent_a, 2 * game_seed)
            _reseed(agent_b, 2 * game_seed + 1)

            if a_plays_first:
                discs_a, discs_b, moves = play_game(game, agent_a, agent_b, opening)
            else:
                discs_b, discs_a, moves = play_game(game, agent_b, agent_a, opening)

            score_a = 0.5 if discs_a == discs_b else float(discs_a > discs_b)
            rows.append({
                "opening_id": opening_id,
                "opening": " ".join(map(str, opening)),
                "a_plays_first": a_plays_first,
                "seed": game_seed,
                "moves": " ".join(map(str, moves)),
                "discs_a": discs_a,
                "discs_b": discs_b,
                "score_a": score_a,
            })

    scores = [row["score_a"] for row in rows]
    return {
        "wins_a": scores.count(1.0),
        "wins_b": scores.count(0.0),
        "draws": scores.count(0.5),
        "n_games": len(rows),
        # Average score of A on each opening: the unit used by the bootstrap.
        "pair_scores": [(scores[i] + scores[i + 1]) / 2 for i in range(0, len(scores), 2)],
        "games": rows,
    }


def save_games(pairwise_results, path):
    """Write one CSV line per game. Keys of the dict are (name_a, name_b)."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for (name_a, name_b), result in pairwise_results.items():
            for row in result["games"]:
                writer.writerow({"agent_a": name_a, "agent_b": name_b, **row})
