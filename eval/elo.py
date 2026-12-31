import math
import random
from collections import defaultdict


def elo_diff_from_winrate(win_rate, eps=1e-6):
    p = min(max(win_rate, eps), 1 - eps)
    return 400 * math.log10(p / (1 - p))


def bootstrap_winrate_ci(pair_scores, n_resamples=2000, ci=0.95, seed=None):
    """Confidence interval of a win rate (draw = 0.5).

    `pair_scores` holds one number per opening: the average score of its two
    games. Whole pairs are resampled because the two games of an opening are
    not independent.
    """
    rng = random.Random(seed)
    n = len(pair_scores)
    if n == 0:
        return (float("nan"), float("nan"))
    samples = sorted(sum(rng.choices(pair_scores, k=n)) / n for _ in range(n_resamples))
    lo_idx = int((1 - ci) / 2 * n_resamples)
    hi_idx = int((1 + ci) / 2 * n_resamples) - 1
    return samples[lo_idx], samples[hi_idx]


def fit_bradley_terry(pairwise_results, n_iters=500, eps=1e-9):
    players = set()
    for a, b in pairwise_results:
        players.add(a)
        players.add(b)
    players = sorted(players)
    strength = {p: 1.0 for p in players}

    wins = defaultdict(float)
    games = {}
    for (a, b), res in pairwise_results.items():
        draws = res.get("draws", 0)
        wa = res["wins_a"] + 0.5 * draws
        wb = res["wins_b"] + 0.5 * draws
        n = res["wins_a"] + res["wins_b"] + draws
        wins[a] += wa
        wins[b] += wb
        games[(a, b)] = n
        games[(b, a)] = n

    for _ in range(n_iters):
        new_strength = {}
        for p in players:
            denom = 0.0
            for q in players:
                if p == q:
                    continue
                n_pq = games.get((p, q), 0.0)
                if n_pq == 0:
                    continue
                denom += n_pq / (strength[p] + strength[q])
            new_strength[p] = wins[p] / denom if denom > eps else strength[p]
        norm = sum(new_strength.values()) / len(players)
        strength = {p: v / norm for p, v in new_strength.items()}

    elo = {p: 400 * math.log10(max(s, eps)) for p, s in strength.items()}
    baseline = elo[players[0]]
    return {p: v - baseline for p, v in elo.items()}
