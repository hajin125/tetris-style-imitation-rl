"""One greedy policy shared by label evaluation and closed-loop solo rollouts."""


def candidate_score(candidate):
    return candidate.attack_sent - candidate.holes - candidate.board_height - .1 * candidate.bumpiness


def normalized_feature_scores(features):
    # Shared feature schema: attack/20, height/40, holes/400, bumpiness/360.
    return 20 * features[..., 4] - 400 * features[..., 6] - 40 * features[..., 5] - 36 * features[..., 7]
