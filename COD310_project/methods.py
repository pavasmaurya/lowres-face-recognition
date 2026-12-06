import numpy as np

NOT_IN_LIST = 11
PLATT_STEPS = 50                # Newton steps of the Platt fit; it converges in a handful


def sigmoid(values):
    """1 / (1 + exp(-x)), written so that large negative values do not overflow."""
    return np.where(values >= 0, 1.0 / (1.0 + np.exp(-np.abs(values))), np.exp(-np.abs(values)) / (1.0 + np.exp(-np.abs(values))))


def margin(table):
    """m per probe: FR top-1 cosine minus top-2 cosine."""
    return table["cos"][:, 0] - table["cos"][:, 1]


def standardised(values):
    """z over each probe's 10 candidates (a probe whose 10 values are all equal gets zeros)."""
    spread = values.std(axis=1, keepdims=True)
    return (values - values.mean(axis=1, keepdims=True)) / np.where(spread > 0, spread, 1.0)


def rank_of_truth(scores, truth):
    """Rank of the first true candidate when candidates are sorted by score, highest first; ties keep FR order."""
    order = np.argsort(-scores, axis=1, kind="stable")
    truth_in_order = np.take_along_axis(truth, order, axis=1)
    return np.where(truth_in_order.any(axis=1), truth_in_order.argmax(axis=1) + 1, NOT_IN_LIST)


def fusion_ranks(table, w):
    """M3: rank by z(cos) + w * sig(v)."""
    return rank_of_truth(standardised(table["cos"]) + w * sigmoid(table["v"]), table["truth"])


def log_odds_fusion_ranks(table, w, platt_a):
    """M6: rank by logit(p_FR) + w * v = a * cos + b + w * v. b is the same for all 10 candidates, so it is left out."""
    return rank_of_truth(platt_a * table["cos"] + w * table["v"], table["truth"])


def hard_gate_ranks(table, tau, vlm_ranks):
    """M2: FR where the margin is at least tau, the VLM ranking elsewhere."""
    return np.where(margin(table) >= tau, table["rank_fr"], vlm_ranks)


def two_way_gate_ranks(table, tau, kappa):
    """M5: the 1+9 ranking only where the margin is below tau AND the VLM's best match probability is at least kappa."""
    vlm_is_sure = sigmoid(table["v"]).max(axis=1) >= kappa
    return np.where((margin(table) < tau) & vlm_is_sure, table["rank_first_pick"], table["rank_fr"])


def platt_fit(cosines, is_match):
    """(a, b) of p = sig(a * cos + b), fitted by maximum likelihood on (cosine, true match or not) pairs. Newton's method."""
    features = np.stack([cosines, np.ones_like(cosines)], axis=1)
    weights = np.zeros(2)
    for _ in range(PLATT_STEPS):
        predicted = sigmoid(features @ weights)
        gradient = features.T @ (predicted - is_match)
        hessian = (features * (predicted * (1 - predicted))[:, None]).T @ features
        weights = weights - np.linalg.solve(hessian + 1e-9 * np.eye(2), gradient)
    return float(weights[0]), float(weights[1])
