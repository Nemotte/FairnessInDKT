"""IRT ability and difficulty estimation — shrinkage approach for stability"""
import numpy as np


def estimate_irt(all_data, min_obs=3):
    """Estimate student ability and item difficulty using shrinkage logit.

    For students with few observations, shrink toward grand mean.
    This is much more stable than full MLE for sparse data.

    Args:
        all_data: list of dicts with 'qseq' and 'rseq'
        min_obs: minimum observations before trusting raw estimate
    Returns:
        theta: (N,) student abilities
        beta: dict of item_id -> difficulty
    """
    N = len(all_data)

    # Grand mean correctness
    all_correct = []
    for u in all_data:
        all_correct.extend(u['rseq'])
    grand_mean = np.mean(all_correct)
    grand_logit = np.log(grand_mean / (1 - grand_mean))

    # Student ability: shrinkage logit of mean correctness
    theta = np.zeros(N)
    for i, u in enumerate(all_data):
        n = len(u['rseq'])
        if n == 0:
            theta[i] = grand_logit
            continue
        mean_r = np.mean(u['rseq'])
        mean_r = np.clip(mean_r, 0.02, 0.98)
        raw_logit = np.log(mean_r / (1 - mean_r))
        # Shrinkage: weight = n / (n + min_obs)
        w = n / (n + min_obs)
        theta[i] = w * raw_logit + (1 - w) * grand_logit

    # Item difficulty: shrinkage logit of item-level p-value (inverted)
    item_responses = {}
    for u in all_data:
        for q, r in zip(u['qseq'], u['rseq']):
            item_responses.setdefault(q, []).append(r)

    beta = {}
    for q, rs in item_responses.items():
        n = len(rs)
        mean_r = np.mean(rs)
        mean_r = np.clip(mean_r, 0.02, 0.98)
        raw_logit = -np.log(mean_r / (1 - mean_r))  # negative because difficulty = -logit(p)
        w = n / (n + min_obs)
        beta[q] = w * raw_logit + (1 - w) * 0  # shrink toward 0 (average difficulty)

    return theta, beta


def fit_irt_from_data(all_data):
    """Convenience wrapper."""
    return estimate_irt(all_data)
