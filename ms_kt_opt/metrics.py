"""Fairness metrics: ECE (Expected Calibration Error) and related measures"""
import numpy as np


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Compute Expected Calibration Error.

    ECE = Σ_k (|B_k|/n) * |acc(B_k) - conf(B_k)|

    Args:
        y_true: binary ground truth (N,)
        y_prob: predicted probabilities (N,)
        n_bins: number of probability bins
    Returns:
        ece: float, ECE value
        bin_details: list of (bin_lower, bin_upper, count, accuracy, confidence)
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_details = []

    for i in range(n_bins):
        mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        if i == n_bins - 1:  # include right edge for last bin
            mask = mask | (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])

        count = mask.sum()
        if count == 0:
            bin_details.append((bin_edges[i], bin_edges[i + 1], 0, 0.0, 0.0))
            continue

        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += count * abs(acc - conf)
        bin_details.append((bin_edges[i], bin_edges[i + 1], int(count), float(acc), float(conf)))

    ece /= len(y_true)
    return float(ece), bin_details


def per_subgroup_ece(y_true, y_prob, subgroup_indices, n_bins=10):
    """Compute ECE for each subgroup.

    Args:
        y_true: binary ground truth (N,)
        y_prob: predicted probabilities (N,)
        subgroup_indices: dict of {group_name: list_of_indices}
        n_bins: number of probability bins
    Returns:
        dict of {group_name: ece_value}
    """
    results = {}
    for name, indices in subgroup_indices.items():
        if len(indices) < 10:
            results[name] = None
            continue
        yt = y_true[indices]
        yp = y_prob[indices]
        if len(set(yt)) < 2:
            results[name] = None
            continue
        ece, _ = expected_calibration_error(yt, yp, n_bins)
        results[name] = ece
    return results


def ece_gap(subgroup_eces):
    """Compute ECE gap (max - min) across subgroups.

    Args:
        subgroup_eces: dict of {group_name: ece_value} (may contain None)
    Returns:
        gap: float, max_ece - min_ece
    """
    valid = [v for v in subgroup_eces.values() if v is not None]
    if len(valid) < 2:
        return 0.0
    return max(valid) - min(valid)


def bootstrap_auc(y_true, y_pred, n_bootstrap=1000, ci=0.95, seed=42):
    """Bootstrap confidence interval for AUC.

    Args:
        y_true: binary ground truth
        y_pred: predicted probabilities
        n_bootstrap: number of bootstrap samples
        ci: confidence level
        seed: random seed
    Returns:
        auc_mean, ci_lower, ci_upper
    """
    from sklearn.metrics import roc_auc_score

    rng = np.random.RandomState(seed)
    n = len(y_true)
    aucs = []

    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        if len(set(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, yp))

    if len(aucs) == 0:
        return 0.0, 0.0, 0.0

    aucs = np.array(aucs)
    alpha = (1 - ci) / 2
    return float(aucs.mean()), float(np.percentile(aucs, 100 * alpha)), float(np.percentile(aucs, 100 * (1 - alpha)))


def cohens_d_auc(y_true, y_prob, group_a_indices, group_b_indices):
    """Effect size for AUC gap: standardized difference in per-student errors.

    Uses per-student squared error as the unit, then computes Cohen's d.
    """
    yt_a, yp_a = y_true[group_a_indices], y_prob[group_a_indices]
    yt_b, yp_b = y_true[group_b_indices], y_prob[group_b_indices]

    # Per-student squared error (proxy for prediction quality)
    se_a = (yt_a - yp_a) ** 2
    se_b = (yt_b - yp_b) ** 2

    n1, n2 = len(se_a), len(se_b)
    if n1 < 2 or n2 < 2:
        return 0.0

    m1, m2 = se_a.mean(), se_b.mean()
    s1, s2 = se_a.std(ddof=1), se_b.std(ddof=1)
    pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    if pooled == 0:
        return 0.0
    return float((m1 - m2) / pooled)


def permutation_test_gap(y_true, y_prob, group_a_indices, group_b_indices, n_permutations=1000, seed=42):
    """Permutation test: is the AUC gap between two groups significant?

    H0: group labels are random, gap = 0
    """
    from sklearn.metrics import roc_auc_score

    rng = np.random.RandomState(seed)

    # Observed gap
    yt_a, yp_a = y_true[group_a_indices], y_prob[group_a_indices]
    yt_b, yp_b = y_true[group_b_indices], y_prob[group_b_indices]

    if len(set(yt_a)) < 2 or len(set(yt_b)) < 2:
        return 0.0, 1.0

    auc_a = roc_auc_score(yt_a, yp_a)
    auc_b = roc_auc_score(yt_b, yp_b)
    observed_gap = abs(auc_a - auc_b)

    # Null distribution
    all_indices = np.concatenate([group_a_indices, group_b_indices])
    n_a = len(group_a_indices)
    n_total = len(all_indices)
    null_gaps = []

    for _ in range(n_permutations):
        perm = rng.permutation(n_total)
        perm_a = all_indices[perm[:n_a]]
        perm_b = all_indices[perm[n_a:]]

        yt_pa, yp_pa = y_true[perm_a], y_prob[perm_a]
        yt_pb, yp_pb = y_true[perm_b], y_prob[perm_b]

        if len(set(yt_pa)) < 2 or len(set(yt_pb)) < 2:
            continue

        auc_pa = roc_auc_score(yt_pa, yp_pa)
        auc_pb = roc_auc_score(yt_pb, yp_pb)
        null_gaps.append(abs(auc_pa - auc_pb))

    if len(null_gaps) == 0:
        return float(observed_gap), 1.0

    p_value = np.mean([g >= observed_gap for g in null_gaps])
    return float(observed_gap), float(p_value)


def pairwise_permutation_test(y_true, y_prob, subgroup_indices, n_permutations=1000, seed=42):
    """Run permutation test for max gap (highest AUC vs lowest AUC subgroup).

    Returns:
        max_gap: observed AUC gap between best and worst subgroups
        p_value: permutation test p-value
        best_group: name of subgroup with highest AUC
        worst_group: name of subgroup with lowest AUC
        effect_size: Cohen's d
    """
    from sklearn.metrics import roc_auc_score

    # Compute AUC for each subgroup
    group_aucs = {}
    for name, indices in subgroup_indices.items():
        if len(indices) < 20:
            continue
        yt = y_true[indices]
        yp = y_prob[indices]
        if len(set(yt)) < 2:
            continue
        group_aucs[name] = (roc_auc_score(yt, yp), indices)

    if len(group_aucs) < 2:
        return 0.0, 1.0, "", "", 0.0

    best_name = max(group_aucs, key=lambda k: group_aucs[k][0])
    worst_name = min(group_aucs, key=lambda k: group_aucs[k][0])

    best_auc, best_idx = group_aucs[best_name]
    worst_auc, worst_idx = group_aucs[worst_name]
    max_gap = abs(best_auc - worst_auc)

    # Permutation test between best and worst
    _, p_value = permutation_test_gap(y_true, y_prob, best_idx, worst_idx, n_permutations, seed)

    # Effect size
    d = cohens_d_auc(y_true, y_prob, best_idx, worst_idx)

    return float(max_gap), float(p_value), best_name, worst_name, float(d)
