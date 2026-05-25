"""BKT fairness analysis for comparison with deep KT models.

Runs BKT on all 3 datasets and computes fairness metrics.
"""
import argparse, json, os
import numpy as np
from sklearn.metrics import roc_auc_score

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ms_kt_opt.data import load_6line_data, load_ques_skill_map
from ms_kt_opt.bkt import BKT
from ms_kt_opt.metrics import expected_calibration_error, pairwise_permutation_test


def get_subgroups_fine(features):
    groups = {}
    seq_lens = np.array([f["seq_len"] for f in features])
    quintiles = np.percentile(seq_lens, [20, 40, 60, 80])
    groups["activity"] = {}
    for qi in range(5):
        lo = quintiles[qi - 1] if qi > 0 else -np.inf
        hi = quintiles[qi] if qi < 4 else np.inf
        idx = [i for i, v in enumerate(seq_lens) if (v > lo if qi > 0 else True) and (v <= hi if qi < 4 else True)]
        groups["activity"][f"Q{qi+1}"] = idx

    correctness = np.array([f["correctness"] for f in features])
    quintiles = np.percentile(correctness, [20, 40, 60, 80])
    groups["performance"] = {}
    for qi in range(5):
        lo = quintiles[qi - 1] if qi > 0 else -np.inf
        hi = quintiles[qi] if qi < 4 else np.inf
        idx = [i for i, v in enumerate(correctness) if (v > lo if qi > 0 else True) and (v <= hi if qi < 4 else True)]
        groups["performance"][f"Q{qi+1}"] = idx

    rt_means = np.array([f["rt_mean"] for f in features])
    quintiles = np.percentile(rt_means, [20, 40, 60, 80])
    groups["speed"] = {}
    for qi in range(5):
        lo = quintiles[qi - 1] if qi > 0 else -np.inf
        hi = quintiles[qi] if qi < 4 else np.inf
        idx = [i for i, v in enumerate(rt_means) if (v > lo if qi > 0 else True) and (v <= hi if qi < 4 else True)]
        groups["speed"][f"Q{qi+1}"] = idx

    retry_counts = [f["retry_count"] for f in features]
    groups["retry"] = {
        "0": [i for i, v in enumerate(retry_counts) if v == 0],
        "1": [i for i, v in enumerate(retry_counts) if v == 1],
        "2-3": [i for i, v in enumerate(retry_counts) if 2 <= v <= 3],
        "4+": [i for i, v in enumerate(retry_counts) if v >= 4],
    }
    return groups


def compute_gap(metrics_dict):
    valid = {k: v for k, v in metrics_dict.items() if v is not None}
    if len(valid) < 2:
        return 0.0, 0.0
    aucs = [v["auc"] for v in valid.values()]
    eces = [v["ece"] for v in valid.values()]
    return max(aucs) - min(aucs), max(eces) - min(eces)


def compute_subgroup_metrics(y_true, y_pred, indices):
    if len(indices) < 20:
        return None
    yt = y_true[indices]
    yp = y_pred[indices]
    if len(set(yt)) < 2:
        return None
    auc = roc_auc_score(yt, yp)
    ece, _ = expected_calibration_error(yt, yp, n_bins=10)
    return {"auc": float(auc), "ece": float(ece), "n": len(indices)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ASSIST2009")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_students", type=int, default=0)
    args = parser.parse_args()

    print(f"[{args.dataset}] BKT fairness analysis", flush=True)

    # Load data
    base = os.path.join("Datasets", args.dataset)
    qs_map = load_ques_skill_map(base)
    num_c = max(qs_map.values()) + 1
    train_data = load_6line_data(os.path.join(base, "train_test", "train_all_feature.txt"))
    test_data = load_6line_data(os.path.join(base, "train_test", "test_all_feature.txt"))
    all_data = train_data + test_data

    # Ensure num_c covers all skill IDs in qs_map (may differ from data subset)
    num_c = max(num_c, max(qs_map.values()) + 1)

    if args.max_students > 0 and len(all_data) > args.max_students:
        np.random.seed(args.seed)
        keep = np.random.choice(len(all_data), args.max_students, replace=False)
        keep.sort()
        all_data = [all_data[i] for i in keep]
        print(f"Subsampled to {args.max_students} students", flush=True)

    # Split 80/20
    np.random.seed(args.seed)
    n = len(all_data)
    indices = np.random.permutation(n)
    split = int(n * 0.8)
    train_idx, test_idx = indices[:split], indices[split:]

    # Prepare BKT sequences
    print("Preparing BKT sequences...", flush=True)

    train_seqs = [{"qseq": all_data[i]["qseq"], "rseq": all_data[i]["rseq"]} for i in train_idx]
    test_seqs = [{"qseq": all_data[i]["qseq"], "rseq": all_data[i]["rseq"]} for i in test_idx]

    # Fit BKT
    print(f"Fitting BKT on {num_c} skills...", flush=True)
    model = BKT(num_c, qs_map=qs_map)
    model.fit(train_seqs)

    # Predict on test set
    print("Predicting on test set...", flush=True)
    all_preds = model.predict(test_seqs)

    y_true_all = []
    y_pred_all = []
    test_features = []

    for i, (seq, preds) in enumerate(zip(test_seqs, all_preds)):
        rseq = seq["rseq"]
        orig_idx = test_idx[i]
        u = all_data[orig_idx]

        # Use shifted predictions (predict t+1 from t)
        for t in range(len(rseq) - 1):
            y_true_all.append(rseq[t + 1])
            y_pred_all.append(preds[t])

        test_features.append({
            "seq_len": len(rseq),
            "correctness": np.mean(rseq),
            "rt_mean": np.mean(u["rtseq"]),
            "retry_count": max(0, int(np.max(u["attseq"])) - 1),
            "has_retry": int(np.max(u["attseq"]) > 1),
        })

    y_true = np.array(y_true_all)
    y_pred = np.array(y_pred_all)

    overall_auc = roc_auc_score(y_true, y_pred)
    overall_ece, _ = expected_calibration_error(y_true, y_pred, n_bins=10)
    print(f"Overall AUC={overall_auc:.4f}, ECE={overall_ece:.4f}", flush=True)

    # Subgroup analysis
    test_subgroups = get_subgroups_fine(test_features)
    results = {
        "model": "BKT",
        "dataset": args.dataset,
        "overall_auc": float(overall_auc),
        "overall_ece": float(overall_ece),
        "n_test": len(test_idx),
        "subgroup_metrics": {},
    }

    for dim, subs in test_subgroups.items():
        dim_metrics = {}
        for name, idx in subs.items():
            m = compute_subgroup_metrics(y_true, y_pred, idx)
            dim_metrics[name] = m
        auc_gap, ece_gap = compute_gap(dim_metrics)

        perm_gap, perm_p, best_grp, worst_grp, effect_d = pairwise_permutation_test(
            y_true, y_pred, subs, n_permutations=500, seed=args.seed
        )

        results["subgroup_metrics"][dim] = {
            "subgroups": {k: v for k, v in dim_metrics.items() if v is not None},
            "auc_gap": float(auc_gap),
            "ece_gap": float(ece_gap),
            "perm_p_value": float(perm_p),
            "effect_size_d": float(effect_d),
            "best_group": best_grp,
            "worst_group": worst_grp,
        }

        sig = "*" if perm_p < 0.05 else ""
        print(f"  {dim:12s}: gap={auc_gap:.4f}, p={perm_p:.4f}{sig}, d={effect_d:.2f}", flush=True)

    # Save
    outfile = os.path.join(os.path.dirname(__file__), "..", "results", "robustness", f"bkt_fairness_{args.dataset}.json")
    with open(outfile, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {outfile}", flush=True)


if __name__ == "__main__":
    main()
