"""5-Fold Cross-Validation Fairness Analysis.

Eliminates single-split randomness by averaging fairness metrics over 5 folds.
Reports mean ± std for all gaps, with per-fold permutation test p-values.
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ms_kt_opt.data import load_6line_data, KTDataset, load_ques_skill_map
from ms_kt_opt.irt import fit_irt_from_data
from ms_kt_opt.metrics import (
    expected_calibration_error, bootstrap_auc,
    permutation_test_gap, pairwise_permutation_test
)
from ms_kt_opt.model import DKT_LSTM, AKT, LPKT


MODELS = {
    "DKT-LSTM": DKT_LSTM,
    "AKT": AKT,
    "LPKT": LPKT,
}


def compute_student_features(all_data, theta):
    features = []
    for i, u in enumerate(all_data):
        features.append({
            "seq_len": len(u["rseq"]),
            "correctness": np.mean(u["rseq"]),
            "rt_mean": np.mean(u["rtseq"]),
            "att_mean": np.mean(u["attseq"]),
            "retry_count": max(0, int(np.max(u["attseq"])) - 1),
            "has_retry": int(np.max(u["attseq"]) > 1),
            "theta": theta[i],
        })
    return features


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


def compute_subgroup_metrics(y_true, y_pred, indices, n_bootstrap=0):
    if len(indices) < 20:
        return None
    yt = y_true[indices]
    yp = y_pred[indices]
    if len(set(yt)) < 2:
        return None
    auc = roc_auc_score(yt, yp)
    ece, _ = expected_calibration_error(yt, yp, n_bins=10)
    result = {"auc": float(auc), "ece": float(ece), "n": len(indices)}
    if n_bootstrap > 0:
        _, ci_lo, ci_hi = bootstrap_auc(yt, yp, n_bootstrap=n_bootstrap)
        result["auc_ci"] = [float(ci_lo), float(ci_hi)]
    return result


def train_and_evaluate(model, train_loader, test_loader, device, epochs, model_name):
    """Train with early stopping, return best model and test AUC."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_auc = 0
    best_state = None
    patience = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            c = batch["cseqs"].to(device)
            r = batch["rseqs"].to(device)
            rt = batch["rtseqs"].to(device)
            att = batch["attseqs"].to(device)
            cshft = batch["shft_cseqs"].to(device)
            rshft = batch["shft_rseqs"].to(device)
            sm = batch["smasks"].to(device)
            y_pred, aux = model(c, r, rt, att, cshft)
            loss = F.binary_cross_entropy(y_pred[sm], rshft[sm])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            y_true, y_pred_list = [], []
            with torch.no_grad():
                for batch in test_loader:
                    c = batch["cseqs"].to(device)
                    r = batch["rseqs"].to(device)
                    rt = batch["rtseqs"].to(device)
                    att = batch["attseqs"].to(device)
                    cshft = batch["shft_cseqs"].to(device)
                    rshft = batch["shft_rseqs"].to(device)
                    sm = batch["smasks"].to(device)
                    pred, _ = model(c, r, rt, att, cshft)
                    y_true.extend(rshft[sm].cpu().numpy())
                    y_pred_list.extend(pred[sm].cpu().numpy())
            auc = roc_auc_score(y_true, y_pred_list)
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
            if patience >= 6:
                break

    if best_state:
        model.load_state_dict(best_state)
    return model, best_auc


def collect_predictions(model, dataset, indices, device, batch_size=64):
    """Collect y_true and y_pred for given indices."""
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False)
    model.eval()
    y_true, y_pred_list = [], []
    with torch.no_grad():
        for batch in loader:
            c = batch["cseqs"].to(device)
            r = batch["rseqs"].to(device)
            rt = batch["rtseqs"].to(device)
            att = batch["attseqs"].to(device)
            cshft = batch["shft_cseqs"].to(device)
            rshft = batch["shft_rseqs"].to(device)
            sm = batch["smasks"].to(device)
            pred, _ = model(c, r, rt, att, cshft)
            y_true.extend(rshft[sm].cpu().numpy())
            y_pred_list.extend(pred[sm].cpu().numpy())
    return np.array(y_true), np.array(y_pred_list)


def evaluate_fold(model, dataset, test_idx, test_features, device, batch_size=64):
    """Evaluate fairness metrics for one fold."""
    y_true, y_pred = collect_predictions(model, dataset, test_idx, device, batch_size)
    if len(set(y_true)) < 2:
        return None

    overall_auc = roc_auc_score(y_true, y_pred)
    overall_ece, _ = expected_calibration_error(y_true, y_pred, n_bins=10)

    # Subgroups on test set
    test_subgroups = get_subgroups_fine(test_features)
    gaps = {}
    for dim, subs in test_subgroups.items():
        dim_metrics = {}
        for name, idx in subs.items():
            m = compute_subgroup_metrics(y_true, y_pred, idx, n_bootstrap=0)
            dim_metrics[name] = m
        auc_gap, ece_gap = compute_gap(dim_metrics)

        # Permutation test
        perm_gap, perm_p, best_grp, worst_grp, effect_d = pairwise_permutation_test(
            y_true, y_pred, subs, n_permutations=500, seed=42
        )
        gaps[dim] = {
            "auc_gap": float(auc_gap),
            "ece_gap": float(ece_gap),
            "perm_p_value": float(perm_p),
            "effect_size_d": float(effect_d),
        }

    return {
        "overall_auc": float(overall_auc),
        "overall_ece": float(overall_ece),
        "gaps": gaps,
        "n_test": len(test_idx),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ASSIST2009")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--max_students", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.dataset}] device={device}, {args.n_folds}-fold CV", flush=True)

    # Load data
    base = os.path.join("Datasets", args.dataset)
    qs_map = load_ques_skill_map(base)
    num_c = max(qs_map.values()) + 1
    train_data = load_6line_data(os.path.join(base, "train_test", "train_all_feature.txt"))
    test_data = load_6line_data(os.path.join(base, "train_test", "test_all_feature.txt"))
    all_data = train_data + test_data

    # IRT on all data
    print("Fitting IRT...", flush=True)
    theta, _ = fit_irt_from_data(all_data)

    # Subsample if needed
    if args.max_students > 0 and len(all_data) > args.max_students:
        np.random.seed(args.seed)
        keep = np.random.choice(len(all_data), args.max_students, replace=False)
        keep.sort()
        all_data = [all_data[i] for i in keep]
        theta = theta[keep]
        print(f"Subsampled to {args.max_students} students", flush=True)
    features = compute_student_features(all_data, theta)

    # K-Fold split
    n = len(all_data)
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    dataset = KTDataset(all_data, num_c, 200, qs_map)

    # Results container: model -> fold -> results
    all_results = {name: [] for name in MODELS}

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(range(n))):
        print(f"\n{'='*50}", flush=True)
        print(f"Fold {fold_idx + 1}/{args.n_folds} (train={len(train_idx)}, test={len(test_idx)})", flush=True)
        print(f"{'='*50}", flush=True)

        train_features = [features[i] for i in train_idx]
        test_features = [features[i] for i in test_idx]
        train_ds = Subset(dataset, train_idx)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        test_ds = Subset(dataset, test_idx)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

        for model_name, model_cls in MODELS.items():
            print(f"  Training {model_name}...", flush=True)
            torch.manual_seed(args.seed + fold_idx)
            np.random.seed(args.seed + fold_idx)

            model = model_cls(num_c, emb_size=64).to(device)
            model, best_auc = train_and_evaluate(
                model, train_loader, test_loader, device, args.epochs, model_name
            )

            # Evaluate fairness
            fold_result = evaluate_fold(
                model, dataset, test_idx, test_features, device, args.batch_size
            )
            if fold_result:
                fold_result["fold"] = fold_idx
                all_results[model_name].append(fold_result)
                print(f"    AUC={fold_result['overall_auc']:.4f}", flush=True)
                for dim, g in fold_result["gaps"].items():
                    p_str = f"p={g['perm_p_value']:.3f}" if g['perm_p_value'] < 0.05 else "n.s."
                    print(f"    {dim}: gap={g['auc_gap']:.4f}, {p_str}", flush=True)

    # === Summary ===
    print(f"\n{'='*60}", flush=True)
    print(f"5-Fold CV Summary: {args.dataset}", flush=True)
    print(f"{'='*60}", flush=True)

    summary = {}
    for model_name, fold_results in all_results.items():
        if not fold_results:
            continue
        print(f"\n{model_name} ({len(fold_results)} folds):")

        aucs = [f["overall_auc"] for f in fold_results]
        print(f"  Overall AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

        dim_summary = {}
        for dim in ["activity", "performance", "speed", "retry"]:
            gaps = [f["gaps"][dim]["auc_gap"] for f in fold_results]
            ps = [f["gaps"][dim]["perm_p_value"] for f in fold_results]
            ds = [f["gaps"][dim]["effect_size_d"] for f in fold_results]

            mean_gap = np.mean(gaps)
            std_gap = np.std(gaps)
            sig_folds = sum(1 for p in ps if p < 0.05)

            dim_summary[dim] = {
                "mean_gap": float(mean_gap),
                "std_gap": float(std_gap),
                "mean_p": float(np.mean(ps)),
                "sig_folds": int(sig_folds),
                "mean_d": float(np.mean(ds)),
                "all_gaps": [float(g) for g in gaps],
                "all_ps": [float(p) for p in ps],
            }

            print(f"  {dim:12s}: gap={mean_gap:.4f} ± {std_gap:.4f}, "
                  f"sig={sig_folds}/{len(fold_results)} folds, "
                  f"d={np.mean(ds):.2f}")

        summary[model_name] = {
            "mean_auc": float(np.mean(aucs)),
            "std_auc": float(np.std(aucs)),
            "dims": dim_summary,
        }

    # Save
    output = {
        "dataset": args.dataset,
        "n_folds": args.n_folds,
        "seed": args.seed,
        "summary": summary,
        "per_fold": {name: results for name, results in all_results.items()},
    }
    outfile = os.path.join(os.path.dirname(__file__), "..", "results", "fairness", f"5fold_fairness_{args.dataset}.json")
    with open(outfile, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {outfile}", flush=True)


if __name__ == "__main__":
    main()
