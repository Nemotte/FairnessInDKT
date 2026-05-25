"""Post-hoc Calibration for KT Fairness.

After training, fit per-subgroup temperature scaling to adjust predictions.
This is a post-processing approach that doesn't change training.

For each subgroup:
1. Find optimal temperature T that minimizes NLL on calibration set
2. Apply: calibrated_pred = sigmoid(logit(pred) / T)
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from scipy.optimize import minimize_scalar

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ms_kt_opt.data import load_6line_data, KTDataset, load_ques_skill_map
from ms_kt_opt.irt import fit_irt_from_data
from ms_kt_opt.model import DKT_LSTM, AKT, LPKT


MODELS = {"DKT-LSTM": DKT_LSTM, "AKT": AKT, "LPKT": LPKT}


def compute_subgroup_labels(features):
    n = len(features)
    labels = {}

    seq_lens = np.array([f["seq_len"] for f in features])
    quintiles = np.percentile(seq_lens, [20, 40, 60, 80])
    labels["activity"] = np.digitize(seq_lens, quintiles)

    correctness = np.array([f["correctness"] for f in features])
    quintiles = np.percentile(correctness, [20, 40, 60, 80])
    labels["performance"] = np.digitize(correctness, quintiles)

    rt_means = np.array([f["rt_mean"] for f in features])
    quintiles = np.percentile(rt_means, [20, 40, 60, 80])
    labels["speed"] = np.digitize(rt_means, quintiles)

    retry_counts = np.array([f["retry_count"] for f in features])
    retry_labels = np.zeros(n, dtype=int)
    retry_labels[retry_counts == 1] = 1
    retry_labels[(retry_counts >= 2) & (retry_counts <= 3)] = 2
    retry_labels[retry_counts >= 4] = 3
    labels["retry"] = retry_labels

    return labels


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
        return 0.0
    aucs = [v["auc"] for v in valid.values()]
    return max(aucs) - min(aucs)


def compute_subgroup_metrics(y_true, y_pred, indices):
    if len(indices) < 20:
        return None
    yt = y_true[indices]
    yp = y_pred[indices]
    if len(set(yt)) < 2:
        return None
    return {"auc": float(roc_auc_score(yt, yp)), "n": len(indices)}


def train_model(model, train_loader, test_loader, device, epochs):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_auc, best_state, patience = 0, None, 0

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
            pred, _ = model(c, r, rt, att, cshft)
            loss = F.binary_cross_entropy(pred[sm], rshft[sm])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            yt, yp = [], []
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
                    yt.extend(rshft[sm].cpu().numpy())
                    yp.extend(pred[sm].cpu().numpy())
            auc = roc_auc_score(yt, yp)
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


def get_predictions(model, dataset, indices, device):
    """Get per-student predictions."""
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=64, shuffle=False)
    model.eval()
    yt, yp = [], []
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
            yt.extend(rshft[sm].cpu().numpy())
            yp.extend(pred[sm].cpu().numpy())
    return np.array(yt), np.array(yp)


def get_predictions_with_mapping(model, dataset, indices, features, device):
    """Get predictions with per-timestep student index mapping."""
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=64, shuffle=False)
    model.eval()
    yt, yp, student_map = [], [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            c = batch["cseqs"].to(device)
            r = batch["rseqs"].to(device)
            rt = batch["rtseqs"].to(device)
            att = batch["attseqs"].to(device)
            cshft = batch["shft_cseqs"].to(device)
            rshft = batch["shft_rseqs"].to(device)
            sm = batch["smasks"].to(device)
            pred, _ = model(c, r, rt, att, cshft)

            batch_size = c.shape[0]
            for b in range(batch_size):
                n_valid = sm[b].sum().item()
                global_idx = indices[batch_idx * loader.batch_size + b]
                yt.extend(rshft[b][sm[b]].cpu().numpy())
                yp.extend(pred[b][sm[b]].cpu().numpy())
                student_map.extend([global_idx] * int(n_valid))

    return np.array(yt), np.array(yp), np.array(student_map)


def fit_temperature(y_true, y_pred):
    """Find optimal temperature to minimize NLL."""
    # Clip predictions to avoid log(0)
    eps = 1e-6
    y_pred = np.clip(y_pred, eps, 1 - eps)

    def nll(temp):
        # Apply temperature scaling in logit space
        logits = np.log(y_pred / (1 - y_pred))
        scaled_logits = logits / temp
        scaled_pred = 1 / (1 + np.exp(-scaled_logits))
        scaled_pred = np.clip(scaled_pred, eps, 1 - eps)
        nll_val = -np.mean(y_true * np.log(scaled_pred) + (1 - y_true) * np.log(1 - scaled_pred))
        return nll_val

    # Search for optimal temperature
    result = minimize_scalar(nll, bounds=(0.1, 10.0), method='bounded')
    return result.x


def apply_temperature(y_pred, temp):
    """Apply temperature scaling."""
    eps = 1e-6
    y_pred = np.clip(y_pred, eps, 1 - eps)
    logits = np.log(y_pred / (1 - y_pred))
    scaled_logits = logits / temp
    return 1 / (1 + np.exp(-scaled_logits))


def evaluate_with_calibration(model, dataset, subgroup_labels, features,
                               cal_indices, eval_indices, dims, device):
    """Evaluate with per-subgroup temperature scaling.

    1. Get predictions on cal set -> fit temperatures
    2. Get predictions on eval set -> apply temperatures
    3. Compare original vs calibrated gaps
    """
    # Get predictions on calibration set
    cal_true, cal_pred, cal_student_map = get_predictions_with_mapping(
        model, dataset, cal_indices, features, device
    )
    # Get predictions on evaluation set
    eval_true, eval_pred, eval_student_map = get_predictions_with_mapping(
        model, dataset, eval_indices, features, device
    )

    # Fit temperature per subgroup (on calibration set)
    temperatures = {}
    for dim in dims:
        temperatures[dim] = {}
        cal_labels = subgroup_labels[dim][cal_student_map]
        for g in np.unique(cal_labels):
            mask = cal_labels == g
            if mask.sum() >= 10 and len(set(cal_true[mask])) >= 2:
                temp = fit_temperature(cal_true[mask], cal_pred[mask])
                temperatures[dim][int(g)] = float(temp)
            else:
                temperatures[dim][int(g)] = 1.0

    # Apply calibration to eval set (use primary dimension)
    calibrated_pred = eval_pred.copy()
    primary_dim = dims[0]
    eval_labels = subgroup_labels[primary_dim][eval_student_map]

    for g in np.unique(eval_labels):
        mask = eval_labels == g
        if mask.sum() > 0:
            temp = temperatures[primary_dim].get(int(g), 1.0)
            calibrated_pred[mask] = apply_temperature(eval_pred[mask], temp)

    if len(set(eval_true)) < 2:
        return None

    original_auc = roc_auc_score(eval_true, eval_pred)
    calibrated_auc = roc_auc_score(eval_true, calibrated_pred)

    # Compute gaps on eval set (original and calibrated)
    eval_subgroups = get_subgroups_fine([features[i] for i in eval_indices])
    original_gaps = {}
    calibrated_gaps = {}
    for dim, subs in eval_subgroups.items():
        orig_metrics = {}
        cal_metrics = {}
        for name, idx in subs.items():
            if len(idx) < 20:
                continue
            yt_sub = eval_true[idx]
            if len(set(yt_sub)) < 2:
                continue
            orig_metrics[name] = roc_auc_score(yt_sub, eval_pred[idx])
            cal_metrics[name] = roc_auc_score(yt_sub, calibrated_pred[idx])
        if len(orig_metrics) >= 2:
            orig_aucs = list(orig_metrics.values())
            cal_aucs = list(cal_metrics.values())
            original_gaps[dim] = max(orig_aucs) - min(orig_aucs)
            calibrated_gaps[dim] = max(cal_aucs) - min(cal_aucs)

    return {
        "original_auc": float(original_auc),
        "calibrated_auc": float(calibrated_auc),
        "original_gaps": original_gaps,
        "calibrated_gaps": calibrated_gaps,
        "temperatures": temperatures,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ASSIST2009")
    parser.add_argument("--model", default="DKT-LSTM")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--max_students", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.dataset}] Post-hoc Calibration: {args.model}, device={device}", flush=True)

    # Load data
    base = os.path.join("Datasets", args.dataset)
    qs_map = load_ques_skill_map(base)
    num_c = max(qs_map.values()) + 1
    train_data = load_6line_data(os.path.join(base, "train_test", "train_all_feature.txt"))
    test_data = load_6line_data(os.path.join(base, "train_test", "test_all_feature.txt"))
    all_data = train_data + test_data

    print("Fitting IRT...", flush=True)
    theta, _ = fit_irt_from_data(all_data)

    if args.max_students > 0 and len(all_data) > args.max_students:
        np.random.seed(args.seed)
        keep = np.random.choice(len(all_data), args.max_students, replace=False)
        keep.sort()
        all_data = [all_data[i] for i in keep]
        theta = theta[keep]

    features = []
    for i, u in enumerate(all_data):
        features.append({
            "seq_len": len(u["rseq"]),
            "correctness": np.mean(u["rseq"]),
            "rt_mean": np.mean(u["rtseq"]),
            "retry_count": max(0, int(np.max(u["attseq"])) - 1),
            "has_retry": int(np.max(u["attseq"]) > 1),
            "theta": theta[i],
        })

    subgroup_labels = compute_subgroup_labels(features)

    n = len(all_data)
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    dataset = KTDataset(all_data, num_c, 200, qs_map)

    dims = ["activity", "performance", "speed", "retry"]
    if args.dataset == "EdNet":
        dims = ["activity", "performance", "speed"]

    model_cls = MODELS[args.model]
    fold_results = []

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(range(n))):
        torch.manual_seed(args.seed + fold_idx)
        np.random.seed(args.seed + fold_idx)

        # Split test into calibration (50%) and evaluation (50%)
        np.random.shuffle(test_idx)
        cal_idx = test_idx[:len(test_idx)//2]
        eval_idx = test_idx[len(test_idx)//2:]

        train_loader = DataLoader(
            Subset(dataset, train_idx), batch_size=args.batch_size, shuffle=True
        )
        cal_loader = DataLoader(
            Subset(dataset, cal_idx), batch_size=args.batch_size, shuffle=False
        )

        # Train model
        model = model_cls(num_c, emb_size=64).to(device)
        model, best_auc = train_model(model, train_loader, cal_loader, device, args.epochs)

        # Evaluate with calibration
        result = evaluate_with_calibration(
            model, dataset, subgroup_labels, features,
            cal_idx, eval_idx, dims, device
        )

        if result:
            fold_results.append(result)
            orig_max_gap = max(result["original_gaps"].values()) if result["original_gaps"] else 0
            cal_max_gap = max(result["calibrated_gaps"].values()) if result["calibrated_gaps"] else 0
            print(f"  Fold {fold_idx}: AUC {result['original_auc']:.4f}→{result['calibrated_auc']:.4f}, "
                  f"max_gap {orig_max_gap:.4f}→{cal_max_gap:.4f}", flush=True)

    # Summary
    if fold_results:
        print(f"\n{'='*70}", flush=True)
        print(f"Post-hoc Calibration Summary: {args.dataset} / {args.model}", flush=True)
        print(f"{'='*70}")

        orig_aucs = [r["original_auc"] for r in fold_results]
        cal_aucs = [r["calibrated_auc"] for r in fold_results]

        print(f"\n  Overall AUC:")
        print(f"    Original:  {np.mean(orig_aucs):.4f} ± {np.std(orig_aucs):.4f}")
        print(f"    Calibrated: {np.mean(cal_aucs):.4f} ± {np.std(cal_aucs):.4f}")

        print(f"\n  Max Gap (per fold):")
        for i, r in enumerate(fold_results):
            orig_max = max(r["original_gaps"].values()) if r["original_gaps"] else 0
            cal_max = max(r["calibrated_gaps"].values()) if r["calibrated_gaps"] else 0
            print(f"    Fold {i}: {orig_max:.4f} → {cal_max:.4f}")

        print(f"\n  Per-dimension gaps (mean across folds):")
        for dim in ["activity", "performance", "speed", "retry"]:
            orig_gaps = [r["original_gaps"].get(dim, 0) for r in fold_results]
            cal_gaps = [r["calibrated_gaps"].get(dim, 0) for r in fold_results]
            print(f"    {dim:12s}: {np.mean(orig_gaps):.4f} → {np.mean(cal_gaps):.4f} "
                  f"(Δ={np.mean(cal_gaps)-np.mean(orig_gaps):+.4f})")

        # Show temperature examples
        print(f"\n  Sample temperatures (last fold):")
        last_temps = fold_results[-1]["temperatures"]
        for dim, temps in last_temps.items():
            temps_str = ", ".join(f"g{g}={t:.2f}" for g, t in sorted(temps.items()))
            print(f"    {dim}: {temps_str}")

    # Save
    output = {
        "dataset": args.dataset,
        "model": args.model,
        "method": "posthoc_calibration",
        "fold_results": fold_results,
    }
    outfile = os.path.join(os.path.dirname(__file__), "..", "results", "mitigation", f"posthoc_{args.dataset}.json")
    with open(outfile, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {outfile}", flush=True)


if __name__ == "__main__":
    main()
