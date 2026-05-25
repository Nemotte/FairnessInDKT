"""Controlled Fairness v2: coarser strata for robust estimates.

Use theta terciles (3 strata) + feature median split (2 groups per dim)
= 6 cells per dimension, ~130+ students per cell.

This avoids the small-sample artifact in v1 (theta quintiles × feature quintiles).
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ms_kt_opt.data import load_6line_data, KTDataset, load_ques_skill_map
from ms_kt_opt.irt import fit_irt_from_data
from ms_kt_opt.model import DKT_LSTM, AKT, LPKT

MODELS = {"DKT-LSTM": DKT_LSTM, "AKT": AKT, "LPKT": LPKT}


def get_subgroups_binary(features):
    """Median-split subgroups for robust estimation."""
    groups = {}
    seq_lens = np.array([f["seq_len"] for f in features])
    med = np.median(seq_lens)
    groups["activity"] = {
        "low": [i for i, v in enumerate(seq_lens) if v < med],
        "high": [i for i, v in enumerate(seq_lens) if v >= med],
    }
    correctness = np.array([f["correctness"] for f in features])
    med = np.median(correctness)
    groups["performance"] = {
        "low": [i for i, v in enumerate(correctness) if v < med],
        "high": [i for i, v in enumerate(correctness) if v >= med],
    }
    rt_means = np.array([f["rt_mean"] for f in features])
    med = np.median(rt_means)
    groups["speed"] = {
        "low": [i for i, v in enumerate(rt_means) if v < med],
        "high": [i for i, v in enumerate(rt_means) if v >= med],
    }
    retry_counts = [f["retry_count"] for f in features]
    groups["retry"] = {
        "none": [i for i, v in enumerate(retry_counts) if v == 0],
        "any": [i for i, v in enumerate(retry_counts) if v > 0],
    }
    return groups


def get_subgroups_fine(features):
    """Quintile subgroups for comparison."""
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


def compute_subgroup_auc(y_true, y_pred, indices):
    if len(indices) < 15:
        return None
    yt = y_true[indices]
    yp = y_pred[indices]
    if len(set(yt)) < 2:
        return None
    return {"auc": float(roc_auc_score(yt, yp)), "n": len(indices)}


def train_model(model, train_loader, test_loader, device, epochs=50):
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


def get_test_predictions(model, dataset, test_idx, device):
    subset = Subset(dataset, test_idx)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ASSIST2009")
    parser.add_argument("--model", default="DKT-LSTM")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_students", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.dataset}] Controlled fairness v2: {args.model}, device={device}", flush=True)

    # Load data
    base = os.path.join("Datasets", args.dataset)
    qs_map = load_ques_skill_map(base)
    num_c = max(qs_map.values()) + 1
    train_data = load_6line_data(os.path.join(base, "train_test", "train_all_feature.txt"))
    test_data = load_6line_data(os.path.join(base, "train_test", "test_all_feature.txt"))
    all_data = train_data + test_data

    # IRT theta
    print("Fitting IRT...", flush=True)
    theta, _ = fit_irt_from_data(all_data)

    if args.max_students > 0 and len(all_data) > args.max_students:
        np.random.seed(args.seed)
        keep = np.random.choice(len(all_data), args.max_students, replace=False)
        keep.sort()
        all_data = [all_data[i] for i in keep]
        theta = theta[keep]

    # Features
    features = []
    for i, u in enumerate(all_data):
        features.append({
            "seq_len": len(u["rseq"]),
            "correctness": np.mean(u["rseq"]),
            "rt_mean": np.mean(u["rtseq"]),
            "retry_count": max(0, int(np.max(u["attseq"])) - 1),
            "has_retry": int(np.max(u["attseq"]) > 1),
            "theta": float(theta[i]),
        })

    # Train/test split
    np.random.seed(args.seed)
    n = len(all_data)
    indices = np.random.permutation(n)
    split = int(n * 0.8)
    train_idx, test_idx = indices[:split], indices[split:]

    dataset = KTDataset(all_data, num_c, 200, qs_map)
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=64, shuffle=True)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=64, shuffle=False)

    # Train model
    print(f"Training {args.model}...", flush=True)
    model_cls = MODELS[args.model]
    model = model_cls(num_c, emb_size=64).to(device)
    model, best_auc = train_model(model, train_loader, test_loader, device, args.epochs)
    print(f"Overall AUC: {best_auc:.4f}", flush=True)

    # Get test predictions
    y_true, y_pred = get_test_predictions(model, dataset, test_idx, device)
    test_features = [features[i] for i in test_idx]
    test_theta = np.array([f["theta"] for f in test_features])

    # === Uncontrolled gaps (fine: quintiles) ===
    print("\n=== Uncontrolled Gaps (quintile subgroups) ===", flush=True)
    fine_subgroups = get_subgroups_fine(test_features)
    uncontrolled_fine = {}
    for dim, subs in fine_subgroups.items():
        dim_metrics = {}
        for name, idx in subs.items():
            m = compute_subgroup_auc(y_true, y_pred, idx)
            dim_metrics[name] = m
        gap = compute_gap(dim_metrics)
        uncontrolled_fine[dim] = gap
        valid = {k: v for k, v in dim_metrics.items() if v is not None}
        aucs = [v["auc"] for v in valid.values()]
        ns = [v["n"] for v in valid.values()]
        print(f"  {dim:12s}: gap={gap:.4f} (n per group: {ns})", flush=True)

    # === Uncontrolled gaps (binary: median split) ===
    print("\n=== Uncontrolled Gaps (binary subgroups) ===", flush=True)
    binary_subgroups = get_subgroups_binary(test_features)
    uncontrolled_binary = {}
    for dim, subs in binary_subgroups.items():
        dim_metrics = {}
        for name, idx in subs.items():
            m = compute_subgroup_auc(y_true, y_pred, idx)
            dim_metrics[name] = m
        gap = compute_gap(dim_metrics)
        uncontrolled_binary[dim] = gap
        valid = {k: v for k, v in dim_metrics.items() if v is not None}
        aucs = [v["auc"] for v in valid.values()]
        ns = [v["n"] for v in valid.values()]
        print(f"  {dim:12s}: gap={gap:.4f} (AUCs: {[f'{a:.3f}' for a in aucs]}, n: {ns})", flush=True)

    # === Controlled gaps: within theta terciles, binary subgroups ===
    theta_terciles = np.percentile(test_theta, [33.3, 66.7])
    print(f"\n=== Controlled Gaps (theta terciles × binary subgroups) ===", flush=True)
    print(f"Theta tercile boundaries: {[f'{q:.2f}' for q in theta_terciles]}", flush=True)

    controlled_results = {}
    for qi in range(3):
        lo = theta_terciles[qi - 1] if qi > 0 else -np.inf
        hi = theta_terciles[qi] if qi < 2 else np.inf
        stratum_idx = [i for i, t in enumerate(test_theta) if (t > lo if qi > 0 else True) and (t <= hi if qi < 2 else True)]

        if len(stratum_idx) < 30:
            print(f"  T{qi+1} (n={len(stratum_idx)}): too few, skipping", flush=True)
            continue

        print(f"\n  T{qi+1} (n={len(stratum_idx)}, theta: {lo:.2f}-{hi:.2f}):", flush=True)
        stratum_features = [test_features[i] for i in stratum_idx]

        stratum_subgroups = get_subgroups_binary(stratum_features)
        stratum_gaps = {}

        for dim, subs in stratum_subgroups.items():
            dim_metrics = {}
            for name, idx_local in subs.items():
                idx_global = [stratum_idx[j] for j in idx_local if j < len(stratum_idx)]
                m = compute_subgroup_auc(y_true, y_pred, idx_global)
                dim_metrics[name] = m
            gap = compute_gap(dim_metrics)
            stratum_gaps[dim] = gap
            valid = {k: v for k, v in dim_metrics.items() if v is not None}
            aucs = [v["auc"] for v in valid.values()]
            ns = [v["n"] for v in valid.values()]
            print(f"    {dim:12s}: gap={gap:.4f} (AUCs: {[f'{a:.3f}' for a in aucs]}, n: {ns})", flush=True)

        controlled_results[f"T{qi+1}"] = {
            "n": len(stratum_idx),
            "theta_range": [float(lo), float(hi)],
            "gaps": stratum_gaps,
        }

    # === Also do controlled gaps with fine subgroups (quintiles) within theta terciles ===
    print(f"\n=== Controlled Gaps (theta terciles × quintile subgroups) ===", flush=True)
    controlled_fine_results = {}
    for qi in range(3):
        lo = theta_terciles[qi - 1] if qi > 0 else -np.inf
        hi = theta_terciles[qi] if qi < 2 else np.inf
        stratum_idx = [i for i, t in enumerate(test_theta) if (t > lo if qi > 0 else True) and (t <= hi if qi < 2 else True)]

        if len(stratum_idx) < 50:
            continue

        stratum_features = [test_features[i] for i in stratum_idx]
        stratum_subgroups = get_subgroups_fine(stratum_features)
        stratum_gaps = {}

        print(f"\n  T{qi+1} (n={len(stratum_idx)}):", flush=True)
        for dim, subs in stratum_subgroups.items():
            dim_metrics = {}
            for name, idx_local in subs.items():
                idx_global = [stratum_idx[j] for j in idx_local if j < len(stratum_idx)]
                m = compute_subgroup_auc(y_true, y_pred, idx_global)
                dim_metrics[name] = m
            gap = compute_gap(dim_metrics)
            stratum_gaps[dim] = gap
            valid = {k: v for k, v in dim_metrics.items() if v is not None}
            ns = [v["n"] for v in valid.values()]
            print(f"    {dim:12s}: gap={gap:.4f} (n per group: {ns})", flush=True)

        controlled_fine_results[f"T{qi+1}"] = {
            "n": len(stratum_idx),
            "theta_range": [float(lo), float(hi)],
            "gaps": stratum_gaps,
        }

    # === Summary ===
    print(f"\n{'='*70}", flush=True)
    print(f"Summary: Uncontrolled vs Controlled (binary subgroups within theta terciles)", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"{'Dimension':12s} | {'Uncontrolled':>12s} | {'Controlled':>12s} | {'Ratio':>8s} | {'Interpretation':>25s}")
    print("-" * 80)

    summary = {}
    for dim in ["activity", "performance", "speed", "retry"]:
        controlled_gaps = [v["gaps"][dim] for v in controlled_results.values() if dim in v["gaps"]]
        mean_controlled = np.mean(controlled_gaps) if controlled_gaps else 0
        uncontrolled_gap = uncontrolled_binary[dim]
        ratio = mean_controlled / uncontrolled_gap if uncontrolled_gap > 0 else 0

        if ratio < 0.3:
            interp = "CONFOUNDED by theta"
        elif ratio < 0.7:
            interp = "PARTIALLY confounded"
        elif ratio > 1.5:
            interp = "PERSISTS (amplified in strata)"
        else:
            interp = "PERSISTS (real gap)"

        print(f"{dim:12s} | {uncontrolled_gap:12.4f} | {mean_controlled:12.4f} | {ratio:8.2f} | {interp:>25s}")
        summary[dim] = {
            "uncontrolled_binary": float(uncontrolled_gap),
            "uncontrolled_fine": float(uncontrolled_fine.get(dim, 0)),
            "controlled_mean": float(mean_controlled),
            "controlled_per_tercile": {k: float(v["gaps"].get(dim, 0)) for k, v in controlled_results.items()},
            "ratio": float(ratio),
            "interpretation": interp,
        }

    # Save
    result = {
        "dataset": args.dataset,
        "model": args.model,
        "overall_auc": float(best_auc),
        "n_test": len(test_idx),
        "theta_tercile_boundaries": [float(q) for q in theta_terciles],
        "uncontrolled_fine_gaps": uncontrolled_fine,
        "uncontrolled_binary_gaps": uncontrolled_binary,
        "controlled_binary_results": controlled_results,
        "controlled_fine_results": controlled_fine_results,
        "summary": summary,
    }
    outfile = os.path.join(os.path.dirname(__file__), "..", "results", "confound", f"controlled_fairness_{args.dataset}.json")
    with open(outfile, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {outfile}", flush=True)


if __name__ == "__main__":
    main()
