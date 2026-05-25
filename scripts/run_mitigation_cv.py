"""IRT-Adaptive Reweighting Mitigation under 5-Fold CV.

Validates mitigation is not overfitting to single split.
Reports per-fold gap reduction, mean ± std.
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ms_kt_opt.data import load_6line_data, KTDataset, load_ques_skill_map
from ms_kt_opt.irt import fit_irt_from_data
from ms_kt_opt.metrics import expected_calibration_error, pairwise_permutation_test
from ms_kt_opt.model import DKT_LSTM, AKT, LPKT


MODELS = {
    "DKT-LSTM": DKT_LSTM,
    "AKT": AKT,
    "LPKT": LPKT,
}


def compute_sample_weights(features, alpha, beta):
    thetas = np.array([f["theta"] for f in features])
    retries = np.array([f["has_retry"] for f in features])
    median_theta = np.median(thetas)
    weights = (1 + alpha * np.abs(thetas - median_theta)) * (1 + beta * retries)
    return weights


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
    return max(aucs) - min(aucs), 0.0


def compute_subgroup_metrics(y_true, y_pred, indices):
    if len(indices) < 20:
        return None
    yt = y_true[indices]
    yp = y_pred[indices]
    if len(set(yt)) < 2:
        return None
    auc = roc_auc_score(yt, yp)
    return {"auc": float(auc), "n": len(indices)}


def train_model(model, train_loader, test_loader, device, epochs):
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
            y_pred, _ = model(c, r, rt, att, cshft)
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


def evaluate_fold(model, dataset, test_idx, test_features, device):
    subset = Subset(dataset, test_idx)
    loader = DataLoader(subset, batch_size=64, shuffle=False)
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

    yt = np.array(y_true)
    yp = np.array(y_pred_list)
    if len(set(yt)) < 2:
        return None

    overall_auc = roc_auc_score(yt, yp)
    test_subgroups = get_subgroups_fine(test_features)
    gaps = {}
    for dim, subs in test_subgroups.items():
        dim_metrics = {}
        for name, idx in subs.items():
            m = compute_subgroup_metrics(yt, yp, idx)
            dim_metrics[name] = m
        auc_gap, _ = compute_gap(dim_metrics)
        gaps[dim] = float(auc_gap)

    return {"auc": float(overall_auc), "gaps": gaps, "max_gap": max(gaps.values())}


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
    print(f"[{args.dataset}] Mitigation CV, device={device}", flush=True)

    # Load data
    base = os.path.join("Datasets", args.dataset)
    qs_map = load_ques_skill_map(base)
    num_c = max(qs_map.values()) + 1
    train_data = load_6line_data(os.path.join(base, "train_test", "train_all_feature.txt"))
    test_data = load_6line_data(os.path.join(base, "train_test", "test_all_feature.txt"))
    all_data = train_data + test_data

    # IRT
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

    n = len(all_data)
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    dataset = KTDataset(all_data, num_c, 200, qs_map)

    # Hyperparameter grid
    alpha_values = [0, 0.5, 1.0]
    beta_values = [0, 0.5, 1.0, 2.0]

    # Results: model -> (alpha, beta) -> fold results
    all_results = {}

    for model_name, model_cls in MODELS.items():
        print(f"\n{'='*50}", flush=True)
        print(f"Model: {model_name}", flush=True)

        config_results = {}

        for alpha in alpha_values:
            for beta in beta_values:
                fold_results = []

                for fold_idx, (train_idx, test_idx) in enumerate(kf.split(range(n))):
                    torch.manual_seed(args.seed + fold_idx)
                    np.random.seed(args.seed + fold_idx)

                    # Compute weights
                    train_features = [features[i] for i in train_idx]
                    weights = compute_sample_weights(train_features, alpha, beta)

                    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
                    train_loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler)
                    test_ds = Subset(dataset, test_idx)
                    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

                    model = model_cls(num_c, emb_size=64).to(device)
                    model, best_auc = train_model(model, train_loader, test_loader, device, args.epochs)

                    test_features = [features[i] for i in test_idx]
                    result = evaluate_fold(model, dataset, test_idx, test_features, device)
                    if result:
                        fold_results.append(result)

                if fold_results:
                    mean_auc = np.mean([r["auc"] for r in fold_results])
                    mean_max_gap = np.mean([r["max_gap"] for r in fold_results])
                    dim_gaps = {}
                    for dim in ["activity", "performance", "speed", "retry"]:
                        gaps = [r["gaps"].get(dim, 0) for r in fold_results]
                        dim_gaps[dim] = {"mean": float(np.mean(gaps)), "std": float(np.std(gaps))}

                    config_results[f"a{alpha}_b{beta}"] = {
                        "alpha": alpha, "beta": beta,
                        "mean_auc": float(mean_auc),
                        "mean_max_gap": float(mean_max_gap),
                        "mean_adj": float(mean_auc - mean_max_gap),
                        "dims": dim_gaps,
                        "n_folds": len(fold_results),
                    }

                    print(f"  a={alpha:.1f} b={beta:.1f}: AUC={mean_auc:.4f}, "
                          f"max_gap={mean_max_gap:.4f}, adj={mean_auc - mean_max_gap:.4f}", flush=True)

        all_results[model_name] = config_results

    # Summary
    print(f"\n{'='*60}", flush=True)
    print(f"Mitigation CV Summary: {args.dataset}", flush=True)
    print(f"{'='*60}")

    for model_name, configs in all_results.items():
        print(f"\n{model_name}:")
        print(f"  {'alpha':>5s} {'beta':>5s} | {'AUC':>6s} | {'Gap':>6s} | {'Adj':>6s}")
        print(f"  {'-'*35}")
        sorted_configs = sorted(configs.values(), key=lambda x: -x["mean_adj"])
        for r in sorted_configs:
            print(f"  {r['alpha']:5.1f} {r['beta']:5.1f} | {r['mean_auc']:.4f} | "
                  f"{r['mean_max_gap']:.4f} | {r['mean_adj']:.4f}")

    # Save
    outfile = os.path.join(os.path.dirname(__file__), "..", "results", "mitigation", f"mitigation_{args.dataset}.json")
    with open(outfile, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {outfile}", flush=True)


if __name__ == "__main__":
    main()
