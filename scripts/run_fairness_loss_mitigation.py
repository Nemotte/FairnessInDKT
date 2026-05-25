"""Fairness-Regularized Loss Mitigation under 5-Fold CV.

Loss = BCE + λ * Var(subgroup_mean_loss)

Unlike simple reweighting, this directly penalizes differences in
prediction loss across subgroups during training.
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, Dataset
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ms_kt_opt.data import load_6line_data, KTDataset, load_ques_skill_map
from ms_kt_opt.irt import fit_irt_from_data
from ms_kt_opt.model import DKT_LSTM, AKT, LPKT


MODELS = {"DKT-LSTM": DKT_LSTM, "AKT": AKT, "LPKT": LPKT}


class IndexedSubset(Dataset):
    """Subset that also returns the original index."""
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        item = self.dataset[self.indices[idx]]
        return item, self.indices[idx]


def compute_subgroup_labels(features):
    """Assign subgroup label (int) for each student on each dimension."""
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


def collate_with_index(batch_list):
    """Collate function that preserves original indices."""
    items = [b[0] for b in batch_list]
    indices = [b[1] for b in batch_list]
    # Collate the items normally
    cseqs = torch.stack([it["cseqs"] for it in items])
    rseqs = torch.stack([it["rseqs"] for it in items])
    rtseqs = torch.stack([it["rtseqs"] for it in items])
    attseqs = torch.stack([it["attseqs"] for it in items])
    shft_cseqs = torch.stack([it["shft_cseqs"] for it in items])
    shft_rseqs = torch.stack([it["shft_rseqs"] for it in items])
    smasks = torch.stack([it["smasks"] for it in items])
    return {
        "cseqs": cseqs, "rseqs": rseqs, "rtseqs": rtseqs, "attseqs": attseqs,
        "shft_cseqs": shft_cseqs, "shft_rseqs": shft_rseqs, "smasks": smasks,
        "student_indices": np.array(indices),
    }


def fairness_regularization(pred, target, mask, student_indices, subgroup_labels, dims):
    """Compute Var(subgroup_mean_loss) across subgroups for each dimension."""
    per_sample_loss = F.binary_cross_entropy(pred, target, reduction='none')
    # mask is a boolean tensor selecting valid timesteps
    valid_loss = per_sample_loss[mask]

    reg = torch.tensor(0.0, device=pred.device)
    for dim in dims:
        # Map each valid timestep to its student's subgroup label
        timestep_labels = subgroup_labels[dim][student_indices]
        # student_indices has shape [batch_size], but we need per-timestep
        # We need to expand: each student has multiple timesteps
        # mask shape: [batch_size, seq_len], student_indices shape: [batch_size]
        # We need to figure out which student each valid timestep belongs to

        # Actually, mask is already flattened in the caller. Let me handle this there.
        pass

    return reg


def compute_fairness_reg(pred, target, mask, student_indices, subgroup_labels, dims):
    """Compute fairness regularization using per-student mean loss.

    pred, target: [batch_size, seq_len]
    mask: [batch_size, seq_len] boolean
    student_indices: [batch_size] - global student index for each batch item
    subgroup_labels: dict[dim] -> numpy array of per-student subgroup labels
    """
    # Per-sample BCE loss
    per_sample_loss = F.binary_cross_entropy(pred, target, reduction='none')

    reg = torch.tensor(0.0, device=pred.device)

    for dim in dims:
        # Get subgroup label for each student in this batch
        batch_labels = subgroup_labels[dim][student_indices]  # [batch_size]

        # Compute per-student mean loss (only over valid timesteps)
        per_student_loss = []
        student_label_list = []
        for b in range(pred.shape[0]):
            m = mask[b]  # [seq_len]
            if m.sum() > 0:
                student_loss = per_sample_loss[b][m].mean()
                per_student_loss.append(student_loss)
                student_label_list.append(batch_labels[b])

        if len(per_student_loss) < 2:
            continue

        per_student_loss = torch.stack(per_student_loss)
        student_label_arr = np.array(student_label_list)

        # Compute mean loss per subgroup
        unique_groups = np.unique(student_label_arr)
        group_means = []
        for g in unique_groups:
            group_mask = torch.tensor(student_label_arr == g, device=pred.device)
            if group_mask.sum() > 0:
                group_mean = per_student_loss[group_mask].mean()
                group_means.append(group_mean)

        if len(group_means) >= 2:
            group_means_tensor = torch.stack(group_means)
            reg = reg + torch.var(group_means_tensor)

    return reg


def train_model_with_fairness(model, train_loader, test_loader, device, epochs,
                               subgroup_labels, lambda_fair, dims):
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
            student_indices = batch["student_indices"]

            pred, _ = model(c, r, rt, att, cshft)

            # Standard BCE loss
            bce_loss = F.binary_cross_entropy(pred[sm], rshft[sm])

            # Fairness regularization
            if lambda_fair > 0:
                fair_reg = compute_fairness_reg(
                    pred, rshft, sm, student_indices, subgroup_labels, dims
                )
                loss = bce_loss + lambda_fair * fair_reg
            else:
                loss = bce_loss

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


def evaluate_fold(model, dataset, test_idx, test_features, device):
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

    yt, yp = np.array(yt), np.array(yp)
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
        gaps[dim] = float(compute_gap(dim_metrics))

    return {"auc": float(overall_auc), "gaps": gaps, "max_gap": max(gaps.values())}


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
    print(f"[{args.dataset}] Fairness Loss Mitigation: {args.model}, device={device}", flush=True)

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

    # Precompute subgroup labels for ALL students
    subgroup_labels = compute_subgroup_labels(features)

    n = len(all_data)
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    dataset = KTDataset(all_data, num_c, 200, qs_map)

    # Lambda grid
    lambda_values = [0, 0.01, 0.05, 0.1, 0.5, 1.0]
    dims_to_regularize = ["activity", "performance", "speed", "retry"]
    if args.dataset == "EdNet":
        dims_to_regularize = ["activity", "performance", "speed"]

    model_cls = MODELS[args.model]
    all_results = {}

    for lam in lambda_values:
        fold_results = []
        print(f"\n  λ={lam}:", flush=True)

        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(range(n))):
            torch.manual_seed(args.seed + fold_idx)
            np.random.seed(args.seed + fold_idx)

            # Use IndexedSubset to track student indices
            train_subset = IndexedSubset(dataset, train_idx)
            train_loader = DataLoader(
                train_subset, batch_size=args.batch_size, shuffle=True,
                collate_fn=collate_with_index
            )
            test_loader = DataLoader(
                Subset(dataset, test_idx), batch_size=args.batch_size, shuffle=False
            )

            model = model_cls(num_c, emb_size=64).to(device)
            model, best_auc = train_model_with_fairness(
                model, train_loader, test_loader, device, args.epochs,
                subgroup_labels, lam, dims_to_regularize
            )

            test_features = [features[i] for i in test_idx]
            result = evaluate_fold(model, dataset, test_idx, test_features, device)
            if result:
                fold_results.append(result)
                print(f"    Fold {fold_idx}: AUC={result['auc']:.4f}, "
                      f"max_gap={result['max_gap']:.4f}", flush=True)

        if fold_results:
            mean_auc = np.mean([r["auc"] for r in fold_results])
            std_auc = np.std([r["auc"] for r in fold_results])
            mean_max_gap = np.mean([r["max_gap"] for r in fold_results])
            dim_gaps = {}
            for dim in ["activity", "performance", "speed", "retry"]:
                gaps = [r["gaps"].get(dim, 0) for r in fold_results]
                dim_gaps[dim] = {
                    "mean": float(np.mean(gaps)),
                    "std": float(np.std(gaps)),
                }

            all_results[f"lam_{lam}"] = {
                "lambda": lam,
                "mean_auc": float(mean_auc),
                "std_auc": float(std_auc),
                "mean_max_gap": float(mean_max_gap),
                "mean_adj": float(mean_auc - mean_max_gap),
                "dims": dim_gaps,
                "n_folds": len(fold_results),
            }
            print(f"    => AUC={mean_auc:.4f}±{std_auc:.4f}, "
                  f"max_gap={mean_max_gap:.4f}, adj={mean_auc - mean_max_gap:.4f}",
                  flush=True)

    # Summary
    print(f"\n{'='*70}", flush=True)
    print(f"Fairness Loss Mitigation Summary: {args.dataset} / {args.model}", flush=True)
    print(f"{'='*70}")
    print(f"  {'λ':>6s} | {'AUC':>10s} | {'Max Gap':>10s} | {'Adj AUC':>10s} | "
          f"{'Act':>6s} {'Perf':>6s} {'Spd':>6s} {'Retry':>6s}")
    print(f"  {'-'*70}")

    sorted_configs = sorted(all_results.values(), key=lambda x: -x["mean_adj"])
    for r in sorted_configs:
        d = r["dims"]
        print(f"  {r['lambda']:6.2f} | {r['mean_auc']:.4f}±{r['std_auc']:.3f} | "
              f"{r['mean_max_gap']:.4f}     | {r['mean_adj']:.4f}     | "
              f"{d['activity']['mean']:.4f} {d['performance']['mean']:.4f} "
              f"{d['speed']['mean']:.4f} {d['retry']['mean']:.4f}")

    # Save
    output = {
        "dataset": args.dataset,
        "model": args.model,
        "method": "fairness_regularized_loss",
        "results": all_results,
    }
    outfile = os.path.join(os.path.dirname(__file__), "..", "results", "mitigation", f"fairness_loss_{args.dataset}.json")
    with open(outfile, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {outfile}", flush=True)


if __name__ == "__main__":
    main()
