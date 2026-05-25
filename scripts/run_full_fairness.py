"""Comprehensive KT Fairness Analysis
- AUC gap (predictive parity) + ECE gap (calibration)
- Fine-grained subgroups (quintiles, retry 0/1/2-3/4+)
- Controlled analysis (within theta quintiles)
- Bootstrap CI
- Pre-registered hypotheses H1/H2/H3
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score
from scipy import stats

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ms_kt_opt.data import load_6line_data, KTDataset, load_ques_skill_map, build_skill_adjacency
from ms_kt_opt.irt import fit_irt_from_data
from ms_kt_opt.metrics import expected_calibration_error, bootstrap_auc, permutation_test_gap, cohens_d_auc, pairwise_permutation_test
from ms_kt_opt.model import DKT_LSTM, simpleKT, SAKT, AKT, LPKT, GKT, MS_KT


MODELS = {
    "DKT-LSTM": DKT_LSTM,
    "simpleKT": simpleKT,
    "SAKT": SAKT,
    "AKT": AKT,
    "LPKT": LPKT,
    "GKT": GKT,
    "MS-KT-v2": MS_KT,
}


def load_data(dataset_name, maxlen=200):
    base = os.path.join("Datasets", dataset_name)
    qs_map = load_ques_skill_map(base)
    num_c = max(qs_map.values()) + 1
    train = load_6line_data(os.path.join(base, "train_test", "train_all_feature.txt"))
    test = load_6line_data(os.path.join(base, "train_test", "test_all_feature.txt"))
    all_data = train + test
    return all_data, qs_map, num_c


def compute_student_features(all_data, theta):
    """Compute per-student features including IRT ability."""
    features = []
    for i, u in enumerate(all_data):
        seq_len = len(u["rseq"])
        correctness = np.mean(u["rseq"])
        rt_mean = np.mean(u["rtseq"])
        att_mean = np.mean(u["attseq"])
        max_att = np.max(u["attseq"])
        retry_count = int(max_att) - 1 if max_att > 1 else 0
        features.append({
            "seq_len": seq_len,
            "correctness": correctness,
            "rt_mean": rt_mean,
            "att_mean": att_mean,
            "retry_count": retry_count,
            "has_retry": int(max_att > 1),
            "theta": theta[i],
        })
    return features


def get_subgroups_fine(features):
    """Define fine-grained subgroups."""
    groups = {}

    # Activity: quintiles
    seq_lens = np.array([f["seq_len"] for f in features])
    quintiles = np.percentile(seq_lens, [20, 40, 60, 80])
    groups["activity"] = {}
    for qi in range(5):
        lo = quintiles[qi - 1] if qi > 0 else -np.inf
        hi = quintiles[qi] if qi < 4 else np.inf
        idx = [i for i, v in enumerate(seq_lens) if (v > lo if qi > 0 else True) and (v <= hi if qi < 4 else True)]
        groups["activity"][f"Q{qi+1}"] = idx

    # Performance: quintiles
    correctness = np.array([f["correctness"] for f in features])
    quintiles = np.percentile(correctness, [20, 40, 60, 80])
    groups["performance"] = {}
    for qi in range(5):
        lo = quintiles[qi - 1] if qi > 0 else -np.inf
        hi = quintiles[qi] if qi < 4 else np.inf
        idx = [i for i, v in enumerate(correctness) if (v > lo if qi > 0 else True) and (v <= hi if qi < 4 else True)]
        groups["performance"][f"Q{qi+1}"] = idx

    # Speed: quintiles
    rt_means = np.array([f["rt_mean"] for f in features])
    quintiles = np.percentile(rt_means, [20, 40, 60, 80])
    groups["speed"] = {}
    for qi in range(5):
        lo = quintiles[qi - 1] if qi > 0 else -np.inf
        hi = quintiles[qi] if qi < 4 else np.inf
        idx = [i for i, v in enumerate(rt_means) if (v > lo if qi > 0 else True) and (v <= hi if qi < 4 else True)]
        groups["speed"][f"Q{qi+1}"] = idx

    # Retry: granular (0, 1, 2-3, 4+)
    retry_counts = [f["retry_count"] for f in features]
    groups["retry"] = {
        "0": [i for i, v in enumerate(retry_counts) if v == 0],
        "1": [i for i, v in enumerate(retry_counts) if v == 1],
        "2-3": [i for i, v in enumerate(retry_counts) if 2 <= v <= 3],
        "4+": [i for i, v in enumerate(retry_counts) if v >= 4],
    }

    return groups


def evaluate_model_collect_preds(model, dataset, indices, device, batch_size=64, model_name=""):
    """Evaluate model and return per-student predictions."""
    if len(indices) < 10:
        return None, None, None

    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False)
    needs_rt = model_name in ("LPKT", "MS-KT-v2")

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

    if len(set(y_true)) < 2:
        return None, None, None

    yt = np.array(y_true)
    yp = np.array(y_pred_list)
    auc = roc_auc_score(yt, yp)
    return auc, yt, yp


def compute_subgroup_metrics(y_true, y_pred, indices, n_bootstrap=500):
    """Compute AUC, ECE, and bootstrap CI for a subgroup."""
    if len(indices) < 20:
        return None

    yt = y_true[indices]
    yp = y_pred[indices]
    if len(set(yt)) < 2:
        return None

    auc = roc_auc_score(yt, yp)
    ece, _ = expected_calibration_error(yt, yp, n_bins=10)
    _, ci_lo, ci_hi = bootstrap_auc(yt, yp, n_bootstrap=n_bootstrap)

    return {
        "auc": float(auc),
        "ece": float(ece),
        "n": len(indices),
        "auc_ci": [float(ci_lo), float(ci_hi)],
    }


def compute_gap(metrics_dict):
    """Compute gap (max - min) from subgroup metrics."""
    valid = {k: v for k, v in metrics_dict.items() if v is not None}
    if len(valid) < 2:
        return 0.0, 0.0
    aucs = [v["auc"] for v in valid.values()]
    eces = [v["ece"] for v in valid.values()]
    return max(aucs) - min(aucs), max(eces) - min(eces)


def train_model(model, train_loader, test_loader, device, epochs, rt_weight, model_name):
    """Train model with early stopping."""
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
            if "rt_pred" in aux and "rt_true" in aux:
                loss = loss + rt_weight * F.mse_loss(aux["rt_pred"][sm], aux["rt_true"][sm])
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ASSIST2009")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--rt_weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_students", type=int, default=0)
    parser.add_argument("--n_bootstrap", type=int, default=500)
    parser.add_argument("--models", nargs="+", default=list(MODELS.keys()))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.dataset}] device={device}", flush=True)

    # Load data
    all_data, qs_map, num_c = load_data(args.dataset)

    # IRT estimation
    print("Fitting IRT...", flush=True)
    theta, beta = fit_irt_from_data(all_data)
    print(f"  Theta: [{theta.min():.2f}, {theta.max():.2f}], r with correctness = {np.corrcoef(theta, [np.mean(u['rseq']) for u in all_data])[0,1]:.4f}", flush=True)

    # Subsample if needed
    if args.max_students > 0 and len(all_data) > args.max_students:
        np.random.seed(args.seed)
        keep = np.random.choice(len(all_data), args.max_students, replace=False)
        keep.sort()
        all_data = [all_data[i] for i in keep]
        theta = theta[keep]

    # Features and subgroups
    features = compute_student_features(all_data, theta)
    subgroups = get_subgroups_fine(features)

    # Print subgroup sizes
    for dim, subs in subgroups.items():
        print(f"\n  {dim}:", flush=True)
        for name, idx in subs.items():
            print(f"    {name}: {len(idx)} students", flush=True)

    # Split train/test (80/20)
    np.random.seed(args.seed)
    n = len(all_data)
    indices = np.random.permutation(n)
    split = int(n * 0.8)
    train_idx, test_idx = indices[:split], indices[split:]

    # Build dataset
    dataset = KTDataset(all_data, num_c, 200, qs_map)
    train_ds = Subset(dataset, train_idx)
    test_ds = Subset(dataset, test_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # Test set features and subgroups
    test_features = [features[i] for i in test_idx]
    test_subgroups = get_subgroups_fine(test_features)

    # Theta quintiles for controlled analysis
    test_thetas = np.array([f["theta"] for f in test_features])
    theta_quintiles = np.percentile(test_thetas, [20, 40, 60, 80])
    theta_groups = {}
    for qi in range(5):
        lo = theta_quintiles[qi - 1] if qi > 0 else -np.inf
        hi = theta_quintiles[qi] if qi < 4 else np.inf
        mask = (test_thetas > lo if qi > 0 else True) & (test_thetas <= hi if qi < 4 else True)
        theta_groups[f"Q{qi+1}"] = [i for i, m in enumerate(mask) if m]

    # Results container
    results = {
        "dataset": args.dataset,
        "n_students": n,
        "n_test": len(test_idx),
        "irt_theta_range": [float(theta.min()), float(theta.max())],
        "irt_theta_correctness_r": float(np.corrcoef(theta, [np.mean(u['rseq']) for u in all_data])[0, 1]),
        "pre_registered_hypotheses": {
            "H1": "retry gap will significantly decrease after controlling for theta",
            "H2": "activity gap will persist after controlling for theta",
            "H3": "ECE gap > AUC gap (calibration more sensitive than ranking)"
        },
        "models": {},
    }

    # Train and evaluate each model
    for model_name in args.models:
        if model_name not in MODELS:
            continue

        print(f"\n  Training {model_name}...", flush=True)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        model_cls = MODELS[model_name]

        if model_name == "GKT":
            adj = build_skill_adjacency(os.path.join("Datasets", args.dataset), num_c)
            model = model_cls(num_c, emb_size=64).to(device)
            adj_dev = adj.to(device)
            orig_forward = model.forward
            def make_forward(of, ad):
                def fwd(q, r, rt=None, att=None, q_next=None):
                    return of(q, r, rt, att, q_next, adj=ad)
                return fwd
            model.forward = make_forward(orig_forward, adj_dev)
        else:
            model = model_cls(num_c, emb_size=64).to(device)

        model, overall_auc = train_model(
            model, train_loader, test_loader, device,
            args.epochs, args.rt_weight, model_name
        )

        # Collect predictions on full test set
        _, y_true, y_pred = evaluate_model_collect_preds(
            model, dataset, test_idx, device, args.batch_size, model_name
        )

        if y_true is None:
            print(f"  {model_name}: failed to collect predictions", flush=True)
            continue

        # === Overall metrics ===
        overall_ece, _ = expected_calibration_error(y_true, y_pred, n_bins=10)
        _, ci_lo, ci_hi = bootstrap_auc(y_true, y_pred, n_bootstrap=args.n_bootstrap)

        model_results = {
            "overall_auc": float(overall_auc),
            "overall_ece": float(overall_ece),
            "overall_auc_ci": [float(ci_lo), float(ci_hi)],
            "subgroup_metrics": {},
            "controlled_metrics": {},
        }

        # === Subgroup metrics + permutation test ===
        for dim, subs in test_subgroups.items():
            dim_metrics = {}
            for name, local_idx in subs.items():
                # Map local indices to positions in y_true/y_pred
                m = compute_subgroup_metrics(y_true, y_pred, local_idx, args.n_bootstrap)
                dim_metrics[name] = m

            auc_gap, ece_gap = compute_gap(dim_metrics)

            # Permutation test for max AUC gap
            perm_gap, perm_p, best_grp, worst_grp, effect_d = pairwise_permutation_test(
                y_true, y_pred, subs, n_permutations=1000, seed=args.seed
            )

            model_results["subgroup_metrics"][dim] = {
                "subgroups": dim_metrics,
                "auc_gap": float(auc_gap),
                "ece_gap": float(ece_gap),
                "perm_p_value": float(perm_p),
                "effect_size_d": float(effect_d),
                "best_group": best_grp,
                "worst_group": worst_grp,
            }

        # === Controlled analysis (within theta quintiles) ===
        for tq_name, tq_idx in theta_groups.items():
            if len(tq_idx) < 30:
                continue

            controlled = {}
            for dim in ["retry", "activity", "performance", "speed"]:
                # Find retry/non-retry within this theta group
                if dim == "retry":
                    # Binary: no retry vs has retry within theta group
                    no_retry = [i for i in tq_idx if test_features[i]["has_retry"] == 0]
                    has_retry = [i for i in tq_idx if test_features[i]["has_retry"] == 1]
                    if len(no_retry) >= 20 and len(has_retry) >= 20:
                        m0 = compute_subgroup_metrics(y_true, y_pred, no_retry, args.n_bootstrap)
                        m1 = compute_subgroup_metrics(y_true, y_pred, has_retry, args.n_bootstrap)
                        if m0 and m1:
                            _, perm_p = permutation_test_gap(
                                y_true, y_pred, no_retry, has_retry, n_permutations=500, seed=args.seed
                            )
                            controlled[dim] = {
                                "no_retry": m0,
                                "has_retry": m1,
                                "auc_gap": abs(m0["auc"] - m1["auc"]),
                                "ece_gap": abs(m0["ece"] - m1["ece"]),
                                "perm_p_value": float(perm_p),
                                "n_no_retry": len(no_retry),
                                "n_has_retry": len(has_retry),
                            }
                elif dim == "activity":
                    # Low vs high activity within theta group
                    seq_lens = np.array([test_features[i]["seq_len"] for i in tq_idx])
                    med = np.median(seq_lens)
                    low = [i for i in tq_idx if test_features[i]["seq_len"] < med]
                    high = [i for i in tq_idx if test_features[i]["seq_len"] >= med]
                    if len(low) >= 20 and len(high) >= 20:
                        m0 = compute_subgroup_metrics(y_true, y_pred, low, args.n_bootstrap)
                        m1 = compute_subgroup_metrics(y_true, y_pred, high, args.n_bootstrap)
                        if m0 and m1:
                            _, perm_p = permutation_test_gap(
                                y_true, y_pred, low, high, n_permutations=500, seed=args.seed
                            )
                            controlled[dim] = {
                                "low": m0, "high": m1,
                                "auc_gap": abs(m0["auc"] - m1["auc"]),
                                "ece_gap": abs(m0["ece"] - m1["ece"]),
                                "perm_p_value": float(perm_p),
                            }

            model_results["controlled_metrics"][tq_name] = controlled

        # Print summary
        print(f"  {model_name}: AUC={overall_auc:.4f}, ECE={overall_ece:.4f}", flush=True)
        for dim, data in model_results["subgroup_metrics"].items():
            p_str = f"p={data['perm_p_value']:.3f}" if 'perm_p_value' in data else ""
            d_str = f"d={data['effect_size_d']:.2f}" if 'effect_size_d' in data else ""
            print(f"    {dim}: AUC_gap={data['auc_gap']:.4f}, ECE_gap={data['ece_gap']:.4f}, {p_str}, {d_str}", flush=True)

        # Controlled summary
        print(f"    Controlled (within theta quintiles):", flush=True)
        for tq_name, controlled in model_results["controlled_metrics"].items():
            for dim, data in controlled.items():
                print(f"      {tq_name} {dim}: AUC_gap={data['auc_gap']:.4f}", flush=True)

        results["models"][model_name] = model_results

        # Checkpoint
        with open(os.path.join(os.path.dirname(__file__), "..", "results", "fairness", f"full_fairness_{args.dataset}_checkpoint.json"), "w") as f:
            json.dump(results, f, indent=2)

    # === H1/H2/H3 evaluation ===
    print(f"\n{'='*60}", flush=True)
    print(f"Hypothesis Testing", flush=True)
    print(f"{'='*60}", flush=True)

    for model_name, mr in results["models"].items():
        print(f"\n{model_name}:", flush=True)

        # H1: retry gap decreases after controlling theta
        full_retry_gap = mr["subgroup_metrics"].get("retry", {}).get("auc_gap", 0)
        full_retry_p = mr["subgroup_metrics"].get("retry", {}).get("perm_p_value", 1.0)
        controlled_gaps = []
        controlled_ps = []
        for tq_name, controlled in mr["controlled_metrics"].items():
            g = controlled.get("retry", {}).get("auc_gap", 0)
            p = controlled.get("retry", {}).get("perm_p_value", 1.0)
            n_total = controlled.get("retry", {}).get("n_no_retry", 0) + controlled.get("retry", {}).get("n_has_retry", 0)
            if g > 0:
                controlled_gaps.append(g)
                controlled_ps.append((p, n_total))
        avg_controlled = np.mean(controlled_gaps) if controlled_gaps else 0
        min_n = min((n for _, n in controlled_ps), default=0) if controlled_ps else 0
        reduction = (1 - avg_controlled / full_retry_gap) * 100 if full_retry_gap > 0 else 0
        print(f"  H1 (retry gap): full={full_retry_gap:.4f} (p={full_retry_p:.3f}), controlled_avg={avg_controlled:.4f}", flush=True)
        print(f"    Reduction: {reduction:.0f}%", flush=True)
        if min_n < 40:
            print(f"    WARNING: controlled subgroups have min n={min_n}, results may be unreliable", flush=True)

        # H2: activity gap persists
        full_act_gap = mr["subgroup_metrics"].get("activity", {}).get("auc_gap", 0)
        full_act_p = mr["subgroup_metrics"].get("activity", {}).get("perm_p_value", 1.0)
        controlled_act_gaps = []
        for tq_name, controlled in mr["controlled_metrics"].items():
            g = controlled.get("activity", {}).get("auc_gap", 0)
            if g > 0:
                controlled_act_gaps.append(g)
        avg_controlled_act = np.mean(controlled_act_gaps) if controlled_act_gaps else 0
        print(f"  H2 (activity gap): full={full_act_gap:.4f} (p={full_act_p:.3f}), controlled_avg={avg_controlled_act:.4f}", flush=True)

        # H3: exploratory — relationship between calibration and predictive parity
        print(f"  H3 (ECE vs AUC gap — exploratory):", flush=True)
        for dim, data in mr["subgroup_metrics"].items():
            auc_g = data['auc_gap']
            ece_g = data['ece_gap']
            ratio = ece_g / auc_g if auc_g > 0 else float('inf')
            print(f"    {dim}: AUC_gap={auc_g:.4f}, ECE_gap={ece_g:.4f}, ratio={ratio:.2f}", flush=True)

    # Save final
    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "fairness", f"full_fairness_{args.dataset}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
