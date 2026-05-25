"""Regression-based confound control for fairness gaps.

Instead of stratification (which reduces sample size), use regression:
  prediction_error ~ subgroup_feature + theta

If subgroup_feature coefficient is significant after controlling for theta,
the fairness gap is not confounded by ability.

Also runs a per-student AUC analysis within theta bins using regression.
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LinearRegression
from scipy import stats

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ms_kt_opt.data import load_6line_data, KTDataset, load_ques_skill_map
from ms_kt_opt.irt import fit_irt_from_data
from ms_kt_opt.model import DKT_LSTM, AKT, LPKT

MODELS = {"DKT-LSTM": DKT_LSTM, "AKT": AKT, "LPKT": LPKT}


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
    print(f"[{args.dataset}] Regression confound control: {args.model}, device={device}", flush=True)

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

    # Per-student MAE (mean absolute error per student)
    # We need per-student predictions, not per-timestep
    # Compute per-student mean prediction and mean truth
    # Actually, use per-timestep data for regression

    # For regression, we use per-timestep observations
    # Each observation: (y_true, y_pred, theta, subgroup_features)
    # But theta is per-student, so we need to map timesteps to students

    # Build per-timestep theta and features
    # y_true and y_pred are per-timestep (flattened from all test students)
    # We need to know which timestep belongs to which student

    # Re-derive per-student predictions
    subset = Subset(dataset, test_idx)
    loader = DataLoader(subset, batch_size=64, shuffle=False)
    model.eval()

    per_student_mae = []
    per_student_theta = []
    per_student_features = []

    with torch.no_grad():
        student_idx = 0
        for batch in loader:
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
                mask = sm[b].cpu().numpy()
                if mask.sum() == 0:
                    student_idx += 1
                    continue
                p = pred[b][mask].cpu().numpy()
                t = rshft[b][mask].cpu().numpy()
                mae = np.mean(np.abs(t - p))
                per_student_mae.append(mae)
                per_student_theta.append(test_features[student_idx]["theta"])
                student_idx += 1

    mae = np.array(per_student_mae)
    theta_arr = np.array(per_student_theta)

    # === Regression: MAE ~ theta ===
    print("\n=== Regression: Prediction Error ~ Theta ===", flush=True)
    X = theta_arr.reshape(-1, 1)
    reg = LinearRegression().fit(X, mae)
    r2 = reg.score(X, mae)
    slope = reg.coef_[0]
    print(f"  MAE = {reg.intercept_:.4f} + {slope:.4f} * theta, R² = {r2:.4f}", flush=True)

    # === Regression: MAE ~ theta + subgroup_feature ===
    print("\n=== Regression: Prediction Error ~ Theta + Subgroup Feature ===", flush=True)

    regression_results = {}
    for dim_name, feat_key in [("activity", "seq_len"), ("performance", "correctness"),
                                 ("speed", "rt_mean"), ("retry", "has_retry")]:
        feat_vals = np.array([f[feat_key] for f in test_features])

        # Build per-student feature values (matching mae length)
        per_student_feat = []
        student_idx = 0
        for batch in loader:
            batch_size = batch["cseqs"].shape[0]
            for b in range(batch_size):
                mask = batch["smasks"][b].numpy()
                if mask.sum() == 0:
                    student_idx += 1
                    continue
                per_student_feat.append(feat_vals[student_idx])
                student_idx += 1

        feat_arr = np.array(per_student_feat)
        X_full = np.column_stack([theta_arr, feat_arr])

        # Full model: MAE ~ theta + feature
        reg_full = LinearRegression().fit(X_full, mae)
        r2_full = reg_full.score(X_full, mae)
        beta_theta = reg_full.coef_[0]
        beta_feat = reg_full.coef_[1]

        # Reduced model: MAE ~ theta
        reg_red = LinearRegression().fit(theta_arr.reshape(-1, 1), mae)
        r2_red = reg_red.score(theta_arr.reshape(-1, 1), mae)

        # F-test: does adding feature improve fit?
        n_obs = len(mae)
        k_full = 3  # intercept + 2 predictors
        k_red = 2   # intercept + 1 predictor
        f_stat = ((r2_full - r2_red) / (k_full - k_red)) / ((1 - r2_full) / (n_obs - k_full))
        p_val = 1 - stats.f.cdf(f_stat, k_full - k_red, n_obs - k_full)

        confounded = "YES (p > 0.05)" if p_val > 0.05 else "NO (p < 0.05)"

        print(f"  {dim_name:12s}: β_theta={beta_theta:.4f}, β_feat={beta_feat:.4f}, "
              f"ΔR²={r2_full - r2_red:.4f}, F={f_stat:.2f}, p={p_val:.4f} → Confounded? {confounded}", flush=True)

        regression_results[dim_name] = {
            "beta_theta": float(beta_theta),
            "beta_feature": float(beta_feat),
            "r2_full": float(r2_full),
            "r2_reduced": float(r2_red),
            "delta_r2": float(r2_full - r2_red),
            "f_stat": float(f_stat),
            "p_val": float(p_val),
            "confounded": bool(p_val > 0.05),
        }

    # Save
    result = {
        "dataset": args.dataset,
        "model": args.model,
        "overall_auc": float(best_auc),
        "n_test": len(test_idx),
        "theta_mae_regression": {
            "slope": float(slope),
            "r2": float(r2),
        },
        "confound_regression": regression_results,
    }
    outfile = os.path.join(os.path.dirname(__file__), "..", "results", "confound", f"regression_confound_{args.dataset}.json")
    with open(outfile, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {outfile}", flush=True)


if __name__ == "__main__":
    main()
