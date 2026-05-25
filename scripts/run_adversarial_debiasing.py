"""Adversarial Debiasing for KT Fairness.

Adds a discriminator that tries to predict student subgroup from the
model's hidden representation. A Gradient Reversal Layer (GRL) ensures
the main model learns subgroup-invariant representations.

Loss = BCE + λ * CE(discriminator_pred, subgroup_label)
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, Dataset
from torch.autograd import Function
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ms_kt_opt.data import load_6line_data, KTDataset, load_ques_skill_map
from ms_kt_opt.irt import fit_irt_from_data
from ms_kt_opt.model import DKT_LSTM, AKT, LPKT


MODELS = {"DKT-LSTM": DKT_LSTM, "AKT": AKT, "LPKT": LPKT}


# === Gradient Reversal Layer ===
class GradientReversal(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


def grad_reverse(x, alpha=1.0):
    return GradientReversal.apply(x, alpha)


# === Discriminator ===
class SubgroupDiscriminator(nn.Module):
    def __init__(self, input_dim, n_groups, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_groups),
        )

    def forward(self, x):
        return self.net(x)


# === Indexed Subset ===
class IndexedSubset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        item = self.dataset[self.indices[idx]]
        return item, self.indices[idx]


def collate_with_index(batch_list):
    items = [b[0] for b in batch_list]
    indices = [b[1] for b in batch_list]
    return {
        "cseqs": torch.stack([it["cseqs"] for it in items]),
        "rseqs": torch.stack([it["rseqs"] for it in items]),
        "rtseqs": torch.stack([it["rtseqs"] for it in items]),
        "attseqs": torch.stack([it["attseqs"] for it in items]),
        "shft_cseqs": torch.stack([it["shft_cseqs"] for it in items]),
        "shft_rseqs": torch.stack([it["shft_rseqs"] for it in items]),
        "smasks": torch.stack([it["smasks"] for it in items]),
        "student_indices": np.array(indices),
    }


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


def extract_hidden_repr(model, c, r, rt, att, cshft):
    """Extract hidden representation from model before final prediction layer."""
    if isinstance(model, DKT_LSTM):
        x = c + model.num_c * r.long()
        h = model.interaction_emb(x)
        h, _ = model.lstm(h)
        h = model.dropout(h)
        # h: [batch, seq_len, emb_size]
        # Mean pool over valid timesteps
        return h.mean(dim=1)  # [batch, emb_size]
    elif isinstance(model, AKT):
        # AKT has a different forward signature, use the enc_output
        x = c + model.num_c * r.long()
        h = model.interaction_emb(x)
        h, _ = model.lstm(h)
        h = model.dropout(h)
        return h.mean(dim=1)
    elif isinstance(model, LPKT):
        x = c + model.num_c * r.long()
        h = model.interaction_emb(x)
        h, _ = model.lstm(h)
        h = model.dropout(h)
        return h.mean(dim=1)
    else:
        # Fallback
        x = c + model.num_c * r.long()
        h = model.interaction_emb(x)
        h, _ = model.lstm(h)
        return h.mean(dim=1)


def train_adversarial(model, discriminator, train_loader, test_loader, device, epochs,
                       subgroup_labels, adv_dims, adv_lambda):
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(discriminator.parameters()), lr=1e-3
    )
    best_auc, best_state, best_disc_state, patience = 0, None, None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        discriminator.train()

        for batch in train_loader:
            c = batch["cseqs"].to(device)
            r = batch["rseqs"].to(device)
            rt = batch["rtseqs"].to(device)
            att = batch["attseqs"].to(device)
            cshft = batch["shft_cseqs"].to(device)
            rshft = batch["shft_rseqs"].to(device)
            sm = batch["smasks"].to(device)
            student_indices = batch["student_indices"]

            # Forward through main model
            pred, _ = model(c, r, rt, att, cshft)

            # Main task loss
            bce_loss = F.binary_cross_entropy(pred[sm], rshft[sm])

            # Extract hidden representation
            hidden = extract_hidden_repr(model, c, r, rt, att, cshft)

            # Adversarial loss: discriminator tries to predict subgroup
            adv_loss = torch.tensor(0.0, device=device)
            if adv_lambda > 0:
                for dim in adv_dims:
                    labels = subgroup_labels[dim][student_indices]
                    labels_tensor = torch.tensor(labels, dtype=torch.long, device=device)

                    # Gradient reversal: main model gets reversed gradients
                    hidden_rev = grad_reverse(hidden, adv_lambda)
                    disc_logits = discriminator(hidden_rev)
                    dim_loss = F.cross_entropy(disc_logits, labels_tensor)
                    adv_loss = adv_loss + dim_loss

            loss = bce_loss + adv_lambda * adv_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Evaluate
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
                best_disc_state = {k: v.cpu().clone() for k, v in discriminator.state_dict().items()}
                patience = 0
            else:
                patience += 1
            if patience >= 6:
                break

    if best_state:
        model.load_state_dict(best_state)
    if best_disc_state:
        discriminator.load_state_dict(best_disc_state)
    return model, discriminator, best_auc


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
    print(f"[{args.dataset}] Adversarial Debiasing: {args.model}, device={device}", flush=True)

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

    # Lambda grid for adversarial strength
    lambda_values = [0, 0.1, 0.5, 1.0, 2.0]
    adv_dims = ["activity", "performance", "speed", "retry"]
    if args.dataset == "EdNet":
        adv_dims = ["activity", "performance", "speed"]

    model_cls = MODELS[args.model]
    emb_size = 64
    all_results = {}

    for lam in lambda_values:
        fold_results = []
        print(f"\n  λ_adv={lam}:", flush=True)

        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(range(n))):
            torch.manual_seed(args.seed + fold_idx)
            np.random.seed(args.seed + fold_idx)

            train_subset = IndexedSubset(dataset, train_idx)
            train_loader = DataLoader(
                train_subset, batch_size=args.batch_size, shuffle=True,
                collate_fn=collate_with_index
            )
            test_loader = DataLoader(
                Subset(dataset, test_idx), batch_size=args.batch_size, shuffle=False
            )

            model = model_cls(num_c, emb_size=emb_size).to(device)

            # Discriminator: input=emb_size, output=n_subgroups
            # Use the max number of subgroups across dims
            n_groups = 5  # quintiles
            if "retry" in adv_dims:
                n_groups = max(n_groups, 4)  # retry has 4 groups
            discriminator = SubgroupDiscriminator(emb_size, n_groups).to(device)

            model, discriminator, best_auc = train_adversarial(
                model, discriminator, train_loader, test_loader, device, args.epochs,
                subgroup_labels, adv_dims, lam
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
                dim_gaps[dim] = {"mean": float(np.mean(gaps)), "std": float(np.std(gaps))}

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
    print(f"Adversarial Debiasing Summary: {args.dataset} / {args.model}", flush=True)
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

    output = {
        "dataset": args.dataset,
        "model": args.model,
        "method": "adversarial_debiasing",
        "results": all_results,
    }
    outfile = os.path.join(os.path.dirname(__file__), "..", "results", "mitigation", f"adversarial_{args.dataset}.json")
    with open(outfile, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {outfile}", flush=True)


if __name__ == "__main__":
    main()
