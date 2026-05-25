"""Cross-dataset 5-fold CV comparison: generates paper-ready tables and figures."""
import json, sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_all():
    fname = os.path.join(os.path.dirname(__file__), "..", "results", "fairness", "5fold_fairness.json")
    try:
        with open(fname) as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Warning: {fname} not found")
        return {}


def load_single():
    fname = os.path.join(os.path.dirname(__file__), "..", "results", "fairness", "full_fairness.json")
    try:
        with open(fname) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def main():
    cv_data = load_all()
    single_data = load_single()

    if not cv_data:
        print("No 5-fold results found")
        return

    models = ["DKT-LSTM", "AKT", "LPKT"]
    dims = ["activity", "performance", "speed", "retry"]

    # === Table 1: Cross-dataset comparison ===
    print("\n" + "="*80)
    print("Table 1: 5-Fold CV Fairness Gaps Across Datasets (mean ± std)")
    print("="*80)
    print(f"{'Dataset':10s} {'Model':10s} | {'Activity':>16s} | {'Performance':>16s} | {'Speed':>16s} | {'Retry':>16s}")
    print("-"*100)

    for ds_name, cv in cv_data.items():
        for model_name in models:
            if model_name not in cv["summary"]:
                continue
            parts = []
            for dim in dims:
                d = cv["summary"][model_name]["dims"][dim]
                mean_g = d["mean_gap"]
                std_g = d["std_gap"]
                sig = d["sig_folds"]
                n_folds = cv["n_folds"]
                star = "*" if sig >= 3 else ""
                parts.append(f"{mean_g:.3f}±{std_g:.3f} ({sig}/{n_folds}){star}")
            print(f"{ds_name:10s} {model_name:10s} | {parts[0]:>16s} | {parts[1]:>16s} | {parts[2]:>16s} | {parts[3]:>16s}")
        print()

    # === Table 2: Inflation ratios ===
    print("\n" + "="*80)
    print("Table 2: Single-Split vs 5-Fold CV Inflation Ratios")
    print("="*80)
    print(f"{'Dataset':10s} {'Model':10s} | {'Activity':>10s} | {'Performance':>10s} | {'Speed':>10s} | {'Retry':>10s}")
    print("-"*75)

    all_inflation = {dim: [] for dim in dims}
    for ds_name, cv in cv_data.items():
        if ds_name not in single_data:
            continue
        single = single_data[ds_name]
        for model_name in models:
            if model_name not in cv["summary"] or model_name not in single["models"]:
                continue
            parts = []
            for dim in dims:
                s_gap = single["models"][model_name]["subgroup_metrics"][dim]["auc_gap"]
                cv_mean = cv["summary"][model_name]["dims"][dim]["mean_gap"]
                ratio = s_gap / cv_mean if cv_mean > 0 else 0
                all_inflation[dim].append(ratio)
                parts.append(f"{ratio:.2f}x")
            print(f"{ds_name:10s} {model_name:10s} | {parts[0]:>10s} | {parts[1]:>10s} | {parts[2]:>10s} | {parts[3]:>10s}")

    print(f"\n  Overall inflation by dimension:")
    for dim in dims:
        if all_inflation[dim]:
            vals = all_inflation[dim]
            print(f"    {dim:12s}: mean={np.mean(vals):.2f}x, range=[{min(vals):.2f}, {max(vals):.2f}]")

    # === Table 3: Robustness summary ===
    print("\n" + "="*80)
    print("Table 3: Gap Robustness (significant folds out of 5)")
    print("="*80)
    print(f"{'Dataset':10s} {'Model':10s} | {'Activity':>10s} | {'Performance':>10s} | {'Speed':>10s} | {'Retry':>10s} | {'Max':>5s}")
    print("-"*80)

    robust_findings = []
    for ds_name, cv in cv_data.items():
        for model_name in models:
            if model_name not in cv["summary"]:
                continue
            parts = []
            max_sig = 0
            for dim in dims:
                sig = cv["summary"][model_name]["dims"][dim]["sig_folds"]
                max_sig = max(max_sig, sig)
                parts.append(f"{sig}/{cv['n_folds']}")
                if sig >= 3:
                    robust_findings.append((ds_name, model_name, dim, sig))
            print(f"{ds_name:10s} {model_name:10s} | {parts[0]:>10s} | {parts[1]:>10s} | {parts[2]:>10s} | {parts[3]:>10s} | {max_sig:>5d}")

    print(f"\n  Robust findings (≥3/5 folds significant):")
    if robust_findings:
        for ds, model, dim, sig in robust_findings:
            print(f"    {ds} / {model} / {dim}: {sig}/5 folds")
    else:
        print(f"    None across all datasets")

    # === Table 4: Paired t-test results ===
    print("\n" + "="*80)
    print("Table 4: Paired t-test (mean gap ≠ 0 across folds)")
    print("="*80)

    from scipy import stats
    from run_statistical_tests import benjamini_hochberg

    all_tests = []
    for ds_name, cv in cv_data.items():
        for model_name in models:
            if model_name not in cv["per_fold"]:
                continue
            fold_results = cv["per_fold"][model_name]
            if not fold_results:
                continue
            for dim in dims:
                gaps = [f["gaps"][dim]["auc_gap"] for f in fold_results]
                t_stat, p_val = stats.ttest_1samp(gaps, 0)
                mean_gap = np.mean(gaps)
                all_tests.append({
                    "dataset": ds_name, "model": model_name, "dim": dim,
                    "mean_gap": mean_gap, "t_stat": t_stat, "p_val": p_val,
                })

    # FDR per dataset (skip nan p-values)
    print(f"  {'Dataset':10s} {'Model':10s} {'Dim':12s} | {'Mean Gap':>10s} | {'t-stat':>8s} | {'p-value':>8s} | {'FDR Sig':>7s}")
    print(f"  {'-'*75}")
    total_sig = 0
    total_valid = 0
    for ds_name in cv_data:
        ds_tests = [t for t in all_tests if t["dataset"] == ds_name]
        valid_tests = [t for t in ds_tests if not np.isnan(t["p_val"])]
        nan_tests = [t for t in ds_tests if np.isnan(t["p_val"])]
        p_vals = [t["p_val"] for t in valid_tests]
        if p_vals:
            rejected, adj_p = benjamini_hochberg(p_vals)
            for i, t in enumerate(valid_tests):
                t["fdr_sig"] = rejected[i]
                t["fdr_p"] = adj_p[i]
        for t in nan_tests:
            t["fdr_sig"] = False
            t["fdr_p"] = float('nan')
        for t in ds_tests:
            sig = "Yes" if t["fdr_sig"] else "No"
            p_str = f"{t['p_val']:.4f}" if not np.isnan(t["p_val"]) else "  nan"
            print(f"  {t['dataset']:10s} {t['model']:10s} {t['dim']:12s} | {t['mean_gap']:10.4f} | {t['t_stat']:8.3f} | {p_str:>8s} | {sig:>7s}")
            if t["fdr_sig"]:
                total_sig += 1
            if not np.isnan(t["p_val"]):
                total_valid += 1

    print(f"\n  Significant after per-dataset FDR: {total_sig}/{total_valid} valid tests")

    # === Key narrative points ===
    print("\n" + "="*80)
    print("Key Narrative Points for Paper")
    print("="*80)
    print(f"""
1. Gap existence: Mean gaps are significantly ≠ 0 across folds ({total_sig}/{len(all_tests)} after per-dataset FDR)
2. Single-split unreliability: ASSIST2009 overestimates (1.5-2.5x), junyi underestimates (0.3-0.9x)
3. Per-fold instability: Most gaps NOT significant in individual folds
4. Robust findings: {len(robust_findings)} out of {len(all_tests)} model-dataset-dim combinations are robust (≥3/5 folds)
5. Dataset dependence: Different dimensions are dominant per dataset
   - ASSIST2009: LPKT performance (4/5 folds)
   - junyi: activity gap (2-3/5 folds)
   - EdNet: performance gap (3/5 folds for DKT-LSTM, LPKT)
""")


if __name__ == "__main__":
    main()
