"""Analyze 5-fold CV fairness results: inflation ratios, paired t-tests, stability."""
import json, sys, os
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_single_split(dataset):
    fname = os.path.join(os.path.dirname(__file__), "..", "results", "fairness", "full_fairness.json")
    with open(fname) as f:
        all_data = json.load(f)
    data = all_data[dataset]
    results = {}
    for model_name, mr in data["models"].items():
        dims = {}
        for dim, dd in mr["subgroup_metrics"].items():
            dims[dim] = {
                "auc_gap": dd.get("auc_gap", 0),
                "perm_p": dd.get("perm_p_value", 1.0),
                "effect_d": dd.get("effect_size_d", 0),
            }
        results[model_name] = {
            "overall_auc": mr.get("overall_auc", 0),
            "dims": dims,
        }
    return results


def load_5fold(dataset):
    fname = os.path.join(os.path.dirname(__file__), "..", "results", "fairness", "5fold_fairness.json")
    with open(fname) as f:
        all_data = json.load(f)
    return all_data[dataset]


def analyze_dataset(dataset):
    print(f"\n{'='*70}")
    print(f"  5-Fold CV Analysis: {dataset}")
    print(f"{'='*70}")

    single = load_single_split(dataset)
    cv = load_5fold(dataset)
    n_folds = cv["n_folds"]
    dims = ["activity", "performance", "speed", "retry"]

    # === 1. Overall AUC ===
    print(f"\n--- Overall AUC (mean ± std) ---")
    for model_name, summary in cv["summary"].items():
        print(f"  {model_name:12s}: {summary['mean_auc']:.4f} ± {summary['std_auc']:.4f}")

    # === 2. Gap comparison: single-split vs 5-fold mean ===
    print(f"\n--- Gap Comparison: Single-Split vs 5-Fold CV ---")
    print(f"  {'Model':12s} {'Dim':12s} | {'Single':>8s} | {'CV Mean':>8s} | {'CV Std':>8s} | {'Inflate':>8s} | {'SigFolds':>8s}")
    print(f"  {'-'*80}")

    inflation_ratios = []
    for model_name in cv["summary"]:
        if model_name not in single:
            continue
        for dim in dims:
            s_gap = single[model_name]["dims"][dim]["auc_gap"]
            cv_data = cv["summary"][model_name]["dims"][dim]
            cv_mean = cv_data["mean_gap"]
            cv_std = cv_data["std_gap"]
            sig_folds = cv_data["sig_folds"]

            inflation = s_gap / cv_mean if cv_mean > 0 else float('inf')
            inflation_ratios.append(inflation)

            print(f"  {model_name:12s} {dim:12s} | {s_gap:8.4f} | {cv_mean:8.4f} | {cv_std:8.4f} | {inflation:7.2f}x | {sig_folds:5d}/{n_folds}")

    if inflation_ratios:
        print(f"\n  Inflation ratio: mean={np.mean(inflation_ratios):.2f}x, "
              f"median={np.median(inflation_ratios):.2f}x, "
              f"range=[{min(inflation_ratios):.2f}, {max(inflation_ratios):.2f}]")

    # === 3. Paired t-tests on fold-level gaps ===
    print(f"\n--- Paired t-test: Is mean gap ≠ 0 across folds? ---")
    print(f"  {'Model':12s} {'Dim':12s} | {'Mean Gap':>10s} | {'t-stat':>8s} | {'p-value':>8s} | {'Sig?':>5s}")
    print(f"  {'-'*65}")

    all_t_tests = []
    for model_name, fold_results in cv["per_fold"].items():
        if not fold_results:
            continue
        for dim in dims:
            gaps = [f["gaps"][dim]["auc_gap"] for f in fold_results]
            # One-sample t-test: is mean gap > 0?
            t_stat, p_val = stats.ttest_1samp(gaps, 0)
            mean_gap = np.mean(gaps)
            sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "n.s."

            all_t_tests.append({
                "model": model_name, "dim": dim,
                "mean_gap": mean_gap, "t_stat": t_stat, "p_val": p_val,
            })

            print(f"  {model_name:12s} {dim:12s} | {mean_gap:10.4f} | {t_stat:8.3f} | {p_val:8.4f} | {sig:>5s}")

    # FDR correction
    from run_statistical_tests import benjamini_hochberg
    p_vals = [t["p_val"] for t in all_t_tests]
    rejected, adj_p = benjamini_hochberg(p_vals)
    print(f"\n  After BH FDR: {sum(rejected)}/{len(rejected)} significant")

    for i, t in enumerate(all_t_tests):
        t["fdr_p"] = adj_p[i]
        t["fdr_sig"] = rejected[i]

    # === 4. Gap stability ranking ===
    print(f"\n--- Gap Stability Ranking (by CV coefficient of variation) ---")
    stability = []
    for model_name in cv["summary"]:
        for dim in dims:
            cv_data = cv["summary"][model_name]["dims"][dim]
            mean_gap = cv_data["mean_gap"]
            std_gap = cv_data["std_gap"]
            cv_coeff = std_gap / mean_gap if mean_gap > 0 else 0
            sig_folds = cv_data["sig_folds"]
            stability.append({
                "model": model_name, "dim": dim,
                "mean_gap": mean_gap, "cv": cv_coeff,
                "sig_folds": sig_folds, "std_gap": std_gap,
            })

    stability.sort(key=lambda x: x["cv"])
    print(f"  {'Model':12s} {'Dim':12s} | {'Mean Gap':>10s} | {'Std':>8s} | {'CV':>6s} | {'SigFolds':>8s} | {'Stability':>10s}")
    print(f"  {'-'*75}")
    for s in stability:
        label = "STABLE" if s["cv"] < 0.3 else "MODERATE" if s["cv"] < 0.5 else "UNSTABLE"
        print(f"  {s['model']:12s} {s['dim']:12s} | {s['mean_gap']:10.4f} | {s['std_gap']:8.4f} | {s['cv']:6.2f} | {s['sig_folds']:5d}/{n_folds} | {label:>10s}")

    # === 5. Per-dimension summary across models ===
    print(f"\n--- Per-Dimension Summary (averaged across models) ---")
    for dim in dims:
        dim_gaps = []
        dim_stable = 0
        for model_name in cv["summary"]:
            cv_data = cv["summary"][model_name]["dims"][dim]
            dim_gaps.append(cv_data["mean_gap"])
            if cv_data["sig_folds"] >= 3:
                dim_stable += 1
        print(f"  {dim:12s}: mean_gap={np.mean(dim_gaps):.4f}, "
              f"models_with_3+_sig_folds={dim_stable}/{len(cv['summary'])}")

    # === 6. Key findings ===
    print(f"\n--- Key Findings ---")
    # Most robust gap
    robust = [s for s in stability if s["sig_folds"] >= 3]
    if robust:
        print(f"  Robust gaps (≥3/5 folds significant):")
        for r in robust:
            print(f"    {r['model']} {r['dim']}: gap={r['mean_gap']:.4f} ({r['sig_folds']}/5 folds)")
    else:
        print(f"  No gaps are robust (≥3/5 folds significant)")

    # Single-split overestimation
    print(f"\n  Single-split overestimation:")
    over2x = [r for r in inflation_ratios if r > 2.0]
    over1_5x = [r for r in inflation_ratios if r > 1.5]
    print(f"    >2x: {len(over2x)}/{len(inflation_ratios)} gaps")
    print(f"    >1.5x: {len(over1_5x)}/{len(inflation_ratios)} gaps")

    return {
        "dataset": dataset,
        "inflation_ratios": inflation_ratios,
        "t_tests": all_t_tests,
        "stability": stability,
    }


def main():
    datasets = sys.argv[1:] if len(sys.argv) > 1 else ["ASSIST2009"]
    all_results = {}
    for ds in datasets:
        try:
            result = analyze_dataset(ds)
            all_results[ds] = result
        except FileNotFoundError as e:
            print(f"Skipping {ds}: {e}")

    if all_results:
        out_path = os.path.join(os.path.dirname(__file__), "..", "results", "fairness", "5fold_analysis.json")
        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
