"""Robustness checks: Bootstrap CI + EdNet retry exclusion.

Addresses reviewer concerns:
- C1: Paired t-test with n=5 is questionable → add bootstrap 95% CI
- C4: EdNet has 0% retry → exclude from retry analysis
"""
import json
import numpy as np
from scipy.stats import ttest_1samp


def bootstrap_ci(data, n_boot=10000, ci=0.95, seed=42):
    """Compute bootstrap CI for the mean."""
    rng = np.random.RandomState(seed)
    n = len(data)
    boot_means = []
    for _ in range(n_boot):
        sample = rng.choice(data, size=n, replace=True)
        boot_means.append(np.mean(sample))
    boot_means = np.array(boot_means)
    lo = np.percentile(boot_means, (1 - ci) / 2 * 100)
    hi = np.percentile(boot_means, (1 + ci) / 2 * 100)
    return float(lo), float(hi)


def main():
    datasets = ["ASSIST2009", "junyi", "EdNet"]
    models = ["DKT-LSTM", "AKT", "LPKT"]
    dims = ["activity", "performance", "speed", "retry"]

    # Load all 5-fold data
    cv_data = {}
    for ds in datasets:
        with open(f"../results/fairness/5fold_fairness.json") as f:
            cv_data[ds] = json.load(f)

    # === 1. Bootstrap CI on mean AUC gaps ===
    print("=" * 100)
    print("Table: 5-Fold CV AUC Gaps with Bootstrap 95% CI")
    print("=" * 100)
    print(f"{'Dataset':10s} {'Model':10s} | {'Dimension':12s} | {'Mean':>6s} ± {'Std':>5s} | {'95% CI':>16s} | {'t-test':>8s} | {'Sig':>4s}")
    print("-" * 100)

    all_results = {}
    for ds in datasets:
        cv = cv_data[ds]
        n_folds = cv["n_folds"]
        ds_results = {}

        for model in models:
            if model not in cv["per_fold"]:
                continue
            folds = cv["per_fold"][model]
            model_results = {}

            for dim in dims:
                gaps = [f["gaps"][dim]["auc_gap"] for f in folds]
                mean_g = np.mean(gaps)
                std_g = np.std(gaps, ddof=1)

                # Bootstrap CI
                ci_lo, ci_hi = bootstrap_ci(gaps)

                # Paired t-test
                t_stat, p_val = ttest_1samp(gaps, 0)

                # Significant folds
                sig_folds = sum(1 for f in folds if f["gaps"][dim]["perm_p_value"] < 0.05)

                sig_marker = "*" if p_val < 0.05 else ""
                ci_contains_0 = "no" if ci_lo > 0 or ci_hi < 0 else "yes"

                print(f"{ds:10s} {model:10s} | {dim:12s} | {mean_g:.4f} ± {std_g:.4f} | [{ci_lo:.4f}, {ci_hi:.4f}] | p={p_val:.4f} | {sig_marker} (CI∩0={ci_contains_0})")

                model_results[dim] = {
                    "mean_gap": float(mean_g),
                    "std_gap": float(std_g),
                    "ci_95_lo": float(ci_lo),
                    "ci_95_hi": float(ci_hi),
                    "ci_contains_0": ci_contains_0 == "yes",
                    "t_stat": float(t_stat),
                    "p_val": float(p_val),
                    "sig_folds": sig_folds,
                }

            ds_results[model] = model_results
        all_results[ds] = ds_results
    print()

    # === 2. EdNet retry exclusion ===
    print("=" * 100)
    print("Table: Retry Gap Analysis (EdNet excluded: 0% retry rate)")
    print("=" * 100)

    retry_datasets = ["ASSIST2009", "junyi"]  # EdNet excluded
    print(f"{'Dataset':10s} {'Model':10s} | {'Retry Gap':>10s} ± {'Std':>5s} | {'95% CI':>16s} | {'p-val':>8s} | {'Sig Folds':>10s}")
    print("-" * 80)

    for ds in retry_datasets:
        cv = cv_data[ds]
        for model in models:
            if model not in cv["per_fold"]:
                continue
            folds = cv["per_fold"][model]
            gaps = [f["gaps"]["retry"]["auc_gap"] for f in folds]
            mean_g = np.mean(gaps)
            std_g = np.std(gaps, ddof=1)
            ci_lo, ci_hi = bootstrap_ci(gaps)
            t_stat, p_val = ttest_1samp(gaps, 0)
            sig_folds = sum(1 for f in folds if f["gaps"]["retry"]["perm_p_value"] < 0.05)

            sig_marker = "*" if p_val < 0.05 else ""
            print(f"{ds:10s} {model:10s} | {mean_g:.4f} ± {std_g:.4f} | [{ci_lo:.4f}, {ci_hi:.4f}] | p={p_val:.4f} | {sig_folds}/5 {sig_marker}")

    # EdNet note
    print(f"\n{'EdNet':10s} (excluded: 0% retry rate, retry gap = 0.000 for all models)")
    print()

    # === 3. Summary: which gaps have CI not containing 0? ===
    print("=" * 100)
    print("Summary: Gaps with Bootstrap 95% CI NOT Containing 0 (Robust Findings)")
    print("=" * 100)

    robust_count = 0
    total_count = 0
    for ds in datasets:
        if ds not in all_results:
            continue
        for model in models:
            if model not in all_results[ds]:
                continue
            for dim in dims:
                # Skip EdNet retry
                if ds == "EdNet" and dim == "retry":
                    continue
                total_count += 1
                r = all_results[ds][model][dim]
                if not r["ci_contains_0"]:
                    robust_count += 1
                    print(f"  {ds:10s} {model:10s} {dim:12s}: [{r['ci_95_lo']:.4f}, {r['ci_95_hi']:.4f}] (mean={r['mean_gap']:.4f})")

    print(f"\nRobust findings: {robust_count}/{total_count} (CI not containing 0)")

    # === 4. Compare: t-test significant vs CI not containing 0 ===
    print(f"\nComparison: t-test significant vs CI not containing 0:")
    t_sig = 0
    ci_robust = 0
    both = 0
    for ds in datasets:
        if ds not in all_results:
            continue
        for model in models:
            if model not in all_results[ds]:
                continue
            for dim in dims:
                if ds == "EdNet" and dim == "retry":
                    continue
                r = all_results[ds][model][dim]
                t_ok = r["p_val"] < 0.05
                ci_ok = not r["ci_contains_0"]
                if t_ok:
                    t_sig += 1
                if ci_ok:
                    ci_robust += 1
                if t_ok and ci_ok:
                    both += 1
    print(f"  t-test significant: {t_sig}/{total_count}")
    print(f"  CI not containing 0: {ci_robust}/{total_count}")
    print(f"  Both: {both}/{total_count}")

    # Save
    output = {
        "bootstrap_results": all_results,
        "summary": {
            "total_tests": total_count,
            "ci_robust": robust_count,
            "t_test_sig": t_sig,
            "both": both,
        },
        "notes": [
            "EdNet retry excluded (0% retry rate)",
            "Bootstrap: 10000 resamples, 95% CI",
            "CI not containing 0 = robust finding",
        ],
    }
    with open("../results/robustness/robustness_checks.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to robustness_checks.json")


if __name__ == "__main__":
    main()
