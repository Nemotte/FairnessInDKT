"""Statistical significance tests for KT fairness results.
- Loads permutation test p-values from full_fairness JSON
- Applies Benjamini-Hochberg FDR correction
- Reports effect sizes (Cohen's d)
- Summarizes controlled analysis p-values
"""
import json, sys, os
import numpy as np


def benjamini_hochberg(p_values, alpha=0.05):
    """Benjamini-Hochberg FDR correction."""
    n = len(p_values)
    if n == 0:
        return [], []

    sorted_idx = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_idx]

    adjusted = np.zeros(n)
    adjusted[-1] = sorted_p[-1]
    for i in range(n - 2, -1, -1):
        adjusted[i] = min(adjusted[i + 1], sorted_p[i] * n / (i + 1))

    adjusted_p = np.zeros(n)
    adjusted_p[sorted_idx] = adjusted

    rejected = adjusted_p <= alpha
    return rejected.tolist(), adjusted_p.tolist()


def load_and_analyze(dataset):
    """Load fairness results and run FDR correction on permutation p-values."""
    fname = os.path.join(os.path.dirname(__file__), "..", "results", "fairness", "full_fairness.json")
    try:
        with open(fname) as f:
            all_data = json.load(f)
        data = all_data[dataset]
    except FileNotFoundError:
        print(f"ERROR: {fname} not found")
        return None

    print(f"\n{'='*60}")
    print(f"Statistical Tests: {dataset}")
    print(f"{'='*60}")

    # Collect all tests
    all_tests = []

    for model_name, mr in data["models"].items():
        print(f"\n{model_name}:")

        # Subgroup gaps with permutation p-values
        for dim, dim_data in mr["subgroup_metrics"].items():
            auc_gap = dim_data.get("auc_gap", 0)
            ece_gap = dim_data.get("ece_gap", 0)
            perm_p = dim_data.get("perm_p_value", 1.0)
            effect_d = dim_data.get("effect_size_d", 0.0)
            best_grp = dim_data.get("best_group", "")
            worst_grp = dim_data.get("worst_group", "")

            all_tests.append({
                "model": model_name,
                "dimension": dim,
                "type": "subgroup",
                "auc_gap": auc_gap,
                "ece_gap": ece_gap,
                "p_value": perm_p,
                "effect_size_d": effect_d,
                "best_group": best_grp,
                "worst_group": worst_grp,
            })

            sig = "***" if perm_p < 0.001 else "**" if perm_p < 0.01 else "*" if perm_p < 0.05 else ""
            print(f"  {dim:12s}: gap={auc_gap:.4f}, p={perm_p:.4f}{sig}, d={effect_d:.2f} ({worst_grp}<{best_grp})")

        # Controlled analysis p-values
        controlled = mr.get("controlled_metrics", {})
        if controlled:
            print(f"  Controlled analysis:")
            for tq_name, tq_data in controlled.items():
                for dim in ["retry", "activity"]:
                    dd = tq_data.get(dim, {})
                    gap = dd.get("auc_gap", 0)
                    p = dd.get("perm_p_value", 1.0)
                    if gap > 0:
                        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
                        print(f"    {tq_name} {dim}: gap={gap:.4f}, p={p:.4f} {sig}")

    # FDR correction across all subgroup tests
    subgroup_tests = [t for t in all_tests if t["type"] == "subgroup"]
    if subgroup_tests:
        p_values = [t["p_value"] for t in subgroup_tests]
        rejected, adj_p = benjamini_hochberg(p_values)

        print(f"\nFDR Correction (Benjamini-Hochberg):")
        sig_count = sum(rejected)
        print(f"  Significant after FDR: {sig_count}/{len(subgroup_tests)}")

        for i, t in enumerate(subgroup_tests):
            t["fdr_adjusted_p"] = adj_p[i]
            t["significant_after_fdr"] = rejected[i]

        # Print significant results
        print(f"\n  Significant gaps (after FDR):")
        for t, rej in zip(subgroup_tests, rejected):
            if rej:
                print(f"    {t['model']:12s} {t['dimension']:12s}: gap={t['auc_gap']:.4f}, adj_p={t['fdr_adjusted_p']:.4f}, d={t['effect_size_d']:.2f}")

        print(f"\n  Non-significant gaps (after FDR):")
        for t, rej in zip(subgroup_tests, rejected):
            if not rej:
                print(f"    {t['model']:12s} {t['dimension']:12s}: gap={t['auc_gap']:.4f}, adj_p={t['fdr_adjusted_p']:.4f}")

    # Effect size summary
    print(f"\nEffect Size Summary (Cohen's d):")
    for dim in ["activity", "performance", "speed", "retry"]:
        ds = [t["effect_size_d"] for t in subgroup_tests if t["dimension"] == dim]
        if ds:
            print(f"  {dim:12s}: mean={np.mean(ds):.2f}, range=[{min(ds):.2f}, {max(ds):.2f}]")

    return {"dataset": dataset, "tests": all_tests}


def main():
    datasets = sys.argv[1:] if len(sys.argv) > 1 else ["ASSIST2009", "junyi", "EdNet"]
    all_results = {}

    for ds in datasets:
        result = load_and_analyze(ds)
        if result:
            all_results[ds] = result

    # Save
    with open("../results/statistical/statistical_tests.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to statistical_tests_results.json")


if __name__ == "__main__":
    main()
