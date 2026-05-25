"""Fairness-Performance Trade-off Analysis.
Generates Pareto frontier plots.
"""
import json, sys, os
import numpy as np


def analyze_tradeoff(dataset):
    """Analyze fairness-performance trade-off for a dataset."""
    fname = os.path.join(os.path.dirname(__file__), "..", "results", "fairness", "full_fairness.json")
    if not os.path.exists(fname):
        print(f"ERROR: {fname} not found")
        return

    with open(fname) as f:
        all_data = json.load(f)
    data = all_data[dataset]

    print(f"\n{'='*60}")
    print(f"Fairness-Performance Trade-off: {dataset}")
    print(f"{'='*60}")

    # Collect model data
    models = {}
    for name, mr in data["models"].items():
        auc = mr["overall_auc"]
        max_gap = 0
        gap_dim = ""
        for dim, dd in mr["subgroup_metrics"].items():
            g = dd["auc_gap"]
            if g > max_gap:
                max_gap = g
                gap_dim = dim
        models[name] = {"auc": auc, "max_gap": max_gap, "gap_dim": gap_dim}

    # Sort by AUC
    print(f"\n{'Model':12s} | {'AUC':>6s} | {'Max Gap':>8s} | {'Dimension':>10s} | {'FairAdj':>8s}")
    print("-" * 58)

    for name, m in sorted(models.items(), key=lambda x: -x[1]["auc"]):
        adj = m["auc"] - m["max_gap"]  # lambda=1
        print(f"{name:12s} | {m['auc']:.4f} | {m['max_gap']:.4f}   | {m['gap_dim']:>10s} | {adj:.4f}")

    # Pareto frontier
    print(f"\nPareto-optimal models (AUC vs Max Gap):")
    sorted_models = sorted(models.items(), key=lambda x: -x[1]["auc"])
    pareto = []
    min_gap = float('inf')
    for name, m in sorted_models:
        if m["max_gap"] < min_gap:
            pareto.append(name)
            min_gap = m["max_gap"]

    for name in pareto:
        m = models[name]
        print(f"  {name}: AUC={m['auc']:.4f}, max_gap={m['max_gap']:.4f}")

    # Fairness-adjusted ranking at different lambda
    print(f"\nFairness-adjusted ranking (AUC - lambda * max_gap):")
    for lam in [0, 0.5, 1.0, 2.0]:
        ranked = sorted(models.items(), key=lambda x: -(x[1]["auc"] - lam * x[1]["max_gap"]))
        names = [f"{n}({m['auc'] - lam*m['max_gap']:.4f})" for n, m in ranked]
        print(f"  lambda={lam}: {' > '.join(names)}")

    # Generate matplotlib figure if available
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Plot 1: AUC vs Max Gap
        ax = axes[0]
        for name, m in models.items():
            ax.scatter(m["max_gap"], m["auc"], s=100, zorder=5)
            ax.annotate(name, (m["max_gap"], m["auc"]), textcoords="offset points",
                       xytext=(5, 5), fontsize=8)

        ax.set_xlabel("Max AUC Gap (worst fairness dimension)")
        ax.set_ylabel("Overall AUC")
        ax.set_title(f"Fairness-Performance Trade-off ({dataset})")
        ax.grid(True, alpha=0.3)

        # Pareto frontier line
        pareto_pts = [(models[n]["max_gap"], models[n]["auc"]) for n in pareto]
        if len(pareto_pts) > 1:
            pareto_pts.sort()
            ax.plot([p[0] for p in pareto_pts], [p[1] for p in pareto_pts],
                   'r--', alpha=0.5, label='Pareto frontier')
            ax.legend()

        # Plot 2: Per-dimension gaps
        ax = axes[1]
        dims = ["activity", "performance", "speed", "retry"]
        model_names = list(models.keys())
        x = np.arange(len(model_names))
        width = 0.2

        for di, dim in enumerate(dims):
            gaps = []
            for name in model_names:
                g = data["models"][name]["subgroup_metrics"].get(dim, {}).get("auc_gap", 0)
                gaps.append(g)
            ax.bar(x + di * width, gaps, width, label=dim)

        ax.set_xticks(x + 1.5 * width)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.set_ylabel("AUC Gap")
        ax.set_title(f"Fairness Gaps by Dimension ({dataset})")
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        outfile = f"tradeoff_{dataset}.png"
        plt.savefig(outfile, dpi=150)
        print(f"\nSaved plot to {outfile}")
        plt.close()

    except ImportError:
        print("\nmatplotlib not available, skipping plot")

    return models


def main():
    datasets = sys.argv[1:] if len(sys.argv) > 1 else ["ASSIST2009", "junyi", "EdNet"]
    for ds in datasets:
        analyze_tradeoff(ds)


if __name__ == "__main__":
    main()
