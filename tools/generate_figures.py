"""Generate 3 figures for the KT fairness paper."""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['axes.unicode_minus'] = False

from matplotlib.font_manager import FontProperties
legend_font = FontProperties(family='DejaVu Sans', size=9)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(BASE, 'figures')


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ─── Figure 1: Single-split vs CV gap comparison ───────────────────────────

def fig1_single_vs_cv():
    datasets = ['ASSIST2009', 'junyi', 'EdNet']
    dims = ['activity', 'performance', 'speed', 'retry']
    dim_labels = ['Activity', 'Performance', 'Speed', 'Retry']
    model = 'DKT-LSTM'

    all_single = load_json(os.path.join(BASE, 'results', 'fairness', 'full_fairness.json'))
    all_cv = load_json(os.path.join(BASE, 'results', 'fairness', '5fold_fairness.json'))

    single_gaps = {}
    cv_gaps = {}

    for ds in datasets:
        sm = all_single[ds]['models'][model]['subgroup_metrics']
        single_gaps[ds] = {d: sm[d]['auc_gap'] for d in dims if d in sm}

        folds = all_cv[ds]['per_fold'][model]
        cv_gaps[ds] = {}
        cv_stds = {}
        for d in dims:
            vals = [f['gaps'][d]['auc_gap'] for f in folds if d in f['gaps']]
            cv_gaps[ds][d] = np.mean(vals)
            cv_stds[d] = np.std(vals)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    x = np.arange(len(dims))
    w = 0.35

    for i, ds in enumerate(datasets):
        ax = axes[i]
        s_vals = [single_gaps[ds].get(d, 0) for d in dims]
        c_vals = [cv_gaps[ds].get(d, 0) for d in dims]
        c_stds = [cv_stds.get(d, 0) for d in dims]

        bars1 = ax.bar(x - w/2, s_vals, w, label='Single split', color='#2563EB', alpha=0.9)
        bars2 = ax.bar(x + w/2, c_vals, w, label='5-fold CV mean', color='#F59E0B', alpha=0.9,
                       yerr=c_stds, capsize=3, error_kw={'linewidth': 1})

        ax.set_xlabel('Dimension', fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(dim_labels, fontsize=10)
        ax.set_title(ds, fontsize=12, fontweight='bold')
        if i == 0:
            ax.set_ylabel('AUC Gap', fontsize=11)
        ax.legend(prop=legend_font, loc='upper right')
        ax.set_ylim(0, 0.22)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{FIGDIR}/fig1_single_vs_cv.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('Figure 1 saved.')


# ─── Figure 2: Mitigation Pareto frontier ──────────────────────────────────

def fig2_mitigation_pareto():
    mit = load_json(os.path.join(BASE, 'results', 'mitigation', 'mitigation.json'))

    fig, ax = plt.subplots(figsize=(6.5, 5))

    def pareto_best(entries):
        pts = [(c['mean_auc'], c['mean_max_gap']) for c in entries]
        # Pareto-optimal: no other point has both higher AUC and lower gap
        pareto = []
        for a, g in pts:
            if not any((a2 >= a and g2 <= g) and (a2 > a or g2 < g) for a2, g2 in pts):
                pareto.append((a, g))
        # Return the one with highest AUC among Pareto-optimal
        return max(pareto, key=lambda x: x[0])

    # Baseline (no mitigation)
    irt = mit['irt_reweighting']
    baseline = irt['DKT-LSTM'].get('a0_b0', list(irt['DKT-LSTM'].values())[0])
    ax.scatter([baseline['mean_auc']], [baseline['mean_max_gap']],
               c='#111827', marker='*', s=200, label='Baseline (no mitigation)', zorder=4)

    # IRT reweighting — Pareto best (highest AUC among optimal)
    irt_best = pareto_best(list(irt['DKT-LSTM'].values()))
    # Skip if same as baseline
    if abs(irt_best[0] - baseline['mean_auc']) > 0.001 or abs(irt_best[1] - baseline['mean_max_gap']) > 0.001:
        ax.scatter([irt_best[0]], [irt_best[1]], c='#2563EB', marker='o', s=90, label='IRT reweighting', zorder=3)

    # Adversarial debiasing — Pareto best
    adv = mit['adversarial_debiasing']
    adv_best = pareto_best(list(adv['results'].values()))
    ax.scatter([adv_best[0]], [adv_best[1]], c='#EF4444', marker='s', s=90, label='Adversarial debiasing', zorder=3)

    # Fairness loss — Pareto best
    flo = mit['fairness_loss']
    flo_best = pareto_best(list(flo['results'].values()))
    ax.scatter([flo_best[0]], [flo_best[1]], c='#10B981', marker='^', s=90, label='Fairness-constrained loss', zorder=3)

    # Posthoc calibration
    post = mit['posthoc_calibration']
    post_auc = np.mean([r['original_auc'] for r in post['fold_results']])
    post_gaps_per_fold = []
    for r in post['fold_results']:
        gaps = r.get('original_gaps', {})
        if gaps:
            post_gaps_per_fold.append(max(gaps.values()))
    post_gap = np.mean(post_gaps_per_fold) if post_gaps_per_fold else 0.11
    ax.scatter([post_auc], [post_gap], c='#8B5CF6', marker='D', s=90, label='Posthoc temp. scaling', zorder=3)

    ax.set_xlabel('Overall AUC', fontsize=12)
    ax.set_ylabel('Max Fairness Gap (AUC)', fontsize=12)
    ax.set_title('Mitigation: AUC vs Fairness Gap (ASSIST2009, DKT-LSTM)', fontsize=12, fontweight='bold')
    ax.legend(prop=legend_font, loc='center right')
    ax.grid(alpha=0.3)
    xmin = min(irt_best[0], baseline['mean_auc'], adv_best[0], flo_best[0], post_auc) - 0.005
    ymax = max(irt_best[1], baseline['mean_max_gap'], adv_best[1], flo_best[1], post_gap) + 0.005
    ax.set_xlim(left=xmin)
    ax.set_ylim(top=ymax)

    plt.tight_layout()
    plt.savefig(f'{FIGDIR}/fig2_mitigation_pareto.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('Figure 2 saved.')


# ─── Figure 3: Bernoulli variance vs AUC scatter ───────────────────────────

def fig3_variance_auc():
    subgroups = {
        'Retry=0':    {'p': 0.821, 'n': 607},
        'Retry=1':    {'p': 0.820, 'n': 491},
        'Retry=2-3':  {'p': 0.733, 'n': 779},
        'Retry=4+':   {'p': 0.653, 'n': 2007},
        'Perf Q1':    {'p': 0.278, 'n': 777},
        'Perf Q5':    {'p': 0.891, 'n': 777},
    }

    for sg in subgroups.values():
        sg['var'] = sg['p'] * (1 - sg['p'])

    all_fairness = load_json(os.path.join(BASE, 'results', 'fairness', 'full_fairness.json'))
    sm = all_fairness['ASSIST2009']['models']['DKT-LSTM']['subgroup_metrics']

    retry_subgroups = sm['retry']['subgroups']
    perf_subgroups = sm['performance']['subgroups']

    auc_map = {}
    for name, data in retry_subgroups.items():
        auc_map[name] = data['auc']
    for name, data in perf_subgroups.items():
        auc_map[name] = data['auc']

    labels = []
    variances = []
    aucs = []
    name_map = {
        'Retry=0': '0',
        'Retry=1': '1',
        'Retry=2-3': '2-3',
        'Retry=4+': '4+',
        'Perf Q1': 'Q1',
        'Perf Q5': 'Q5',
    }

    for label, sg in subgroups.items():
        mapped = name_map[label]
        if mapped in auc_map:
            labels.append(label)
            variances.append(sg['var'])
            aucs.append(auc_map[mapped])

    fig, ax = plt.subplots(figsize=(6.5, 5))

    offsets = {
        'Retry=0': (8, 5),
        'Retry=1': (8, -12),
        'Retry=2-3': (-50, -15),
        'Retry=4+': (-30, 10),
        'Perf Q1': (8, -12),
        'Perf Q5': (8, 5),
    }

    colors = ['#EF4444' if 'Retry' in l else '#2563EB' for l in labels]
    for i, (v, a, l) in enumerate(zip(variances, aucs, labels)):
        ax.scatter(v, a, c=colors[i], s=100, zorder=3, edgecolors='black', linewidth=0.5)
        ox, oy = offsets.get(l, (8, 5))
        ax.annotate(l, (v, a), textcoords='offset points', xytext=(ox, oy), fontsize=9)

    z = np.polyfit(variances, aucs, 1)
    p = np.poly1d(z)
    x_line = np.linspace(min(variances) - 0.01, max(variances) + 0.01, 100)
    ax.plot(x_line, p(x_line), '--', color='gray', alpha=0.7, linewidth=1.5)

    r = np.corrcoef(variances, aucs)[0, 1]
    ax.text(0.05, 0.18, f'r = {r:.3f}', transform=ax.transAxes, fontsize=11,
            verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    ax.set_xlabel('Bernoulli Variance  p(1-p)', fontsize=12)
    ax.set_ylabel('Subgroup AUC', fontsize=12)
    ax.set_title('Label Variance vs Model AUC (ASSIST2009, DKT-LSTM)', fontsize=12, fontweight='bold')
    ax.grid(alpha=0.3)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#EF4444', markersize=10, label='Retry subgroups'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#2563EB', markersize=10, label='Performance subgroups'),
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc='center right')

    plt.tight_layout()
    plt.savefig(f'{FIGDIR}/fig3_variance_auc.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('Figure 3 saved.')


if __name__ == '__main__':
    fig1_single_vs_cv()
    fig2_mitigation_pareto()
    fig3_variance_auc()
    print('All figures generated.')
