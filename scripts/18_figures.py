#!/usr/bin/env python
"""Figures F1–F8 -> figures/F<k>_<name>.{png,pdf}. Colour-blind-safe (Okabe–Ito categorical palette with marker /
line-style secondary encoding; diverging RdBu centred at 0 through a neutral midpoint, continuous, no thresholds).
Data: results/runs.csv, results/ranks/, results/invariance.md, results/apparent_motion.csv, manifests/generated.csv.
"""
import csv
import os
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import CenteredNorm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DATASETS, DESCRIPTORS, MAGNITUDES, datasets

FIG = os.path.join(REPO, 'figures'); RANKS = os.path.join(REPO, 'results', 'ranks')
SEEDS = [1, 2, 3]; MAG4 = ['zero', 'low', 'mid', 'high']
OI = ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7', '#000000', '#999999']   # Okabe–Ito + grey
DCOL = dict(zip(DESCRIPTORS, OI)); DMK = dict(zip(DESCRIPTORS, ['o', 's', '^', 'v', 'D', 'P', 'X', '<', '>']))
FAMILY = {'SAD': 'handcrafted / early CNN', 'HDC-DELF': 'handcrafted / early CNN', 'AlexNet': 'handcrafted / early CNN',
          'NetVLAD': 'aggregated', 'PatchNetVLAD': 'aggregated', 'CosPlace': 'place-trained global', 'EigenPlaces': 'place-trained global',
          'MixVPR': 'place-trained global', 'SALAD': 'foundation'}
FCOL = {'handcrafted / early CNN': '#E69F00', 'aggregated': '#56B4E9', 'place-trained global': '#009E73', 'foundation': '#CC79A7'}
GENCOL = {'zero': '#999999', 'homography': '#56B4E9', 'warp_only': '#E69F00', 'genwarp': '#0072B2', 'viewcrafter': '#D55E00'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.5,
                     'legend.frameon': False, 'figure.dpi': 110})
_rk = {}
PITTS = 'Pitts30k'   # sixth dataset, query side only, n = 1000 per seed; F5 / F6 stay on the five original datasets
HAVE_P = os.path.exists(os.path.join(RANKS, f'{PITTS}__SALAD__query__synth_only__genwarp__high__s3__n1000.csv'))
DS6 = DATASETS + ([PITTS] if HAVE_P else [])


def NQ(ds):
    return 1000 if ds == PITTS else 100


def load_runs():
    L = {}
    for r in csv.DictReader(open(os.path.join(REPO, 'results', 'runs.csv'))):
        L[(r['dataset'], r['descriptor'], r['side'], r['generator'], r['magnitude'], r['N'], r['synth_seed'], r['subset'], r['metric'])] = float(r['value'])
    return L


def ranks(ds, d, side, subset, gen, mag, seed, n):
    key = f'{ds}__{d}__{side}__{subset}__{gen}__{mag}__s{seed}__n{n}'
    if key not in _rk:
        p = os.path.join(RANKS, key + '.csv')
        if not os.path.exists(p):
            _rk[key] = None
        else:
            rows = [r for r in csv.DictReader(open(p, newline='')) if r['rank'] != '']
            _rk[key] = (np.array([int(r['rank']) if r['rank'] else 10 ** 6 for r in rows]), np.array([int(r['source_rank']) if r['source_rank'] else -1 for r in rows]))
    return _rk[key]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.png'), dpi=200, bbox_inches='tight'); fig.savefig(os.path.join(FIG, name + '.pdf'), bbox_inches='tight'); plt.close(fig)
    print('wrote', name)


def paired_delta(ds, d, gen, mag, seed, n=None):
    n = n or NQ(ds)
    rk = ranks(ds, d, 'query', 'synth_only', gen, mag, seed, n)
    if rk is None:
        return np.nan, np.nan
    r, s = rk; ok = s == 1
    return float((r == 1).mean() - (s == 1).mean()), float((r[ok] == 1).mean()) if ok.any() else np.nan


def main():
    os.makedirs(FIG, exist_ok=True)
    L = load_runs()
    base = {(ds, d): L[(ds, d, '', '', '', '', '', 'real_only', 'R@1')] for ds in DATASETS for d in DESCRIPTORS}
    if HAVE_P:   # PatchNetVLAD's Pitts30k baseline = R@1 of the 3,000 selected sources (top-100 re-rank), not all 6,816 queries
        for d in DESCRIPTORS:
            base[(PITTS, d)] = L[(PITTS, d, '', '', '', '', '', 'real_only', 'R@1')] if d != 'PatchNetVLAD' else float(np.mean([(ranks(PITTS, d, 'query', 'synth_only', 'genwarp', 'zero', s, 1000)[1] == 1).mean() for s in SEEDS]))

    # F1 heatmaps
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    M = {}
    for mag in MAG4:
        M[mag] = np.array([[np.mean([L[(ds, d, 'query', 'genwarp', mag, str(NQ(ds)), str(s), 'synth_only', 'R@1')] for s in SEEDS]) - base[(ds, d)] for d in DESCRIPTORS] for ds in DS6])
    vmax = max(abs(v).max() for v in M.values()); norm = CenteredNorm(vcenter=0, halfrange=vmax)
    for ax, mag in zip(axes, MAG4):
        im = ax.imshow(M[mag], cmap='RdBu', norm=norm, aspect='auto')
        ax.set_title(f'{mag}' + (' (identical camera)' if mag == 'zero' else '')); ax.set_xticks(range(len(DESCRIPTORS))); ax.set_xticklabels(DESCRIPTORS, rotation=60, ha='right')
        ax.set_yticks(range(len(DS6))); ax.set_yticklabels(DS6); ax.grid(False)
        for i in range(len(DS6)):
            for j in range(len(DESCRIPTORS)):
                ax.text(j, i, f'{M[mag][i, j]:+.2f}', ha='center', va='center', fontsize=6.5, color='black' if abs(M[mag][i, j]) < 0.6 * vmax else 'white')
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01); cb.set_label('ΔR@1 = synth_only R@1 − baseline R@1 (mean over seeds)')
    fig.suptitle('F1  Query side, GenWarp, n = 100' + (' (Pitts30k n = 1000)' if HAVE_P else '') + ': ΔR@1 per dataset × descriptor', y=1.04)
    save(fig, 'F1_delta_r1_heatmaps')

    # F2 decomposition bars at high
    conds = [('zero', 'genwarp', 'zero'), ('homography', 'homography', 'high'), ('warp_only', 'warp_only', 'high'), ('genwarp', 'genwarp', 'high')]
    fig, axes = plt.subplots(1, len(DS6), figsize=(3 * len(DS6), 3.2), sharey=True)
    for ax, ds in zip(axes, DS6):
        for k, (name, gen, mag) in enumerate(conds):
            per_seed = [np.mean([paired_delta(ds, d, gen, mag, s)[0] for d in DESCRIPTORS]) for s in SEEDS]
            ax.bar(k, np.mean(per_seed), yerr=np.std(per_seed, ddof=1), color=GENCOL[name], width=0.7, capsize=3, edgecolor='none')
            ax.text(k, np.mean(per_seed) - 0.015, f'{np.mean(per_seed):+.2f}', ha='center', va='top', fontsize=7)
        ax.axhline(0, color='black', lw=0.6); ax.set_xticks(range(4)); ax.set_xticklabels([c[0] for c in conds], rotation=30, ha='right'); ax.set_title(ds)
    axes[0].set_ylabel('paired ΔR@1 (descriptor mean)')
    fig.suptitle('F2  Decomposition at high magnitude (zero = identical camera): paired ΔR@1, mean ± SD over seeds', y=1.03)
    save(fig, 'F2_decomposition_bars')

    # F3 invariance scatter
    txt = open(os.path.join(REPO, 'results', 'invariance.md')).read()
    sec = txt.split('## zero pose: d_self and d_gap')[1].split('\n## ')[0]
    pts = []
    for ln in sec.split('\n'):
        if ln.startswith('| ') and not ln.startswith('| dataset') and '---' not in ln:
            c = [x.strip() for x in ln.strip().strip('|').split('|')]
            if len(c) >= 9 and c[6] != 'n/a' and c[8] != 'n/a':
                pts.append((c[0], c[1], float(c[6]), float(c[8])))
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for fam in FCOL:
        P = [p for p in pts if FAMILY[p[1]] == fam]
        ax.scatter([p[2] for p in P], [p[3] for p in P], c=FCOL[fam], s=36, label=fam, edgecolor='white', linewidth=0.6, zorder=3)
    for p in pts:
        if p[2] > 0.6 or p[3] < -0.12:
            ax.annotate(f'{p[0][:4]}/{p[1]}', (p[2], p[3]), fontsize=6, xytext=(3, 3), textcoords='offset points')
    rho = (re.search(r'over (54) dataset × descriptor cells \(all descriptors, six datasets with Pitts30k\): \*\*ρ = (-?[\d.]+)\*\* \(p = ([^)]*)\)', txt)
           or re.search(r'over (45) dataset × descriptor cells \(all descriptors\): \*\*ρ = (-?[\d.]+)\*\* \(p = ([^)]*)\)', txt))
    ax.axhline(0, color='black', lw=0.6); ax.set_xlabel('ratio at zero pose = mean d_self / mean d_gap'); ax.set_ylabel('paired ΔR@1 at zero pose (mean over seeds)')
    ax.set_title(f'F3  Re-rendering invariance vs zero-pose loss ({len(pts)} dataset × descriptor cells)' + (f'\nSpearman ρ = {rho.group(2)} (p = {rho.group(3)}, {rho.group(1)} cells)' if rho else ''), fontsize=9)
    ax.legend(title='descriptor family', fontsize=7, title_fontsize=7, loc='lower left'); save(fig, 'F3_invariance_scatter')

    # F4 survival vs magnitude
    fig, axes = plt.subplots(1, len(DS6), figsize=(3 * len(DS6), 3.2), sharey=True)
    for ax, ds in zip(axes, DS6):
        for d in DESCRIPTORS:
            y = [np.nanmean([paired_delta(ds, d, 'genwarp', mag, s)[1] for s in SEEDS]) for mag in MAG4]
            ax.plot(range(4), y, color=DCOL[d], marker=DMK[d], ms=4, lw=1.4, label=d)
        ax.set_xticks(range(4)); ax.set_xticklabels(MAG4); ax.set_title(ds); ax.set_ylim(0.3, 1.02)
    axes[0].set_ylabel('survival = P(view correct | source correct)'); axes[-1].legend(fontsize=6.5, loc='lower left', ncol=1)
    fig.suptitle('F4  Survival vs viewpoint magnitude (query side, GenWarp, n = 100' + ('; Pitts30k n = 1000' if HAVE_P else '') + ', mean over seeds)', y=1.03); save(fig, 'F4_survival_vs_magnitude')

    # F5 reference side
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.0), sharey=True)
    ns = [10, 50, 100]
    for ax, ds in zip(axes, DATASETS):
        for mag in MAGNITUDES:
            cells = np.array([[np.mean([L[(ds, d, 'ref', 'genwarp', mag, str(n), str(s), 'mixed', 'R@1')] for s in SEEDS]) - base[(ds, d)] for d in DESCRIPTORS] for n in ns])
            col = {'low': '#56B4E9', 'mid': '#0072B2', 'high': '#D55E00'}[mag]
            ax.plot(ns, cells.mean(1), color=col, marker='o', ms=4, lw=1.5, label=mag); ax.fill_between(ns, cells.min(1), cells.max(1), color=col, alpha=0.15, lw=0)
        ax.axhline(0, color='black', lw=0.6); ax.set_xticks(ns); ax.set_title(ds); ax.set_xlabel('n synthetic references')
    axes[0].set_ylabel('ΔR@1 of real queries (descriptor mean, band = min/max descriptor)'); axes[0].legend(fontsize=7)
    fig.suptitle('F5  Reference-side augmentation: ΔR@1 vs n per magnitude (GenWarp, seeds averaged)', y=1.04); save(fig, 'F5_reference_side')

    # F6 legacy vs corrected
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for mag in MAGNITUDES:
        col = {'low': '#56B4E9', 'mid': '#0072B2', 'high': '#D55E00'}[mag]
        auc = [np.mean([L[(ds, d, 'query', 'genwarp', mag, str(n), str(s), 'mixed', 'AUC_multi')] for ds in DATASETS for d in DESCRIPTORS for s in SEEDS]) for n in ns]
        r1 = [np.mean([L[(ds, d, 'query', 'genwarp', mag, str(n), str(s), 'synth_only', 'R@1')] for ds in DATASETS for d in DESCRIPTORS for s in SEEDS]) for n in ns]
        axes[0].plot(ns, auc, color=col, marker='o', ms=4, lw=1.5, label=mag); axes[1].plot(ns, r1, color=col, marker='o', ms=4, lw=1.5, label=mag)
    b_auc = np.mean([L[(ds, d, '', '', '', '', '', 'real_only', 'AUC_multi')] for ds in DATASETS for d in DESCRIPTORS]); b_r1 = np.mean([base[(ds, d)] for ds in DATASETS for d in DESCRIPTORS])
    axes[0].axhline(b_auc, color='black', lw=0.8, ls='--', label='real only'); axes[1].axhline(b_r1, color='black', lw=0.8, ls='--', label='real only (all queries)')
    axes[0].set_title('old protocol: pooled real + n synthetic queries, AUC_multi'); axes[1].set_title('corrected: n synthetic queries alone, R@1')
    for ax in axes:
        ax.set_xticks(ns); ax.set_xlabel('n synthetic queries'); ax.legend(fontsize=7)
    axes[0].set_ylabel('AUC_multi (mean over 5 datasets × 9 descriptors × 3 seeds)'); axes[1].set_ylabel('synth_only R@1 (same mean)')
    fig.suptitle('F6  The apparent dependence on n is the real/synthetic mix', y=1.04); save(fig, 'F6_legacy_vs_corrected')

    # F7 generators
    AM = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(REPO, 'results', 'apparent_motion.csv'))):
        AM[(r['dataset'], r['magnitude'], r['generator'])].append(float(r['flow_norm']))
    AM = {k: 100 * float(np.median(v)) for k, v in AM.items()}
    VCDS = ['GardensPoint', 'Corridor', 'SFU'] + ([PITTS] if HAVE_P and (PITTS, 'high', 'viewcrafter') in AM and ranks(PITTS, 'SALAD', 'query', 'synth_only', 'viewcrafter', 'high', 1, 50) is not None else [])
    fig, axes = plt.subplots(1, len(VCDS), figsize=(3.7 * len(VCDS), 3.4), sharey=True)
    for ax, ds in zip(axes, VCDS):
        for k, mag in enumerate(['zero', 'mid', 'high']):
            for j, gen in enumerate(['genwarp', 'viewcrafter']):
                vals = [paired_delta(ds, d, gen, mag, 1, 50)[0] for d in DESCRIPTORS]
                x = k + (j - 0.5) * 0.36
                ax.bar(x, np.mean(vals), width=0.34, color=GENCOL[gen], yerr=np.std(vals, ddof=1) / np.sqrt(len(vals)), capsize=2, edgecolor='none', label=gen if k == 0 else None)
                fl = (AM.get((ds, mag, gen), 0.0) - AM.get((ds, 'zero', gen), 0.0)) if mag != 'zero' else None   # net of the zero-pose floor
                ax.text(x, 0.012, f'{fl:.1f}%' if fl else '–', ha='center', va='bottom', fontsize=6.5, color='#333333')
        ax.axhline(0, color='black', lw=0.6); ax.set_xticks(range(3)); ax.set_xticklabels(['zero', 'mid', 'high']); ax.set_title(ds)
    axes[0].set_ylabel('paired ΔR@1 (descriptor mean ± SE over 9 descriptors)'); axes[0].legend(fontsize=7, loc='lower left')
    fig.suptitle('F7  GenWarp vs ViewCrafter on the same 50 sources (seed 1); labels = net apparent motion (flow at magnitude − flow at zero pose), % of image diagonal', y=1.04)
    save(fig, 'F7_generator_comparison')

    # F8 mask_fraction distributions
    man = [r for r in csv.DictReader(open(os.path.join(REPO, 'manifests', 'generated.csv'))) if r['generator'] == 'genwarp' and r['mask_fraction']]
    fig, axes = plt.subplots(1, len(DS6), figsize=(3 * len(DS6), 3.0), sharey=True)
    for ax, ds in zip(axes, DS6):
        data = [[float(r['mask_fraction']) for r in man if r['dataset'] == ds and r['magnitude'] == mag] for mag in MAG4]
        parts = ax.violinplot(data, positions=range(4), showmedians=True, widths=0.8)
        for pc, mag in zip(parts['bodies'], MAG4):
            pc.set_facecolor({'zero': '#999999', 'low': '#56B4E9', 'mid': '#0072B2', 'high': '#D55E00'}[mag]); pc.set_alpha(0.6)
        for key in ('cbars', 'cmins', 'cmaxes', 'cmedians'):
            parts[key].set_color('#333333'); parts[key].set_linewidth(0.8)
        ax.set_xticks(range(4)); ax.set_xticklabels(MAG4); ax.set_title(ds)
        for k, dd in enumerate(data):
            ax.text(k, 0.62, f'med {np.median(dd):.2f}', ha='center', fontsize=6.5)
    axes[0].set_ylabel('mask_fraction (share of target pixels without a source pixel)'); axes[0].set_ylim(-0.02, 0.68)
    fig.suptitle('F8  Disocclusion (mask_fraction) per dataset × magnitude, GenWarp, all seeds and sides (600 views per cell' + ('; Pitts30k query side, 3,000' if HAVE_P else '') + ')', y=1.04); save(fig, 'F8_mask_fraction')


if __name__ == '__main__':
    main()
