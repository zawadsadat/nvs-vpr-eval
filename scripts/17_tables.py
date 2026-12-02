#!/usr/bin/env python
"""Final tables T1–T10 -> tables/T<k>_<name>.{csv,tex} (LaTeX booktabs).

Conventions: every mean ± SD is over synthesis seeds (1–3); every 95 % CI is a percentile bootstrap over queries
(B = 1000; for synthetic cells the resampling unit is the (query, seed) view event, for descriptor means the
view with all its descriptors attached). CIs are written to the CSV and summarised in the LaTeX table note as the
range of CI half-widths. Sources: results/runs.csv, results/ranks/*.csv, cached features (AUC bootstrap),
results/invariance.md, results/gt_agreement.csv, results/apparent_motion.csv, audit/.
"""
import csv
import importlib.util
import os
import re
import subprocess
import sys
from collections import defaultdict
from glob import glob

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DATASETS, DESCRIPTORS, MAGNITUDES, datasets
from nvsvpr.eval import Spec, compose

# NVSVPR_RESULTS / NVSVPR_TABLES: alternative runs.csv + ranks/ and output directory (diagnostic variants only)
RES_DIR = os.environ.get('NVSVPR_RESULTS') or os.path.join(REPO, 'results')
TAB = os.environ.get('NVSVPR_TABLES') or os.path.join(REPO, 'tables'); RANKS = os.path.join(RES_DIR, 'ranks')
SEEDS = [1, 2, 3]; B = 1000; RNG = np.random.default_rng(20261108)
MAG4 = ['zero', 'low', 'mid', 'high']
# Pitts30k (sixth dataset, query side only, n = 1000 per seed). Its CIs resample the 284 panorama positions (cluster
# bootstrap, 24 views per position are not independent) with a separate generator, so the five original datasets' CIs
# are unchanged. T5 / T6 stay on the five original datasets.
PITTS = 'Pitts30k'
HAVE_P = os.path.exists(os.path.join(RANKS, f'{PITTS}__SALAD__query__synth_only__genwarp__high__s3__n1000.csv'))
DS6 = DATASETS + ([PITTS] if HAVE_P else [])
RNG_P = np.random.default_rng(20261119)
_GID = {}
# gt_convention (nvsvpr.datasets.GT_CONVENTION): under the two hard conventions every table note says so; under soft_positive nothing changes
from nvsvpr.datasets import GT_CONVENTION
CONV_NOTE = {'soft_positive': '',
             'hard_ignore_soft': ' Ground-truth convention hard_ignore_soft: the positive set is the hard GT; on GardensPoint, StLucia and SFU references inside the soft window but outside the hard set are removed from the ranking (neither correct nor wrong), and the 35 StLucia queries without a hard positive are excluded.',
             'hard_strict': ' Ground-truth convention hard_strict: the positive set is the hard GT; on GardensPoint, StLucia and SFU a reference inside the soft window but outside the hard set counts as wrong, and the 35 StLucia queries without a hard positive are excluded.'}[GT_CONVENTION]
CLUSTER_NOTE = (' Pitts30k: 1,000 sources per seed; its CIs resample the 284 panorama positions (cluster bootstrap, the 24 views of a position are not independent); '
                'the other datasets resample queries.') if HAVE_P else ''


def NQ(ds):
    return 1000 if ds == PITTS else 100


def gid(stem):
    """panorama-position cluster id of a Pitts30k stem ('@east@north@...'); None for other datasets."""
    if not stem.startswith('@'):
        return -1
    f = stem.split('@'); return _GID.setdefault((f[1], f[2]), len(_GID))
os.makedirs(TAB, exist_ok=True)
_rk = {}


def load_runs():
    L = {}
    for r in csv.DictReader(open(os.path.join(RES_DIR, 'runs.csv'))):
        L[(r['dataset'], r['descriptor'], r['side'], r['generator'], r['magnitude'], r['N'], r['synth_seed'], r['subset'], r['metric'])] = float(r['value'])
    return L


def ranks(spec_id):
    if spec_id not in _rk:
        p = os.path.join(RANKS, spec_id + '.csv')
        if not os.path.exists(p):
            _rk[spec_id] = None
        else:
            rows = [r for r in csv.DictReader(open(p, newline='')) if r['rank'] != '']
            _rk[spec_id] = dict(rank=np.array([int(r['rank']) if r['rank'] else 10 ** 6 for r in rows]),
                                src=np.array([int(r['source_rank']) if r.get('source_rank') else -1 for r in rows]),
                                syn=np.array([int(r['is_synthetic']) for r in rows]),
                                top1syn=np.array([int(r['top1_is_synthetic']) for r in rows]),
                                grp=np.array([gid(r['source_stem']) for r in rows]))
    return _rk[spec_id]


def sid(ds, d, side, subset, gen, mag, seed, n):
    return f'{ds}__{d}__{side}__{subset}__{gen}__{mag}__s{seed}__n{n}'


def boot(x, stat=np.mean, groups=None):
    """percentile bootstrap CI over rows of x (1-D or 2-D: rows resampled, stat applied to the resample).
    groups (Pitts30k): cluster bootstrap, whole clusters (panorama positions) are resampled with replacement."""
    x = np.asarray(x, float); n = x.shape[0]
    if n == 0:
        return (np.nan, np.nan)
    if groups is not None and (np.asarray(groups) >= 0).all():
        groups = np.asarray(groups); order = np.argsort(groups, kind='stable'); u, start = np.unique(groups[order], return_index=True)
        members = np.split(order, start[1:])
        vals = np.array([stat(x[np.concatenate([members[c] for c in RNG_P.integers(0, len(u), len(u))])]) for _ in range(B)])
        return (float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5)))
    idx = RNG.integers(0, n, size=(B, n))
    vals = np.array([stat(x[i]) for i in idx])
    return (float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5)))


def surv(r, s):
    ok = s == 1
    return float((r[ok] == 1).mean()) if ok.any() else np.nan


def f3(x, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return 'n/a'
    return f'{x:+.3f}' if sign else f'{x:.3f}'


def msd(vals, sign=False):
    v = np.asarray(vals, float); v = v[np.isfinite(v)]
    if v.size == 0:
        return 'n/a'
    return f3(v.mean(), sign) if v.size == 1 else f'{v.mean():+.3f} ± {v.std(ddof=1):.3f}' if sign else f'{v.mean():.3f} ± {v.std(ddof=1):.3f}'


def ci_s(ci):
    return '' if not np.isfinite(ci[0]) else f'[{ci[0]:.3f}, {ci[1]:.3f}]'


def tex_escape(s):
    return str(s).replace('%', r'\%').replace('_', r'\_').replace('±', r'$\pm$').replace('Δ', r'$\Delta$').replace('≥', r'$\geq$').replace('→', r'$\rightarrow$').replace('ρ', r'$\rho$').replace('κ', r'$\kappa$').replace('✓', r'\checkmark').replace('✗', r'$\times$')


def write_table(name, header, rows, caption, note, ci_cols=()):
    """rows: list of lists (strings). ci_cols: indices of columns holding '[lo, hi]' strings -> CSV only, LaTeX gets a note."""
    with open(os.path.join(TAB, name + '.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    keep = [i for i in range(len(header)) if i not in ci_cols]
    hw = []
    for r in rows:
        for i in ci_cols:
            m = re.match(r'\[(-?[\d.]+), (-?[\d.]+)\]', str(r[i]))
            if m:
                hw.append((float(m.group(2)) - float(m.group(1))) / 2)
    ci_note = f' 95 \\% bootstrap CIs over queries (B = {B}) are in {tex_escape(name)}.csv; their half-widths range from {min(hw):.3f} to {max(hw):.3f}.' if hw else ''
    if CONV_NOTE and name[:2] in ('T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T9') or (CONV_NOTE and name.startswith('T10')):
        note = (note + CONV_NOTE).strip()
        caption = caption.replace('GTsoft positives', 'positives per the ground-truth convention').replace('inherited soft GT', 'inherited positive set')
    col = 'l' * sum(1 for i in keep if i < 2) + 'r' * (len(keep) - sum(1 for i in keep if i < 2))
    lines = ['\\begin{table*}[t]', '\\centering', '\\caption{' + tex_escape(caption) + ci_note + (' ' + tex_escape(note) if note else '') + '}',
             '\\label{tab:' + name + '}', '\\small', '\\begin{tabular}{' + col + '}', '\\toprule',
             ' & '.join(tex_escape(header[i]) for i in keep) + ' \\\\', '\\midrule']
    for r in rows:
        lines.append(' & '.join(tex_escape(r[i]) for i in keep) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table*}', '']
    open(os.path.join(TAB, name + '.tex'), 'w').write('\n'.join(lines))
    print(f'  {name}: {len(rows)} rows')


def auc_single_from(best, correct, haspos, n_thresh=100):
    """tutorial createPR(single) on per-query (best score, best-is-positive, query-has-positive)."""
    GTP = int(haspos.sum())
    if GTP == 0:
        return np.nan
    P, R = [1.0], [0.0]
    for t in np.linspace(best.max(), best.min(), n_thresh):   # descending thresholds: R increases from the (1, 0) start point
        pred = best >= t
        TP = int((pred & correct).sum()); FP = int((pred & ~correct).sum())
        P.append(TP / (TP + FP) if TP + FP else 1.0); R.append(TP / GTP)
    return float(abs(np.trapz(P, R)))


def main():
    L = load_runs()
    base = {(ds, d): L[(ds, d, '', '', '', '', '', 'real_only', 'R@1')] for ds in DATASETS for d in DESCRIPTORS}
    pnv_src = None
    if HAVE_P:
        for d in DESCRIPTORS:
            if d != 'PatchNetVLAD':
                base[(PITTS, d)] = L[(PITTS, d, '', '', '', '', '', 'real_only', 'R@1')]
        # PatchNetVLAD on Pitts30k is not run on all 6,816 queries: its baseline is the 3,000 selected sources (top-100 re-rank)
        rk3 = [ranks(sid(PITTS, 'PatchNetVLAD', 'query', 'synth_only', 'genwarp', 'zero', s, 1000)) for s in SEEDS]
        pnv_src = dict(src=np.concatenate([r['src'] for r in rk3]), grp=np.concatenate([r['grp'] for r in rk3]))
        base[(PITTS, 'PatchNetVLAD')] = float((pnv_src['src'] == 1).mean())

    # ---------------------------------------------------------------- T1 baseline
    print('T1'); rows = []
    for ds in DS6:
        for d in DESCRIPTORS:
            if (ds, d) == (PITTS, 'PatchNetVLAD'):
                sr = pnv_src['src']; g = pnv_src['grp']
                rows.append([ds, d, f3(float((sr == 1).mean())), ci_s(boot((sr == 1).astype(float), groups=g)), f3(float((sr <= 5).mean())),
                             ci_s(boot((sr <= 5).astype(float), groups=g)), 'n/a', ''])
                continue
            rk = ranks(f'{ds}__{d}__real_only'); r = rk['rank']; has = r < 10 ** 6
            g = rk['grp'][has] if ds == PITTS else None
            c1, c5 = boot((r[has] == 1).astype(float), groups=g), boot((r[has] <= 5).astype(float), groups=g)
            comp = compose(Spec(ds, d)); S = np.asarray(comp.S); GT = np.asarray(comp.GTsoft, bool)
            am = S.argmax(0); best = S[am, np.arange(S.shape[1])]; corr = GT[am, np.arange(S.shape[1])]; hp = GT.any(0)
            X = np.stack([best, corr, hp], 1)[hp]          # queries without a positive are excluded
            ca = boot(X, lambda x: auc_single_from(x[:, 0], x[:, 1] > 0.5, x[:, 2] > 0.5), groups=rk['grp'] if ds == PITTS else None)
            rows.append([ds, d, f3(L[(ds, d, '', '', '', '', '', 'real_only', 'R@1')]), ci_s(c1), f3(L[(ds, d, '', '', '', '', '', 'real_only', 'R@5')]), ci_s(c5),
                         f3(L[(ds, d, '', '', '', '', '', 'real_only', 'AUC_single')]), ci_s(ca)])
    write_table('T1_baseline', ['dataset', 'descriptor', 'R@1', 'R@1 95% CI', 'R@5', 'R@5 95% CI', 'AUC_single', 'AUC_single 95% CI'], rows,
                f'Baseline on the real splits (real queries vs real references, GTsoft positives): R@1, R@5 and the single-best-match PR-AUC, 9 descriptors × {len(DS6)} datasets.',
                ('Pitts30k: all 6,816 test queries vs the 10,000-image database, positives within 25 m; PatchNetVLAD on Pitts30k uses its published protocol (NetVLAD top-100 retrieval + local re-ranking) '
                 'and is computed on the 3,000 selected source queries only (no AUC).' + CLUSTER_NOTE) if HAVE_P else '', ci_cols=(3, 5, 7))

    # ---------------------------------------------------------------- T2 synthetic-query recognizability (genwarp n=100)
    print('T2'); rows = []
    for ds in DS6:
        for d in DESCRIPTORS:
            row = [ds, d]
            for mag in MAG4:
                r1, sv, pooled_r, pooled_s, pooled_g = [], [], [], [], []
                for s in SEEDS:
                    rk = ranks(sid(ds, d, 'query', 'synth_only', 'genwarp', mag, s, NQ(ds)))
                    if rk is None:
                        continue
                    r1.append(L[(ds, d, 'query', 'genwarp', mag, str(NQ(ds)), str(s), 'synth_only', 'R@1')]); sv.append(surv(rk['rank'], rk['src']))
                    pooled_r.append(rk['rank']); pooled_s.append(rk['src']); pooled_g.append(rk['grp'])
                pr, ps = np.concatenate(pooled_r), np.concatenate(pooled_s); pg = np.concatenate(pooled_g) if ds == PITTS else None
                row += [msd(r1), ci_s(boot((pr == 1).astype(float), groups=pg)), msd(sv), ci_s(boot(np.stack([pr, ps], 1), lambda x: surv(x[:, 0], x[:, 1]), groups=pg))]
            rows.append(row)
    hdr = ['dataset', 'descriptor']
    for mag in MAG4:
        hdr += [f'R@1 {mag}', f'CI R@1 {mag}', f'survival {mag}', f'CI survival {mag}']
    write_table('T2_synthetic_query', hdr, rows,
                'Synthetic-query recognizability: synth_only R@1 (100 GenWarp views per seed vs the real database, mean ± SD over seeds 1–3) and paired survival P(view correct | source correct), per dataset × descriptor × magnitude (zero = identical camera).',
                CLUSTER_NOTE.strip(), ci_cols=tuple(i for i in range(len(hdr)) if hdr[i].startswith('CI')))

    # ---------------------------------------------------------------- T3 decomposition ladder (descriptor mean)
    print('T3')
    LADDER = [('zero', 'genwarp', 'zero'), ('homography', 'homography', None), ('warp_only', 'warp_only', None), ('genwarp', 'genwarp', None)]

    def ladder_cell(ds, mag_use, gen):
        """per-view matrix (views pooled over seeds, descriptors as columns) of deltas and (rank, src) for survival."""
        D, SV, G = [], [], []
        for s in SEEDS:
            cols_d, cols_s = [], []
            for d in DESCRIPTORS:
                rk = ranks(sid(ds, d, 'query', 'synth_only', gen, mag_use, s, NQ(ds)))
                if rk is None:
                    return None
                cols_d.append((rk['rank'] == 1).astype(float) - (rk['src'] == 1).astype(float))
                cols_s.append(np.where(rk['src'] == 1, (rk['rank'] == 1).astype(float), np.nan))
            D.append(np.stack(cols_d, 1)); SV.append(np.stack(cols_s, 1)); G.append(rk['grp'])
        ladder_cell.per_seed = ([x.mean() for x in D], [np.nanmean(x) for x in SV])   # seeds may differ in size when queries are excluded
        return np.concatenate(D), np.concatenate(SV), (np.concatenate(G) if ds == PITTS else None)
    rows = []
    shares = {}
    for ds in DS6:
        for mag in MAGNITUDES:
            row = [ds, mag]
            vals = {}
            for name, gen, fixed in LADDER:
                res = ladder_cell(ds, fixed or mag, gen)
                D, SV, G = res; nq = NQ(ds)
                dmean = float(D.mean()); smean = float(np.nanmean(SV))
                per_seed_d, per_seed_s = ladder_cell.per_seed
                vals[name] = dmean
                row += [f'{dmean:+.3f} ± {np.std(per_seed_d, ddof=1):.3f}', ci_s(boot(D, lambda x: x.mean(), groups=G)), f'{smean:.3f} ± {np.std(per_seed_s, ddof=1):.3f}',
                        ci_s(boot(SV, lambda x: np.nanmean(x), groups=G))]
            shares[(ds, mag)] = vals
            rows.append(row)
    # share of the high loss columns
    for i, (ds, mag) in enumerate([(ds, mag) for ds in DS6 for mag in MAGNITUDES]):
        g_high = shares[(ds, 'high')]['genwarp']
        v = shares[(ds, mag)]
        rows[i] += [f"{v['zero'] / g_high:.0%}" if g_high else 'n/a', f"{v['homography'] / g_high:.0%}" if g_high else 'n/a', f"{v['warp_only'] / g_high:.0%}" if g_high else 'n/a', f"{v['genwarp'] / g_high:.0%}" if g_high else 'n/a']
    hdr = ['dataset', 'magnitude']
    for name, _, _ in LADDER:
        hdr += [f'{name} ΔR@1', f'CI {name} ΔR@1', f'{name} survival', f'CI {name} survival']
    hdr += ['share of high loss: zero', 'share: homography', 'share: warp_only', 'share: genwarp']
    write_table('T3_decomposition_ladder', hdr, rows,
                'Decomposition ladder, query side, n = 100, descriptor mean over the 9 descriptors: paired ΔR@1 (synthetic − source) and survival for the zero-pose re-rendering (seeds 1–3), the planar homography, the depth warp alone and GenWarp at low / mid / high, with the share of the GenWarp-high loss already present in each condition.',
                'Mean ± SD over seeds.' + CLUSTER_NOTE, ci_cols=tuple(i for i in range(len(hdr)) if hdr[i].startswith('CI')))

    # ---------------------------------------------------------------- T4 invariance (parse results/invariance.md)
    print('T4')
    txt = open(os.path.join(REPO, 'results', 'invariance.md')).read()
    sec = txt.split('## ratio = mean d_self / mean d_gap')[1].split('## frac')[0]
    rows = [[c.strip() for c in ln.strip().strip('|').split('|')] for ln in sec.strip().split('\n') if ln.startswith('| ') and not ln.startswith('| dataset') and '---' not in ln]
    rho = re.findall(r'Spearman ρ between ratio\(zero\) and paired ΔR@1\(zero\) over (\d+) dataset × descriptor cells \(([^)]*)\): \*\*ρ = (-?[\d.]+)\*\* \(p = ([^)]*)\)', txt)
    note = ' '.join(f'Spearman ρ(ratio zero, paired ΔR@1 zero) over {n} cells ({who}): ρ = {r} (p = {p}).' for n, who, r, p in rho)
    write_table('T4_invariance', ['dataset', 'descriptor', 'zero', 'homography-low', 'warp_only-low', 'genwarp-low'], rows,
                'Re-rendering invariance from cached features: ratio = mean cosine distance source → own view (d_self) / mean distance source → nearest non-GT reference (d_gap), seeds 1–3 pooled (300 sources per cell; 3,000 for Pitts30k, where d_gap is the nearest of the 10,000 references that is not a positive), for the zero pose and the three low-magnitude conditions.', note)

    # ---------------------------------------------------------------- T5 reference side
    print('T5'); rows = []
    for ds in DATASETS:
        sp = datasets.load(ds); n_ref = sp.n_ref
        for mag in MAGNITUDES:
            row = [ds, mag]
            for n in (10, 50, 100):
                per_desc, cells, hub = [], [], []
                for d in DESCRIPTORS:
                    base_rk = ranks(f'{ds}__{d}__real_only'); b = (base_rk['rank'] == 1).astype(float)
                    deltas, hubs = [], []
                    for s in SEEDS:
                        rk = ranks(sid(ds, d, 'ref', 'mixed', 'genwarp', mag, s, n))
                        if rk is None:
                            continue
                        deltas.append((rk['rank'] == 1).astype(float) - b)
                        hubs.append(rk['top1syn'].mean() / (n / (n_ref + n)))
                    if deltas:
                        per_desc.append(np.mean(deltas, 0)); cells.append(float(np.mean(deltas))); hub.append(np.mean(hubs))
                M = np.stack(per_desc, 1)      # (n_query, n_desc) mean over seeds
                row += [f'{M.mean():+.3f}', ci_s(boot(M, lambda x: x.mean())), f'{min(cells):+.3f} / {max(cells):+.3f}', f'{np.mean(hub):.2f}']
            rows.append(row)
    hdr = ['dataset', 'magnitude']
    for n in (10, 50, 100):
        hdr += [f'ΔR@1 n={n}', f'CI n={n}', f'min / max cell n={n}', f'hubness n={n}']
    write_table('T5_reference_side', hdr, rows,
                'Reference-side augmentation: real queries vs the real database plus n GenWarp views of n references; ΔR@1 vs baseline (descriptor mean over 9 descriptors and seeds 1–3, with the min / max descriptor cell) and the hubness ratio (share of top-1s taken by synthetic references ÷ their share of the database).',
                'The hubness ratio is below 1 in every dataset × magnitude cell at the descriptor mean; the per-descriptor exceptions (n = 100, low / mid / high) are GardensPoint NetVLAD 1.37 / 1.32 / 1.12, GardensPoint CosPlace 1.15 / 1.13 / 0.92 and GardensPoint AlexNet 1.11 at low. Five original datasets only: there is no reference-side experiment on Pitts30k.',
                ci_cols=tuple(i for i in range(len(hdr)) if hdr[i].startswith('CI')))

    # ---------------------------------------------------------------- T6 legacy reconciliation
    print('T6'); rows = []
    for mag in MAGNITUDES:
        for n in (10, 50, 100):
            auc, r1m, r1s, pooled = [], [], [], []          # per-seed averages over the 45 dataset x descriptor cells
            for s in SEEDS:
                auc.append(np.mean([L[(ds, d, 'query', 'genwarp', mag, str(n), str(s), 'mixed', 'AUC_multi')] for ds in DATASETS for d in DESCRIPTORS]))
                r1m.append(np.mean([L[(ds, d, 'query', 'genwarp', mag, str(n), str(s), 'mixed', 'R@1')] for ds in DATASETS for d in DESCRIPTORS]))
                r1s.append(np.mean([L[(ds, d, 'query', 'genwarp', mag, str(n), str(s), 'synth_only', 'R@1')] for ds in DATASETS for d in DESCRIPTORS]))
                for ds in DATASETS:
                    for d in DESCRIPTORS:
                        rk = ranks(sid(ds, d, 'query', 'synth_only', 'genwarp', mag, s, n)); pooled.append((rk['rank'] == 1).astype(float))
            rows.append([mag, n, f'{np.mean(auc):.3f} ± {np.std(auc, ddof=1):.3f}', f'{np.mean(r1m):.3f} ± {np.std(r1m, ddof=1):.3f}', f'{np.mean(r1s):.3f} ± {np.std(r1s, ddof=1):.3f}',
                         ci_s(boot(np.concatenate(pooled)))])
    bl = np.mean([base[(ds, d)] for ds in DATASETS for d in DESCRIPTORS]); bauc = np.mean([L[(ds, d, '', '', '', '', '', 'real_only', 'AUC_multi')] for ds in DATASETS for d in DESCRIPTORS])
    write_table('T6_legacy_reconciliation', ['magnitude', 'n', 'mixed AUC_multi (old protocol)', 'mixed R@1', 'synth_only R@1', 'CI synth_only R@1'], rows,
                f'Legacy reconciliation: the old protocol pooled n synthetic queries with the real queries and reported one multi-match AUC; its apparent dependence on n is the real/synthetic mix. Mean over the 45 dataset × descriptor cells, ± SD over seeds 1–3; the real-only means are AUC_multi {bauc:.3f} and R@1 {bl:.3f}.',
                'The CI is over the pooled synthetic views (AUC_multi has no per-query decomposition). Five original datasets only: the pooled legacy protocol was not run on Pitts30k.', ci_cols=(5,))

    # ---------------------------------------------------------------- T7 generators
    print('T7'); rows = []
    AM = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(REPO, 'results', 'apparent_motion.csv'))):
        AM[(r['dataset'], r['magnitude'], r['generator'])].append(float(r['flow_norm']))
    AM = {k: float(np.median(v)) for k, v in AM.items()}
    VCDS = ['GardensPoint', 'Corridor', 'SFU'] + ([PITTS] if HAVE_P and (PITTS, 'high', 'viewcrafter') in AM and ranks(sid(PITTS, 'SALAD', 'query', 'synth_only', 'viewcrafter', 'high', 1, 50)) is not None else [])
    for ds in VCDS:
        for mag in ['zero', 'mid', 'high']:
            row = [ds, mag]
            for gen in ['genwarp', 'viewcrafter']:
                D, SV = [], []
                for d in DESCRIPTORS:
                    rk = ranks(sid(ds, d, 'query', 'synth_only', gen, mag, 1, 50))
                    D.append((rk['rank'] == 1).astype(float) - (rk['src'] == 1).astype(float)); SV.append(np.where(rk['src'] == 1, (rk['rank'] == 1).astype(float), np.nan))
                D, SV = np.stack(D, 1), np.stack(SV, 1)
                fl = (AM.get((ds, mag, gen), 0.0) - AM.get((ds, 'zero', gen), 0.0)) if mag != 'zero' else None   # net of the zero-pose floor
                row += [f'{D.mean():+.3f}', ci_s(boot(D, lambda x: x.mean(), groups=rk['grp'] if ds == PITTS else None)), f'{np.nanmean(SV):.3f}', f'{100 * fl:.2f} %' if fl else '–',
                        f'{D.mean() / (100 * fl):+.3f}' if fl else '–']
            if mag != 'zero':
                g = AM[(ds, mag, 'genwarp')] - AM[(ds, 'zero', 'genwarp')]; v = AM[(ds, mag, 'viewcrafter')] - AM[(ds, 'zero', 'viewcrafter')]
                row.append(f'matched (VC/GW {v / g:.2f})' if 0.75 <= v / g <= 1.25 else f'not displacement-matched (VC/GW {v / g:.2f})')
            else:
                row.append('–')
            rows.append(row)
    hdr = ['dataset', 'magnitude', 'GenWarp ΔR@1', 'CI', 'GenWarp survival', 'GenWarp net motion', 'GenWarp ΔR@1/motion',
           'ViewCrafter ΔR@1', 'CI ', 'ViewCrafter survival', 'ViewCrafter net motion', 'ViewCrafter ΔR@1/motion', 'displacement']
    write_table('T7_generators', hdr, rows,
                'GenWarp vs ViewCrafter on the same 50 sources per dataset (query side, seed 1), descriptor mean over 9 descriptors: paired ΔR@1 and survival, the apparent motion source → view net of re-rendering (median Farneback flow / image diagonal at the magnitude minus the same at zero pose; zero-pose floors GenWarp ' + f"{100 * min(AM[(x, 'zero', 'genwarp')] for x in VCDS):.2f}–{100 * max(AM[(x, 'zero', 'genwarp')] for x in VCDS):.2f} %, ViewCrafter {100 * min(AM[(x, 'zero', 'viewcrafter')] for x in VCDS):.2f}–{100 * max(AM[(x, 'zero', 'viewcrafter')] for x in VCDS):.2f} %" + ') and ΔR@1 per 1 % of diagonal of net motion.',
                'displacement = matched when ViewCrafter\'s net motion is within ±25 % of GenWarp\'s (two-sided).' + CLUSTER_NOTE, ci_cols=(3, 8))

    # ---------------------------------------------------------------- T8 experimental factors
    print('T8')
    man = list(csv.DictReader(open(os.path.join(REPO, 'manifests', 'generated.csv'))))
    rows = []
    for gen in ['genwarp', 'warp_only', 'homography', 'viewcrafter']:
        M = [r for r in man if r['generator'] == gen]
        sides = sorted({r['side'] for r in M}); mags = [m for m in MAG4 if m in {r['magnitude'] for r in M}]
        seeds = sorted({r['synth_seed'] for r in M}); dss = [d for d in DS6 if d in {r['dataset'] for r in M}]
        ns = sorted({int(k[5]) for k in L if k[3] == gen and k[5]}, key=int)
        descs = sorted({k[1] for k in L if k[3] == gen}, key=DESCRIPTORS.index)
        rows.append([gen, ' / '.join(sides), ' / '.join(mags), ' / '.join(map(str, ns)), ' / '.join(seeds), f'{len(dss)} ({", ".join(dss)})', f'{len(descs)}', f'{len(M):,}'])
    write_table('T8_experimental_factors', ['generator', 'sides', 'magnitudes', 'n evaluated', 'seeds', 'datasets', 'descriptors', 'views generated'], rows,
                'Experimental factors. GenWarp, the depth-warp-only and the homography baselines share sources and poses; ViewCrafter covers a subset (query side, seed 1, n = 50).',
                'n = 10 and 50 are prefixes of the n = 100 sets (nested selection). Pitts30k: query side only, 1,000 sources per seed (n = 1000; 12,000 views per generator), ViewCrafter on its first 50 seed-1 sources; the other five datasets have 100 sources per seed, side and magnitude. The 9 descriptors are HDC-DELF, AlexNet, NetVLAD, PatchNetVLAD, CosPlace, EigenPlaces, SAD, MixVPR, SALAD.')

    # ---------------------------------------------------------------- T9 GT validation
    print('T9'); rows = []
    # manual audit (audit/ratings.csv + KEY.csv via scripts/19_audit.py): per cell % of views BOTH raters called same_place
    try:
        spec = importlib.util.spec_from_file_location('aud', os.path.join(REPO, 'scripts', '19_audit.py'))
        aud = importlib.util.module_from_spec(spec); spec.loader.exec_module(aud); arows = aud.load()
    except (AssertionError, FileNotFoundError, KeyError):
        arows = []
    pending = not arows
    if pending:
        kappa_note = 'Manual audit: 200 sheets prepared (audit/), ratings pending; % same_place per stratum and Cohen\'s κ will be filled from audit/ratings.csv.'
        audit_cell = lambda ds, mag: 'pending'
    else:
        k3, po = aud.kappa([r['r1'] for r in arows], [r['r2'] for r in arows]); n_dis = sum(not r['agree'] for r in arows)
        n_unadj = sum(r['adj'] == '' for r in arows)
        nn = sum(r['both_not_same'] for r in arows); lo, hi = aud.wilson(nn, len(arows))
        na = sum(r['adj_not_same'] for r in arows); loa, hia = aud.wilson(na, len(arows))
        hi_rows = [r for r in arows if r['magnitude'] == 'high']; nh = sum(r['adj_not_same'] for r in hi_rows); loh, hih = aud.wilson(nh, len(hi_rows))
        wrong = [r for r in arows if r['flag'] == 'disagree']; ws = sum(r['adj_same'] for r in wrong); lw, hw_ = aud.wilson(ws, len(wrong))
        rw = aud.reweighted_noise(arows)
        adj_txt = (f'{n_dis} disagreements, both ESSEX3IN1 low, ' + ('adjudicated' if n_unadj == 0 else f'{n_unadj} not yet adjudicated and counted as not same_place'))
        kappa_note = (f'Manual audit: {len(arows)} query-side GenWarp views (13–14 per cell), two raters, Cohen\'s κ = {k3:.3f} (3-class) and raw agreement {po:.3f} on the raw ratings ({adj_txt}); '
                      f'the cell value is the % of views whose adjudicated label (the agreed label, or the adjudicated one where the raters differed) is same_place as the inherited reference [n]. '
                      f'Raw label-noise bound: both raters rated {nn} / {len(arows)} views not same_place ({100 * nn / len(arows):.1f} %, 95 % Wilson {100 * lo:.1f}–{100 * hi:.1f} %); '
                      f'adjudicated {na} / {len(arows)} ({100 * na / len(arows):.1f} %, {100 * loa:.1f}–{100 * hia:.1f} %), high magnitude {nh} / {len(hi_rows)} ({100 * nh / len(hi_rows):.1f} %, {100 * loh:.1f}–{100 * hih:.1f} %). '
                      f'Among the {len(wrong)} audited views the descriptor consensus got wrong, {ws} ({100 * ws / len(wrong):.1f} %, {100 * lw:.1f}–{100 * hw_:.1f} %) were still the same place. '
                      f'Reweighting the consensus-wrong ({100 * rw["rate_wrong"]:.1f} %, {rw["k_wrong"]} / {rw["n_wrong"]}) and consensus-right ({100 * rw["rate_right"]:.1f} %, {rw["k_right"]} / {rw["n_right"]}) strata by their population shares '
                      f'({100 * rw["p_wrong"]:.1f} % / {100 * (1 - rw["p_wrong"]):.1f} % of the {rw["n_pop"]:,} query-side views) gives a whole-population not-same_place estimate of {100 * rw["est"]:.1f} %; this is an estimate under the sampling design, not a measured bound.')
        def audit_cell(ds, mag):
            sel = [r for r in arows if r['dataset'] == ds and r['magnitude'] == mag]
            return f"{100 * sum(r['adj_same'] for r in sel) / len(sel):.1f} [{len(sel)}]" if sel else 'n/a'
    gb = open(os.path.join(REPO, 'results', 'gt_bound.md')).read()
    bound = {}
    for ln in gb.split('\n'):
        if ln.startswith('| ') and not ln.startswith('| dataset') and '---' not in ln:
            c = [x.strip() for x in ln.strip().strip('|').split('|')]
            if len(c) >= 10 and c[1] in MAG4:
                bound[(c[0], c[1])] = (c[3], c[4], c[7], c[9])   # max ele, max r, median translation, median exact
    agree = list(csv.DictReader(open(os.path.join(REPO, 'results', 'gt_agreement.csv'))))
    for ds in DATASETS:
        for mag in MAGNITUDES:
            q = [a for a in agree if a['dataset'] == ds and a['magnitude'] == mag and a['side'] == 'query']
            rr = [a for a in agree if a['dataset'] == ds and a['magnitude'] == mag and a['side'] == 'ref']
            b = bound.get((ds, mag), ('', '', '', ''))
            rows.append([ds, mag, b[0], b[1], b[2], b[3],
                         f"{np.mean([int(a['consensus_synth']) for a in q]):.3f}", f"{np.mean([int(a['consensus_source']) for a in q]):.3f}",
                         f"{np.mean([int(a['consensus_synth']) for a in rr]):.3f}", f"{np.mean([int(a['consensus_source']) for a in rr]):.3f}", audit_cell(ds, mag)])
    pitts_note = ''
    pa_path = os.path.join(REPO, 'results', 'gt_agreement_pitts.csv')
    if HAVE_P and os.path.exists(pa_path):
        prat, paud_note = [], f' The {40} Pitts30k audit sheets are prepared and not yet rated.'
        if os.path.exists(os.path.join(REPO, 'audit', 'ratings_pitts.csv')):
            sp2 = importlib.util.spec_from_file_location('paud', os.path.join(REPO, 'scripts', '32_pitts_audit_score.py'))
            paud = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(paud); prat = paud.load()
            kt, po = paud.kappa_text(prat); bn = sum(r['both_not_same'] for r in prat); lo_, hi_ = paud.wilson(bn, len(prat))
            paud_note = (f' The Pitts30k audit is a separate audit with a different question and is not pooled with the five-dataset audit: its {len(prat)} sheets '
                         f'(source | synthetic) ask whether the view shows the same place as its SOURCE, whereas the five-dataset audit asked whether the view shows the same '
                         f'place as the inherited REFERENCE. Pitts30k cells = % of views both raters rated same_place [n]; raw agreement {po:.3f}, Cohen\'s κ {kt}; '
                         f'both raters rated {bn} / {len(prat)} views not same_place (95 % Wilson {100 * lo_:.1f}–{100 * hi_:.1f} %, i.e. an upper bound of {100 * hi_:.1f} %, not zero).')

        def pitts_audit_cell(mag, n_key):
            sel = [r for r in prat if r['magnitude'] == mag]
            return f"{100 * sum(r['both_same'] for r in sel) / len(sel):.1f} [{len(sel)}] (source question)" if sel else f'pending [{n_key}]'
        pa = list(csv.DictReader(open(pa_path))); pkey = [k for k in csv.DictReader(open(os.path.join(REPO, 'audit', 'KEY.csv'))) if k['dataset'] == PITTS]
        for mag in MAGNITUDES:
            q = [a for a in pa if a['magnitude'] == mag]; b = bound.get((PITTS, mag), ('', '', '', ''))
            rows.append([PITTS, mag, b[0], b[1], b[2], b[3], f"{np.mean([int(a['consensus_synth']) for a in q]):.3f}", f"{np.mean([int(a['consensus_source']) for a in q]):.3f}",
                         '–', '–', pitts_audit_cell(mag, sum(k['magnitude'] == mag for k in pkey))])
        pitts_note = (f' Pitts30k: query side only, {len(pa) // 3:,} views per magnitude, positives = database images within 25 m (UTM), so the camera displacement '
                      f'(at most {max(float(l.split("|")[9]) for l in gb.split(chr(10)) if l.startswith("| Pitts30k")):.2f} ZoeDepth metres) can be set directly against the 25 m radius; PatchNetVLAD there = NetVLAD top-100 + local re-ranking; '
                      f'the audit column is explained below.' + paud_note)
    write_table('T9_gt_validation', ['dataset', 'magnitude', 'max ele', 'max r [m]', 'median translation [m]', 'median eye displacement [m]',
                                     'A_synth query', 'A_source query', 'A_synth ref', 'A_source ref', 'audit % same_place (adjudicated) [n]'], rows,
                'GT validation for the inherited labels: geometric bound of the synthetic camera motion (ZoeDepth metres), descriptor-consensus agreement of the synthetic view (A_synth) and its source (A_source) with the inherited soft GT (≥ 2 of PatchNetVLAD, EigenPlaces, SALAD; 300 views per cell), and the manual audit.',
                kappa_note + pitts_note)
    print('   audit:', 'pending' if pending else 'rated')

    # ---------------------------------------------------------------- T10 cross-dataset summary
    print('T10'); rows = []
    for d in DESCRIPTORS:
        row = [d]
        for mag in MAG4:
            rel, per_ds_views, ranks_ds = [], [], []
            for ds in DS6:
                b = base[(ds, d)]; nq = str(NQ(ds))
                # average rank of d among descriptors (1 = best synth_only R@1), mean over seeds
                rk_s = []
                for s in SEEDS:
                    v = {dd: L[(ds, dd, 'query', 'genwarp', mag, nq, str(s), 'synth_only', 'R@1')] for dd in DESCRIPTORS}
                    order = sorted(DESCRIPTORS, key=lambda dd: -v[dd]); rk_s.append(order.index(d) + 1)
                ranks_ds.append(np.mean(rk_s))
                rks = [ranks(sid(ds, d, 'query', 'synth_only', 'genwarp', mag, s, NQ(ds))) for s in SEEDS]
                pooled = np.concatenate([(r['rank'] == 1).astype(float) for r in rks])
                members = None
                if ds == PITTS:      # cluster bootstrap over panorama positions
                    g = np.concatenate([r['grp'] for r in rks]); o = np.argsort(g, kind='stable'); u, st = np.unique(g[o], return_index=True); members = np.split(o, st[1:])
                rel.append((pooled.mean() - b) / b); per_ds_views.append((pooled, b, members))
            # bootstrap: resample views (Pitts30k: panorama positions) within each dataset, recompute mean relative change
            def stat(_=None):
                out = []
                for p, b, members in per_ds_views:
                    idx = RNG.integers(0, len(p), len(p)) if members is None else np.concatenate([members[c] for c in RNG_P.integers(0, len(members), len(members))])
                    out.append((p[idx].mean() - b) / b)
                return np.mean(out)
            bs = np.array([stat() for _ in range(B)])
            row += [f'{np.mean(rel):+.3f}', f'[{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]', f'{np.mean(ranks_ds):.1f}']
        rows.append(row)
    hdr = ['descriptor']
    for mag in MAG4:
        hdr += [f'rel. ΔR@1 {mag}', f'CI {mag}', f'avg rank {mag}']
    write_table('T10_cross_dataset', hdr, rows,
                f'Cross-dataset summary (query side, GenWarp, n = 100; Pitts30k n = 1000): mean over the {len(DS6)} datasets of the relative change in R@1, (synth_only R@1 − baseline R@1) / baseline R@1, and the descriptor\'s average rank (1 = highest synth_only R@1) across datasets, per magnitude. No AUC values are averaged.' if HAVE_P else
                'Cross-dataset summary (query side, GenWarp, n = 100): mean over the 5 datasets of the relative change in R@1, (synth_only R@1 − baseline R@1) / baseline R@1, and the descriptor\'s average rank (1 = highest synth_only R@1) across datasets, per magnitude. No AUC values are averaged.',
                ('Each dataset has equal weight. PatchNetVLAD\'s Pitts30k baseline is the R@1 of the 3,000 selected sources (top-100 re-rank).' + CLUSTER_NOTE) if HAVE_P else '', ci_cols=tuple(i for i in range(len(hdr)) if hdr[i].startswith('CI')))
    print('done ->', TAB)


if __name__ == '__main__':
    main()
