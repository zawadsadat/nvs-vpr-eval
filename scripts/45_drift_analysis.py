#!/usr/bin/env python
"""A4 / C1 (2026-11-23): drift analysis on cached features -> results/drift_analysis.md, tables/drift_per_source.csv.gz.

  python scripts/45_drift_analysis.py --datasets SFU ... [--conditions genwarp vae_roundtrip resize_only]   per-dataset cache
  python scripts/45_drift_analysis.py --aggregate
One row per dataset, seed, source, descriptor (PatchNetVLAD excluded: its global descriptor is NetVLAD's) and condition at the
identity pose: d_self = distance source -> its own view (cosine; SAD: mean absolute difference), d_gap = distance source ->
nearest reference OUTSIDE the dataset's soft set (as in 07_invariance.py, unchanged by the convention), source_correct /
view_correct = rank 1 in the rank files (convention hard_ignore_soft; queries without a hard positive are excluded).
Cell (dataset x descriptor) drift ratio = mean d_self / mean d_gap over the sources of all seeds; paired dR@1 = mean view_correct -
mean source_correct over the same sources.
"""
import argparse
import csv
import gzip
import importlib.util
import os
import pickle
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DATASETS_ALL, DESCRIPTORS, datasets, features, gen_n
from nvsvpr.datasets import GT_CONVENTION
from nvsvpr.synth import manifest as man

spec = importlib.util.spec_from_file_location('inv', os.path.join(REPO, 'scripts', '07_invariance.py'))
inv = importlib.util.module_from_spec(spec); spec.loader.exec_module(inv)
DESCS = [d for d in DESCRIPTORS if d != 'PatchNetVLAD']; SEEDS = [1, 2, 3]
CACHE = os.path.join(REPO, 'results', 'cache_ivc'); RANKS = os.path.join(REPO, 'results', 'ranks')


def ranks(ds, d, gen, s):
    p = os.path.join(RANKS, f'{ds}__{d}__query__synth_only__{gen}__zero__s{s}__n{gen_n(gen, ds)}.csv')
    return {r['source_stem']: (int(r['source_rank']) == 1, int(r['rank']) == 1) for r in csv.DictReader(open(p)) if r['rank'] != '' and r['source_rank'] != ''}


def gaps(ds, d, sp, Fq, Fr, qs):
    G = np.asarray(sp.GTsoft_file, bool); out = {}
    if d == 'SAD':
        for q in qs:
            dd = inv.dist_to_set(d, Fq[q], Fr); dd[G[:, q]] = np.inf; out[q] = float(dd.min())
    else:
        Rn = Fr / np.linalg.norm(Fr, axis=1, keepdims=True); qs = sorted(qs)
        for i in range(0, len(qs), 512):
            b = qs[i:i + 512]; Qn = Fq[b] / np.linalg.norm(Fq[b], axis=1, keepdims=True)
            Dm = 1.0 - Rn @ Qn.T; Dm[G[:, b]] = np.inf; out.update(zip(b, Dm.min(0).tolist()))
    return out


def compute(ds, conditions):
    sp = datasets.load(ds); qidx = sp.query_stem_to_index; rows = []
    for d in DESCS:
        Fq, Fr = features.load_cached(ds, d, 'real_query'), features.load_cached(ds, d, 'real_ref')
        src = {s: [qidx[r.source_stem] for r in man.load_rows(ds, 'query', 'zero', s, gen_n('genwarp', ds), 'genwarp')] for s in SEEDS}
        gp = gaps(ds, d, sp, Fq, Fr, set(q for s in SEEDS for q in src[s]))
        for gen in conditions:
            for s in SEEDS:
                rws = man.load_rows(ds, 'query', 'zero', s, gen_n(gen, ds), gen); Fs = features.load_cached(ds, d, features.synth_set_id(gen, 'query', 'zero', s, ds))
                if Fs is None:
                    print('missing features', ds, d, gen, s); continue
                qi = np.array([qidx[r.source_stem] for r in rws]); dself = inv.dist_rows(d, Fq[qi], Fs); rk = ranks(ds, d, gen, s)
                for r, q, ds_ in zip(rws, qi, dself):
                    if r.source_stem in rk:
                        sc, vc = rk[r.source_stem]
                        rows.append((ds, s, r.source_stem, d, gen, float(ds_), gp[int(q)], int(sc), int(vc)))
        print(f'{ds} {d}: done', flush=True)
    os.makedirs(CACHE, exist_ok=True)
    pickle.dump(rows, open(os.path.join(CACHE, f'45_{ds}_{"-".join(conditions)}.pkl'), 'wb'))
    print(f'{ds}: {len(rows)} rows for {conditions}', flush=True)


def aggregate():
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    import pandas as pd
    rows = []
    for f in sorted(os.listdir(CACHE)):
        if f.startswith('45_') and f.endswith('.pkl'):
            rows += pickle.load(open(os.path.join(CACHE, f), 'rb'))
    df = pd.DataFrame(rows, columns=['dataset', 'seed', 'source_stem', 'descriptor', 'condition', 'd_self', 'd_gap', 'source_correct', 'view_correct'])
    df = df.drop_duplicates(['dataset', 'seed', 'source_stem', 'descriptor', 'condition'])
    with gzip.open(os.path.join(REPO, 'tables', 'drift_per_source.csv.gz'), 'wt') as fh:
        df.to_csv(fh, index=False, float_format='%.6f')
    md = lambda h, r: '| ' + ' | '.join(h) + ' |\n|' + '---|' * len(h) + '\n' + '\n'.join('| ' + ' | '.join(str(c) for c in x) + ' |' for x in r) + '\n'
    S = ['# Drift analysis (A4 / C1, 2026-11-23)\n',
         f'Convention {GT_CONVENTION}. Cached features only. d_self = distance between a source and its own view at the identity pose; '
         'd_gap = distance between the source and the nearest reference outside its soft positive set (cosine distance; SAD: mean absolute '
         'difference). PatchNetVLAD excluded (its global descriptor is NetVLAD\'s). Sources without a hard positive are excluded. Per-source '
         'rows: tables/drift_per_source.csv.gz.\n']
    g = df[df.condition == 'genwarp']
    cell = g.groupby(['dataset', 'descriptor']).agg(d_self=('d_self', 'mean'), d_gap=('d_gap', 'mean'), src=('source_correct', 'mean'), view=('view_correct', 'mean'), n=('d_self', 'size')).reset_index()
    cell['ratio'] = cell.d_self / cell.d_gap; cell['dR1'] = cell.view - cell.src
    S.append(f'## a. Cells (GenWarp at the identity pose): {len(cell)} dataset × descriptor cells, {len(g):,} source rows\n')
    S.append(md(['dataset', 'descriptor', 'sources', 'mean d_self', 'mean d_gap', 'drift ratio', 'paired ΔR@1'],
                [[r.dataset, r.descriptor, r.n, f'{r.d_self:.4f}', f'{r.d_gap:.4f}', f'{r.ratio:.3f}', f'{r.dR1:+.3f}'] for r in cell.itertuples()]))
    S.append('## b. Spearman ρ between the cell drift ratio and the paired ΔR@1\n')
    rho, p = spearmanr(cell.ratio, cell.dR1); S.append(f'All {len(cell)} cells: ρ = {rho:.3f} (p = {p:.2g}).\n')
    rows_ = []
    for d in DESCS:
        c = cell[cell.descriptor == d]; r_, p_ = spearmanr(c.ratio, c.dR1); rows_.append([f'within {d} (across {len(c)} datasets)', f'{r_:.3f}', f'{p_:.2g}'])
    for ds in DATASETS_ALL:
        c = cell[cell.dataset == ds]; r_, p_ = spearmanr(c.ratio, c.dR1); rows_.append([f'within {ds} (across {len(c)} descriptors)', f'{r_:.3f}', f'{p_:.2g}'])
    S.append(md(['subset', 'ρ', 'p'], rows_))
    w_d = [float(x[1]) for x in rows_[:len(DESCS)]]; w_s = [float(x[1]) for x in rows_[len(DESCS):]]
    S.append(f'Median within-descriptor ρ {np.median(w_d):.3f} (range {min(w_d):.3f} to {max(w_d):.3f}); median within-dataset ρ {np.median(w_s):.3f} '
             f'(range {min(w_s):.3f} to {max(w_s):.3f}). With six points per descriptor, |ρ| must reach 0.886 for p < 0.05.\n')
    S.append('## c. Mixed-effects model on the cells\n')
    from statsmodels.regression.mixed_linear_model import MixedLM
    cell['one'] = 1
    mdl = MixedLM.from_formula('dR1 ~ ratio', groups='one', vc_formula={'dataset': '0 + C(dataset)', 'descriptor': '0 + C(descriptor)'}, data=cell)
    fit = mdl.fit(reml=True, method='lbfgs')
    b = fit.params['ratio']; lo, hi = fit.conf_int().loc['ratio']; pv = fit.pvalues['ratio']
    S.append(f'paired ΔR@1 ~ drift ratio, crossed random intercepts for dataset and descriptor (statsmodels MixedLM, REML, {len(cell)} cells): '
             f'**coefficient {b:+.4f} per unit of drift ratio, 95 % CI [{lo:+.4f}, {hi:+.4f}], p = {pv:.2g}**. Intercept {fit.params["Intercept"]:+.4f}; '
             f'variance components: dataset {fit.vcomp[0]:.5f}, descriptor {fit.vcomp[1]:.5f}, residual {fit.scale:.5f}. Converged: {fit.converged}.\n')
    S.append('## d. Per source: does the source\'s own d_self / d_gap predict that its view is not recognised?\n')
    S.append('Sources recognised at rank 1 only; label = view not at rank 1; score = d_self / d_gap of that source and descriptor. AUROC 0.5 = no information.\n')
    gg = g[g.source_correct == 1].copy(); gg['score'] = gg.d_self / gg.d_gap; gg['fail'] = 1 - gg.view_correct
    auc = lambda x: roc_auc_score(x.fail, x.score) if x.fail.nunique() == 2 else np.nan
    rows_ = [[r.dataset, r.descriptor, int(r.n), int(r.f), f'{r.auc:.3f}' if np.isfinite(r.auc) else 'n/a'] for r in
             gg.groupby(['dataset', 'descriptor']).apply(lambda x: pd.Series(dict(n=len(x), f=x.fail.sum(), auc=auc(x)))).reset_index().itertuples()]
    S.append(md(['dataset', 'descriptor', 'sources', 'views not recognised', 'AUROC'], rows_))
    pooled = [[f'within {ds} (pooled over descriptors)', len(x), int(x.fail.sum()), f'{auc(x):.3f}'] for ds, x in gg.groupby('dataset')] + \
             [[f'within {d} (pooled over datasets)', len(x), int(x.fail.sum()), f'{auc(x):.3f}'] for d, x in gg.groupby('descriptor')] + \
             [['all', len(gg), int(gg.fail.sum()), f'{auc(gg):.3f}']]
    S.append(md(['pool', 'source-descriptor pairs', 'not recognised', 'AUROC'], pooled))
    S.append('2 × 2 per dataset (pooled over descriptors): d_self > d_gap against view not recognised.\n')
    rows_ = []
    for ds, x in gg.groupby('dataset'):
        a_ = ((x.score > 1) & (x.fail == 1)).sum(); b_ = ((x.score > 1) & (x.fail == 0)).sum(); c_ = ((x.score <= 1) & (x.fail == 1)).sum(); d_ = ((x.score <= 1) & (x.fail == 0)).sum()
        rows_.append([ds, a_, b_, c_, d_, f'{a_ / max(1, a_ + b_):.3f}', f'{c_ / max(1, c_ + d_):.3f}'])
    S.append(md(['dataset', 'd_self > d_gap & not recognised', 'd_self > d_gap & recognised', 'd_self ≤ d_gap & not recognised', 'd_self ≤ d_gap & recognised',
                 'P(not recognised | d_self > d_gap)', 'P(not recognised | d_self ≤ d_gap)'], rows_))
    other = df[df.condition != 'genwarp']
    if len(other):
        S.append('## C1. Identity-pose controls: cell drift ratio and paired ΔR@1 next to GenWarp\n')
        c2 = df.groupby(['dataset', 'descriptor', 'condition']).agg(ds_=('d_self', 'mean'), dg=('d_gap', 'mean'), s=('source_correct', 'mean'), v=('view_correct', 'mean')).reset_index()
        c2['ratio'] = c2.ds_ / c2.dg; c2['dR1'] = c2.v - c2.s
        piv = c2.pivot_table(index=['dataset', 'descriptor'], columns='condition', values=['ratio', 'dR1'])
        conds = [c for c in ('resize_only', 'vae_roundtrip', 'genwarp') if c in c2.condition.unique()]
        rows_ = [[ds, d] + [f'{piv.loc[(ds, d), ("ratio", c)]:.3f} / {piv.loc[(ds, d), ("dR1", c)]:+.3f}' for c in conds] for ds, d in piv.index]
        S.append(md(['dataset', 'descriptor'] + [f'{c}: drift ratio / paired ΔR@1' for c in conds], rows_))
        rows_ = [[c, f'{c2[c2.condition == c].ratio.median():.3f}', f'{c2[c2.condition == c].ratio.min():.3f}–{c2[c2.condition == c].ratio.max():.3f}'] for c in conds]
        S.append(md(['condition', 'median cell drift ratio', 'range'], rows_))
        if 'vae_roundtrip' in conds:
            x = c2.pivot_table(index=['dataset', 'descriptor'], columns='condition', values='ratio')
            r_, p_ = spearmanr(x['vae_roundtrip'], x['genwarp']); S.append(f'Spearman ρ between the VAE round-trip and the GenWarp drift ratio over cells: {r_:.3f} (p = {p_:.2g}).\n')
    open(os.path.join(REPO, 'results', 'drift_analysis.md'), 'w').write('\n'.join(S)); print('\n'.join(S)[:3000])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=[]); ap.add_argument('--conditions', nargs='+', default=['genwarp'])
    ap.add_argument('--aggregate', action='store_true'); a = ap.parse_args()
    for ds in a.datasets:
        compute(ds, a.conditions)
    if a.aggregate:
        aggregate()


if __name__ == '__main__':
    main()
