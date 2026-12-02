#!/usr/bin/env python
"""B3b side-independence check -> marked section in results/invariance.md (+ results/side_independence.csv).

Cached features only (no generation, no retrieval). For the five datasets x 9 descriptors x {zero, low, mid, high},
GenWarp, seeds 1-3 pooled (300 views per cell and side): d_self = distance between a source and its own view
(cosine distance; SAD = mean absolute difference; PatchNetVLAD = its global descriptor, as in 07_invariance.py),
once for the QUERY-side views (source = real query) and once for the REFERENCE-side views (source = real reference).
Reports both side by side, Spearman rho between the two over all cells, and the largest absolute difference.
Run AFTER 07_invariance.py / 15_viewcrafter_compare.py (07 rewrites invariance.md; this script re-adds its section).
"""
import csv
import importlib.util
import os
import sys

import numpy as np
from scipy.stats import spearmanr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DATASETS, DESCRIPTORS, datasets, features
from nvsvpr.synth import manifest as man

spec = importlib.util.spec_from_file_location('inv', os.path.join(REPO, 'scripts', '07_invariance.py'))
inv = importlib.util.module_from_spec(spec); spec.loader.exec_module(inv)
MAGS = ['zero', 'low', 'mid', 'high']; SEEDS = [1, 2, 3]
MARK0, MARK1 = '<!-- side-independence:start -->', '<!-- side-independence:end -->'


def main():
    cell = {}
    for ds in DATASETS:
        sp = datasets.load(ds)
        idx = {'query': {s: i for i, s in enumerate(sp.query_stems)}, 'ref': {s: i for i, s in enumerate(sp.ref_stems)}}
        for d in DESCRIPTORS:
            real = {'query': features.load_cached(ds, d, 'real_query'), 'ref': features.load_cached(ds, d, 'real_ref')}
            for mag in MAGS:
                for side in ('query', 'ref'):
                    v = []
                    for s in SEEDS:
                        rows = man.load_rows(ds, side, mag, s, 100, 'genwarp')
                        F = features.load_cached(ds, d, features.synth_set_id('genwarp', side, mag, s))
                        assert F is not None and len(F) == len(rows) == 100, (ds, d, mag, side, s)
                        src = real[side][[idx[side][r.source_stem] for r in rows]]
                        v.append(inv.dist_rows(d, src, F))
                    v = np.concatenate(v); cell[(ds, d, mag, side)] = (float(np.nanmean(v)), int(v.size))
    recs = []
    for ds in DATASETS:
        for d in DESCRIPTORS:
            for mag in MAGS:
                q, r = cell[(ds, d, mag, 'query')][0], cell[(ds, d, mag, 'ref')][0]
                recs.append(dict(dataset=ds, descriptor=d, magnitude=mag, d_self_query=q, d_self_ref=r, diff=r - q, ratio=r / q if q > 0 else np.nan,
                                 in_rho160=int(d != 'SAD'), in_rho140=int(d not in ('SAD', 'PatchNetVLAD'))))
    with open(os.path.join(REPO, 'results', 'side_independence.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys())); w.writeheader()
        for x in recs:
            w.writerow({k: (f'{v:.5f}' if isinstance(v, float) else v) for k, v in x.items()})
    q = np.array([x['d_self_query'] for x in recs]); r = np.array([x['d_self_ref'] for x in recs])
    rho, p = spearmanr(q, r)
    cos = [x for x in recs if x['descriptor'] != 'SAD']
    rho_c, p_c = spearmanr([x['d_self_query'] for x in cos], [x['d_self_ref'] for x in cos])
    c140 = [x for x in recs if x['descriptor'] not in ('SAD', 'PatchNetVLAD')]
    rho_140, p_140 = spearmanr([x['d_self_query'] for x in c140], [x['d_self_ref'] for x in c140])
    with open(os.path.join(REPO, 'results', 'side_independence_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['cell set', 'n cells', 'spearman_rho', 'p'])
        w.writerow(['all', len(recs), f'{rho:.4f}', f'{p:.2e}']); w.writerow(['excluding SAD', len(cos), f'{rho_c:.4f}', f'{p_c:.2e}'])
        w.writerow(['excluding SAD and PatchNetVLAD', len(c140), f'{rho_140:.4f}', f'{p_140:.2e}'])
    worst = max(cos, key=lambda x: abs(x['diff'])); worst_sad = max((x for x in recs if x['descriptor'] == 'SAD'), key=lambda x: abs(x['diff']))
    rat = np.array([x['ratio'] for x in recs]); wr = max(recs, key=lambda x: abs(np.log(x['ratio'])))
    S = ['## Side independence of d_self (B3b): query-side vs reference-side GenWarp views\n',
         'd_self = mean distance source → own GenWarp view from cached features, seeds 1–3 pooled (300 views per cell and side); query side: '
         'source = real query image, reference side: source = real reference image. Cosine distance; SAD = mean absolute difference (its own unit). '
         'No retrieval is involved.\n',
         f'- Spearman ρ between query-side and reference-side d_self over all {len(recs)} dataset × descriptor × magnitude cells: **ρ = {rho:.3f}** (p = {p:.1e}); '
         f'over the {len(cos)} cosine-distance cells (SAD excluded): ρ = {rho_c:.3f} (p = {p_c:.1e}); '
         f'over the {len(c140)} cells that also exclude PatchNetVLAD (its global descriptor duplicates NetVLAD\'s): **ρ = {rho_140:.3f}** (p = {p_140:.1e}).\n'
         f"- Largest absolute difference (ref − query), cosine-distance cells: **{worst['diff']:+.4f}** ({worst['dataset']} {worst['descriptor']} {worst['magnitude']}: "
         f"query {worst['d_self_query']:.4f}, ref {worst['d_self_ref']:.4f}); SAD (own unit): {worst_sad['diff']:+.4f} ({worst_sad['dataset']} {worst_sad['magnitude']}: "
         f"query {worst_sad['d_self_query']:.4f}, ref {worst_sad['d_self_ref']:.4f}).\n"
         f"- ref / query ratio of d_self: median {np.median(rat):.2f}, range {rat.min():.2f}–{rat.max():.2f} (extreme: {wr['dataset']} {wr['descriptor']} {wr['magnitude']}, {wr['ratio']:.2f}); "
         f"{int((np.abs(rat - 1) <= 0.25).sum())} of {len(recs)} cells within ±25 %.\n"]
    for lab, sub in [('per dataset', DATASETS), ('per magnitude', MAGS)]:
        rows = []
        for k in sub:
            sel = [x for x in recs if k in (x['dataset'], x['magnitude'])]
            rr = np.array([x['ratio'] for x in sel]); rh = spearmanr([x['d_self_query'] for x in sel], [x['d_self_ref'] for x in sel])[0]
            rows.append([k, len(sel), f'{np.median(rr):.2f}', f'{rr.min():.2f}–{rr.max():.2f}', f'{rh:.3f}'])
        S.append(f'### Summary {lab}\n'); S.append(inv.md([lab.split()[1], 'cells', 'median ref / query', 'range', 'Spearman ρ'], rows))
    S.append('### d_self query / reference per dataset × descriptor × magnitude\n')
    rows = []
    for ds in DATASETS:
        for d in DESCRIPTORS:
            rows.append([ds, d] + [f"{cell[(ds, d, m, 'query')][0]:.4f} / {cell[(ds, d, m, 'ref')][0]:.4f}" for m in MAGS])
    S.append(inv.md(['dataset', 'descriptor'] + [f'{m} (query / ref)' for m in MAGS], rows))
    sec = '\n'.join(S); p_md = os.path.join(REPO, 'results', 'invariance.md'); s = open(p_md).read()
    if MARK0 in s and MARK1 in s:
        s = s[:s.index(MARK0)] + MARK0 + '\n' + sec + '\n' + MARK1 + s[s.index(MARK1) + len(MARK1):]
    else:
        s = s.rstrip('\n') + '\n\n' + MARK0 + '\n' + sec + '\n' + MARK1 + '\n'
    open(p_md, 'w').write(s)
    print('\n'.join(S[:8])); print('wrote section to results/invariance.md and results/side_independence.csv')


if __name__ == '__main__':
    main()
