#!/usr/bin/env python
"""results/summary_ladder.md (Tasks 1–4, 2026-11-08): zero-pose control, homography and warp_only
baselines next to GenWarp, plus the reference-side hubness ratio.

Ladder (query side, synth_only, n=100): per dataset × descriptor × magnitude, ΔR@1 = synth_only R@1 −
baseline R@1 and paired survival, for zero (genwarp, seed 1) | homography | warp_only | genwarp
(mean ± SD over seeds 1–3). Reference side: ΔR@1 at n=100 for the same four.
Hubness: share of real-query top-1s taken by synthetic refs ÷ synthetic share of the database
(100 / (n_ref + 100)); ≫ 1 = synthetic refs act as attractors, ≈ 1 = proportional.
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DATASETS, DESCRIPTORS, MAGNITUDES, datasets

RUNS = os.path.join(REPO, 'results', 'runs.csv')
RANKS = os.path.join(REPO, 'results', 'ranks')
OUT = os.path.join(REPO, 'results', 'summary_ladder.md')
SEEDS = [1, 2, 3]
LADDER = [('zero', 'genwarp', 'zero'), ('homography', 'homography', None), ('warp_only', 'warp_only', None), ('genwarp', 'genwarp', None)]
DESCS = list(DESCRIPTORS)   # restricted in main() to descriptors with a baseline row


def load_runs():
    L = {}
    with open(RUNS, newline='') as f:
        for r in csv.DictReader(f):
            L[(r['dataset'], r['descriptor'], r['side'], r['generator'], r['magnitude'], r['N'], r['synth_seed'], r['subset'], r['metric'])] = float(r['value'])
    return L


def vals(L, ds, desc, side, gen, mag, subset, metric, n=100, seeds=SEEDS):
    v = [L.get((ds, desc, side, gen, mag, str(n), str(s), subset, metric)) for s in seeds]
    return np.array([x for x in v if x is not None], float)


def fmt(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if v.size == 0:
        return 'n/a'
    return f'{v[0]:.3f}' if v.size == 1 else f'{v.mean():.3f} ± {v.std(ddof=1):.3f}'


def md(header, rows):
    return '| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n' + '\n'.join('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows) + '\n'


def ranks(ds, desc, side, subset, gen, mag, seed, n=100):
    p = os.path.join(RANKS, f'{ds}__{desc}__{side}__{subset}__{gen}__{mag}__s{seed}__n{n}.csv')
    if not os.path.exists(p):
        return None
    with open(p, newline='') as f:
        return [r for r in csv.DictReader(f) if r['rank'] != '']      # empty rank = query excluded under the gt_convention


def survival(ds, desc, gen, mag, seeds):
    out = []
    for s in seeds:
        rk = ranks(ds, desc, 'query', 'synth_only', gen, mag, s)
        if rk is None:
            continue
        sr = np.array([int(r['source_rank']) if r['source_rank'] else -1 for r in rk]); rr = np.array([int(r['rank']) if r['rank'] else -1 for r in rk])
        ok = (sr == 1) & (rr > 0)
        out.append((rr[ok] == 1).mean() if ok.any() else np.nan)
    return np.array(out, float)


def paired_delta(ds, desc, gen, mag, seeds):
    """R@1(synthetic) - R@1(source) on the same n synthetic queries (selection noise cancels)."""
    out = []
    for s in seeds:
        rk = ranks(ds, desc, 'query', 'synth_only', gen, mag, s)
        if rk is None:
            continue
        sr = np.array([int(r['source_rank']) if r['source_rank'] else -1 for r in rk]); rr = np.array([int(r['rank']) if r['rank'] else -1 for r in rk])
        out.append((rr == 1).mean() - (sr == 1).mean())
    return np.array(out, float)


def main():
    L = load_runs()
    global DESCRIPTORS
    DESCRIPTORS = [d for d in DESCS if all((ds, d, '', '', '', '', '', 'real_only', 'R@1') in L for ds in DATASETS)]
    print('descriptors with baseline rows:', DESCRIPTORS)
    base = {(ds, d): L[(ds, d, '', '', '', '', '', 'real_only', 'R@1')] for ds in DATASETS for d in DESCRIPTORS}
    nref = {ds: datasets.load(ds).n_ref for ds in DATASETS}
    S = ['# Ladder summary: zero pose | homography | warp_only | GenWarp (n = 100)\n\n'
         'ΔR@1 = synth_only R@1 − baseline R@1 (query side). survival = P(synthetic R@1 correct | source R@1 correct). '
         'zero = GenWarp re-rendering at the identical camera; all conditions use seeds 1–3 (mean ± SD). '
         'Reference side: real queries vs real_db + 100 synthetic refs, ΔR@1 vs baseline.\n']

    def ladder_cell(ds, d, mag, kind):
        cells = []
        for name, gen, fixed_mag in LADDER:
            m = fixed_mag or mag
            seeds = SEEDS
            if kind == 'dR1':
                v = vals(L, ds, d, 'query', gen, m, 'synth_only', 'R@1', seeds=seeds)
                cells.append(fmt(v - base[(ds, d)]) if v.size else 'n/a')
            elif kind == 'surv':
                cells.append(fmt(survival(ds, d, gen, m, seeds)))
            elif kind == 'pdR1':
                cells.append(fmt(paired_delta(ds, d, gen, m, seeds)))
            else:  # ref side
                v = vals(L, ds, d, 'ref', gen, m, 'mixed', 'R@1', seeds=seeds)
                cells.append(fmt(v - base[(ds, d)]) if v.size else 'n/a')
        return cells

    hdr = ['dataset', 'descriptor', 'magnitude', 'zero', 'homography', 'warp_only', 'genwarp']
    for kind, title in (('dR1', 'Query side ΔR@1 (synth_only R@1 − baseline R@1 over all real queries)'),
                        ('pdR1', 'Query side paired ΔR@1 (R@1 of the n synthetic queries − R@1 of their own sources)'),
                        ('surv', 'Query side survival'), ('ref', 'Reference side ΔR@1')):
        S.append(f'## {title}\n')
        rows = [[ds, d, mag] + ladder_cell(ds, d, mag, kind) for ds in DATASETS for d in DESCRIPTORS for mag in MAGNITUDES]
        S.append(md(hdr, rows))

    # zero-pose pipeline control: identity warps must reproduce the sources
    S.append('## Zero-pose control (seeds 1–3, n = 100): identity warps vs GenWarp re-rendering\n\n'
             'At ele = 0, r = 0 the depth warp and the homography are identity maps (warp_only passes through the 512² resample, '
             'homography is applied at original resolution), so their paired ΔR@1 must be ≈ 0; whatever GenWarp loses here is the '
             'diffusion re-rendering alone. Each descriptor averaged over seeds; mean over descriptors [min, max].\n')
    rows = []
    for gen in ['warp_only', 'homography', 'genwarp']:
        for ds in DATASETS:
            v = np.array([vals(L, ds, d, 'query', gen, 'zero', 'synth_only', 'R@1').mean() for d in DESCRIPTORS]) - np.array([base[(ds, d)] for d in DESCRIPTORS])
            pd_ = np.array([paired_delta(ds, d, gen, 'zero', SEEDS).mean() for d in DESCRIPTORS])
            sv = np.array([survival(ds, d, gen, 'zero', SEEDS).mean() for d in DESCRIPTORS])
            rf = np.array([vals(L, ds, d, 'ref', gen, 'zero', 'mixed', 'R@1').mean() for d in DESCRIPTORS]) - np.array([base[(ds, d)] for d in DESCRIPTORS])
            rows.append([gen, ds, f'{v.mean():+.3f} [{v.min():+.3f}, {v.max():+.3f}]', f'{pd_.mean():+.3f} [{pd_.min():+.3f}, {pd_.max():+.3f}]',
                         f'{sv.mean():.3f} [{sv.min():.3f}, {sv.max():.3f}]', f'{rf.mean():+.3f} [{rf.min():+.3f}, {rf.max():+.3f}]'])
    S.append(md(['generator', 'dataset', 'query ΔR@1 vs baseline', 'query paired ΔR@1', 'survival', 'ref ΔR@1'], rows))

    # zero next to low, compact (Task 1 report)
    S.append('## Zero pose next to low (query side, genwarp): ΔR@1 and survival per dataset × descriptor\n')
    rows = []
    for ds in DATASETS:
        for d in DESCRIPTORS:
            z = vals(L, ds, d, 'query', 'genwarp', 'zero', 'synth_only', 'R@1'); lo = vals(L, ds, d, 'query', 'genwarp', 'low', 'synth_only', 'R@1')
            rows.append([ds, d, f'{base[(ds, d)]:.3f}', fmt(z - base[(ds, d)]) if z.size else 'n/a', fmt(lo - base[(ds, d)]) if lo.size else 'n/a',
                         fmt(paired_delta(ds, d, 'genwarp', 'zero', SEEDS)), fmt(paired_delta(ds, d, 'genwarp', 'low', SEEDS)),
                         fmt(survival(ds, d, 'genwarp', 'zero', SEEDS)), fmt(survival(ds, d, 'genwarp', 'low', SEEDS))])
    S.append(md(['dataset', 'descriptor', 'baseline R@1', 'ΔR@1 zero', 'ΔR@1 low', 'paired ΔR@1 zero', 'paired ΔR@1 low', 'survival zero', 'survival low'], rows))

    # per-dataset one-liners: share of the GenWarp high-magnitude loss present at zero / homography(high) / warp_only(high)
    S.append('## How much of the GenWarp high-magnitude R@1 loss is already present at zero pose / homography / warp_only?\n\n'
             f'Mean ΔR@1 over the {len(DESCRIPTORS)} descriptors (and seeds); share = ΔR@1(condition) / ΔR@1(genwarp, high).\n')
    rows = []
    for ds in DATASETS:
        def mean_delta(gen, mag, seeds):
            v = [vals(L, ds, d, 'query', gen, mag, 'synth_only', 'R@1', seeds=seeds) for d in DESCRIPTORS]
            v = [x.mean() - base[(ds, d)] for x, d in zip(v, DESCRIPTORS) if x.size]
            return np.mean(v) if v else np.nan
        g = mean_delta('genwarp', 'high', SEEDS); z = mean_delta('genwarp', 'zero', SEEDS); h = mean_delta('homography', 'high', SEEDS); w = mean_delta('warp_only', 'high', SEEDS)
        gl = mean_delta('genwarp', 'low', SEEDS)
        share = lambda x: f'{x / g:.0%}' if np.isfinite(x) and np.isfinite(g) and g != 0 else 'n/a'
        rows.append([ds, f'{g:+.3f}', f'{z:+.3f} ({share(z)})', f'{h:+.3f} ({share(h)})', f'{w:+.3f} ({share(w)})', f'{gl:+.3f} ({share(gl)})'])
        S.append(f'- **{ds}**: GenWarp high ΔR@1 {g:+.3f}; already {share(z)} of it at zero pose ({z:+.3f}), {share(h)} with a planar homography at high ({h:+.3f}), '
                 f'{share(w)} with the depth warp alone at high ({w:+.3f}); GenWarp low is {share(gl)} ({gl:+.3f}).\n')
    S.append(md(['dataset', 'genwarp high', 'zero (share)', 'homography high (share)', 'warp_only high (share)', 'genwarp low (share)'], rows))

    # hubness
    S.append('## Hubness on the reference side (genwarp, n = 100)\n\n'
             'ratio = (share of real-query top-1s that are synthetic refs) / (100 / (n_ref + 100)). Mean ± SD over seeds of the descriptor average; '
             'per-descriptor table below.\n')
    hub = {}
    rows = []
    for ds in DATASETS:
        share_db = 100 / (nref[ds] + 100)
        for mag in MAGNITUDES:
            per_seed = []
            for s in SEEDS:
                vs = []
                for d in DESCRIPTORS:
                    rk = ranks(ds, d, 'ref', 'mixed', 'genwarp', mag, s)
                    if rk is None:
                        continue
                    frac = np.mean([int(r['top1_is_synthetic']) for r in rk])
                    hub[(ds, mag, d, s)] = frac / share_db
                    vs.append(frac / share_db)
                if vs:
                    per_seed.append(np.mean(vs))
            rows.append([ds, mag, f'{share_db:.3f}', fmt(per_seed)])
    S.append(md(['dataset', 'magnitude', 'synthetic share of db', 'hubness ratio (mean over descriptors)'], rows))
    S.append('### Hubness ratio per descriptor (mean over seeds)\n')
    rows = []
    for ds in DATASETS:
        for mag in MAGNITUDES:
            rows.append([ds, mag] + [fmt([hub[(ds, mag, d, s)] for s in SEEDS if (ds, mag, d, s) in hub]) for d in DESCRIPTORS])
    S.append(md(['dataset', 'magnitude'] + DESCRIPTORS, rows))
    per_desc = {d: np.mean([hub[k] for k in hub if k[2] == d]) for d in DESCRIPTORS if any(k[2] == d for k in hub)}
    if per_desc:
        hi = max(per_desc, key=per_desc.get); lo = min(per_desc, key=per_desc.get)
        S.append(f'Per-descriptor mean ratio over all datasets × magnitudes × seeds: highest {hi} {per_desc[hi]:.2f}, lowest {lo} {per_desc[lo]:.2f}; '
                 + ', '.join(f'{d} {per_desc[d]:.2f}' for d in DESCRIPTORS if d in per_desc) + '.\n')

    with open(OUT, 'w') as f:
        f.write('\n'.join(S))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
