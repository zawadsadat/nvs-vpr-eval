#!/usr/bin/env python
"""Re-rendering invariance measured directly from cached features (no retrieval) -> results/invariance.md.

For every dataset x descriptor, query side, seeds pooled:
  d_self = distance between a source and its own synthetic view
  d_gap  = distance between the same source and its nearest NON-GT real reference (closest wrong answer;
           GTsoft == 0 columns of that query)
  ratio  = mean(d_self) / mean(d_gap);  frac = P(d_self > d_gap)
for the conditions zero (genwarp, ele 0, r 0), homography-low, warp_only-low, genwarp-low.
Distance = cosine distance on the cached descriptors (L2-normalised, as in nvsvpr.eval.compose.similarity);
SAD = the tutorial's NaN-aware mean absolute difference (the negative of its similarity); PatchNetVLAD uses its
global (NetVLAD-WPCA512) descriptor, not the local re-ranking score. Also reports Spearman rho between
ratio(zero) and the paired dR@1(zero) (R@1 of the synthetic queries - R@1 of their sources, from
results/ranks/, mean over seeds) across dataset x descriptor cells.

  python scripts/07_invariance.py [--descriptors ...] [--seeds 1 2 3]
"""
import argparse
import csv
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DATASETS, DESCRIPTORS, datasets, features, gen_n

FIVE = list(DATASETS)
PITTS = os.path.exists(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'features', 'Pitts30k', 'SALAD', 'genwarp_query_zero_s3_n1000.npy'))
DS6 = FIVE + (['Pitts30k'] if PITTS else [])   # Pitts30k (query side only, n = 1000 per seed) once its Stage B features exist
from nvsvpr.synth import manifest as man

OUT = os.path.join(REPO, 'results', 'invariance.md')
RANKS = os.path.join(REPO, 'results', 'ranks')
CONDITIONS = [('zero', 'genwarp', 'zero'), ('homography-low', 'homography', 'low'),
              ('warp_only-low', 'warp_only', 'low'), ('genwarp-low', 'genwarp', 'low')]


def dist_rows(desc, A, B):
    """Row-wise distance between A (n, d) and B (n, d)."""
    if desc == 'SAD':
        return np.nanmean(np.abs(A - B), axis=1)
    An = A / np.linalg.norm(A, axis=1, keepdims=True); Bn = B / np.linalg.norm(B, axis=1, keepdims=True)
    return 1.0 - np.sum(An * Bn, axis=1)


def dist_to_set(desc, a, R):
    """Distance from one vector a (d,) to every row of R (m, d)."""
    if desc == 'SAD':
        return np.nanmean(np.abs(R - a[None]), axis=1)
    an = a / np.linalg.norm(a); Rn = R / np.linalg.norm(R, axis=1, keepdims=True)
    return 1.0 - Rn @ an


def paired_delta(ds, desc, gen, mag, seeds):
    out = []
    for s in seeds:
        p = os.path.join(RANKS, f'{ds}__{desc}__query__synth_only__{gen}__{mag}__s{s}__n{gen_n(gen, ds)}.csv')
        if not os.path.exists(p):
            continue
        rk = [r for r in csv.DictReader(open(p, newline='')) if r['rank'] != '']
        sr = np.array([int(r['source_rank']) for r in rk]); rr = np.array([int(r['rank']) if r['rank'] else 10 ** 6 for r in rk])
        out.append((rr == 1).mean() - (sr == 1).mean())
    return float(np.mean(out)) if out else np.nan


def md(header, rows):
    return '| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n' + '\n'.join('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--descriptors', nargs='+', default=list(DESCRIPTORS))
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    a = ap.parse_args()
    res = {}      # (ds, desc, cond) -> dict(d_self, d_gap arrays)
    for ds in DS6:
        split = datasets.load(ds)
        qidx = {s: i for i, s in enumerate(split.query_stems)}
        GTsoft = np.asarray(split.GTsoft_file)       # d_gap = nearest reference OUTSIDE the dataset's soft set, under every gt_convention
        has_pos = np.asarray(split.GTsoft).any(0)    # sources without a positive under the convention are excluded
        assert GTsoft.shape == (len(split.ref_paths), len(split.query_paths)), GTsoft.shape
        for desc in a.descriptors:
            Fq = features.load_cached(ds, desc, 'real_query'); Fr = features.load_cached(ds, desc, 'real_ref')
            if Fq is None and (ds, desc) == ('Pitts30k', 'PatchNetVLAD') and Fr is not None:
                # PatchNetVLAD is extracted only for the selected sources on Pitts30k: global descriptors per seed
                Fq = np.full((len(split.query_paths), Fr.shape[1]), np.nan, np.float32)
                for seed in a.seeds:
                    G = features.load_cached(ds, desc, f'source_query_s{seed}_n{gen_n("genwarp", ds)}')
                    Fq[[qidx[s] for s in man.selection_order(ds, 'query', seed)[:len(G)]]] = G
            if Fq is None or Fr is None:
                print(f'  {ds}/{desc}: real features missing, skipped'); continue
            # nearest wrong reference per real query (independent of the synthetic condition)
            gap_q = {}
            if ds == 'Pitts30k':      # 10,000 references: one matrix product per descriptor instead of a copy per query
                src_all = sorted({qidx[s] for seed in a.seeds for s in man.selection_order(ds, 'query', seed)[:gen_n('genwarp', ds)]})
                if desc == 'SAD':
                    for q in src_all:
                        dd = dist_to_set(desc, Fq[q], Fr); dd[GTsoft[:, q]] = np.inf; gap_q[q] = float(dd.min())
                else:
                    Rn = Fr / np.linalg.norm(Fr, axis=1, keepdims=True); Qn = Fq[src_all] / np.linalg.norm(Fq[src_all], axis=1, keepdims=True)
                    Dm = 1.0 - Rn @ Qn.T; Dm[GTsoft[:, src_all]] = np.inf
                    gap_q = {q: float(v) for q, v in zip(src_all, Dm.min(0))}
            for name, gen, mag in CONDITIONS:
                ds_self, ds_gap, n_seeds = [], [], 0
                for seed in a.seeds:
                    try:
                        rows = man.load_rows(ds, 'query', mag, seed, gen_n(gen, ds), gen)
                    except (FileNotFoundError, ValueError):
                        continue
                    Fs = features.load_cached(ds, desc, features.synth_set_id(gen, 'query', mag, seed, ds))
                    if Fs is None:
                        continue
                    qi = np.array([qidx[r.source_stem] for r in rows]); keep = has_pos[qi]
                    qi, Fs = qi[keep], Fs[keep]
                    ds_self.append(dist_rows(desc, Fq[qi], Fs))
                    g = []
                    for q in qi:
                        if q not in gap_q:
                            neg = np.where(GTsoft[:, q] == 0)[0]
                            gap_q[q] = float(dist_to_set(desc, Fq[q], Fr[neg]).min()) if neg.size else np.nan
                        g.append(gap_q[q])
                    ds_gap.append(np.array(g)); n_seeds += 1
                if n_seeds:
                    res[(ds, desc, name)] = dict(d_self=np.concatenate(ds_self), d_gap=np.concatenate(ds_gap), n_seeds=n_seeds)
            print(f'  {ds}/{desc}: ' + ', '.join(f'{c[0]} n={res[(ds, desc, c[0])]["d_self"].size}' for c in CONDITIONS if (ds, desc, c[0]) in res), flush=True)

    def ratio(k):
        r = res.get(k)
        return np.nan if r is None else float(np.nanmean(r['d_self']) / np.nanmean(r['d_gap']))

    def frac(k):
        r = res.get(k)
        return np.nan if r is None else float(np.nanmean(r['d_self'] > r['d_gap']))

    f3 = lambda x: 'n/a' if not np.isfinite(x) else f'{x:.3f}'
    f2 = lambda x: 'n/a' if not np.isfinite(x) else f'{x:.2f}'
    S = ['# Re-rendering invariance from cached features (query side, seeds pooled, n = 100 per seed; Pitts30k n = 1000 per seed)\n\n'
         'd_self = distance(source, its synthetic view); d_gap = distance(source, nearest non-GT real reference); '
         'ratio = mean d_self / mean d_gap; frac = P(d_self > d_gap). Cosine distance on L2-normalised descriptors '
         '(SAD: NaN-aware mean absolute difference; PatchNetVLAD: global descriptor). ratio >> 1: the perturbation moves the '
         'descriptor further than the gap to the closest wrong place.\n']
    S.append('## ratio = mean d_self / mean d_gap\n')
    rows = [[ds, d] + [f2(ratio((ds, d, c[0]))) for c in CONDITIONS] for ds in DS6 for d in a.descriptors if any((ds, d, c[0]) in res for c in CONDITIONS)]
    S.append(md(['dataset', 'descriptor'] + [c[0] for c in CONDITIONS], rows))
    S.append('## frac = P(d_self > d_gap)\n')
    rows = [[ds, d] + [f3(frac((ds, d, c[0]))) for c in CONDITIONS] for ds in DS6 for d in a.descriptors if any((ds, d, c[0]) in res for c in CONDITIONS)]
    S.append(md(['dataset', 'descriptor'] + [c[0] for c in CONDITIONS], rows))
    S.append('## zero pose: d_self and d_gap (mean ± SD over pooled sources), paired ΔR@1(zero)\n')
    rows = []
    for ds in DS6:
        for d in a.descriptors:
            r = res.get((ds, d, 'zero'))
            if r is None:
                continue
            rows.append([ds, d, r['n_seeds'], r['d_self'].size, f"{np.nanmean(r['d_self']):.4f} ± {np.nanstd(r['d_self']):.4f}",
                         f"{np.nanmean(r['d_gap']):.4f} ± {np.nanstd(r['d_gap']):.4f}", f2(ratio((ds, d, 'zero'))), f3(frac((ds, d, 'zero'))),
                         f3(paired_delta(ds, d, 'genwarp', 'zero', a.seeds))])
    S.append(md(['dataset', 'descriptor', 'seeds', 'n', 'd_self', 'd_gap', 'ratio', 'frac', 'paired ΔR@1 zero'], rows))
    # Spearman between ratio(zero) and paired dR@1(zero)
    from scipy.stats import spearmanr
    legacy = [d for d in a.descriptors if d not in ('MixVPR', 'SALAD')]
    nopnv = [d for d in a.descriptors if d != 'PatchNetVLAD']      # its global descriptor duplicates NetVLAD's
    variants = [('7 original descriptors', legacy, FIVE), ('all descriptors', a.descriptors, FIVE), ('PatchNetVLAD excluded, five datasets', nopnv, FIVE)]
    if PITTS:
        variants += [('all descriptors, six datasets with Pitts30k', a.descriptors, DS6), ('PatchNetVLAD excluded, six datasets with Pitts30k', nopnv, DS6),
                     ('Pitts30k only', a.descriptors, ['Pitts30k'])]
    for label, descs, dss in variants:
        xs, ys = [], []
        for ds in dss:
            for d in descs:
                x = ratio((ds, d, 'zero')); y = paired_delta(ds, d, 'genwarp', 'zero', a.seeds)
                if np.isfinite(x) and np.isfinite(y):
                    xs.append(x); ys.append(y)
        if len(xs) >= 3:
            rho, p = spearmanr(xs, ys)
            S.append(f'Spearman ρ between ratio(zero) and paired ΔR@1(zero) over {len(xs)} dataset × descriptor cells ({label}): '
                     f'**ρ = {rho:.3f}** (p = {p:.2g}).\n')
            print(f'rho ({label}, {len(xs)} cells) = {rho:.3f} p={p:.2g}')
    # same for frac
    xs, ys = [], []
    for ds in DATASETS:
        for d in a.descriptors:
            x = frac((ds, d, 'zero')); y = paired_delta(ds, d, 'genwarp', 'zero', a.seeds)
            if np.isfinite(x) and np.isfinite(y):
                xs.append(x); ys.append(y)
    if len(xs) >= 3:
        rho, p = spearmanr(xs, ys)
        S.append(f'Spearman ρ between frac(zero) and paired ΔR@1(zero) over {len(xs)} cells (all descriptors): ρ = {rho:.3f} (p = {p:.2g}).\n')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as f:
        f.write('\n'.join(S))
    print('wrote', OUT)
    np.save(os.path.join(REPO, 'results', 'invariance_zero_dself.npy'),
            {k: v for k, v in res.items() if k[2] == 'zero'}, allow_pickle=True)


if __name__ == '__main__':
    main()
