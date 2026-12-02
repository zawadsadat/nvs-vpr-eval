#!/usr/bin/env python
"""A5 / C2 / C3 (2026-11-23): descriptor groups and paired bootstrap CIs from the cached rank files (convention of the
tree, default hard_ignore_soft). Groups: all nine descriptors, and the recent four (CosPlace, EigenPlaces, MixVPR, SALAD).

  python scripts/46_groups_ci.py --part existing --datasets GardensPoint ...   per-dataset caches (results/cache_ivc/)
  python scripts/46_groups_ci.py --part controls --datasets SFU                 (after the control conditions are evaluated)
  python scripts/46_groups_ci.py --aggregate                                    -> tables/*_groups.csv, results/ci_groups.md,
                                                                                   results/controls_compare.md, results/identity_share.md
Paired dR@1 of a view = 1[view at rank 1] - 1[its source at rank 1]; a cell = the mean over the sources of all seeds of the
group mean over descriptors. SD = over the three per-seed means. 95 % CI = percentile bootstrap, B = 2000: sources are
resampled with replacement within dataset and seed (Pitts30k: whole panorama positions), the SAME resamples for every condition
of a dataset (saved in results/bootstrap/<dataset>.npz), so differences between conditions on identical sources and ratios
(C3) use paired resamples. Queries excluded by the convention (no hard positive) are absent from the rank files and skipped.
"""
import argparse
import csv
import os
import pickle
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DATASETS, DATASETS_ALL, DESCRIPTORS, gen_n
from nvsvpr.datasets import GT_CONVENTION

RANKS = os.path.join(REPO, 'results', 'ranks'); CACHE = os.path.join(REPO, 'results', 'cache_ivc'); BOOT = os.path.join(REPO, 'results', 'bootstrap')
GROUPS = {'all nine': list(DESCRIPTORS), 'recent four': ['CosPlace', 'EigenPlaces', 'MixVPR', 'SALAD']}
SEEDS = [1, 2, 3]; B = 2000; MAGS = ['low', 'mid', 'high']
EXISTING = [('zero', 'genwarp', 'zero')] + [(g, g, m) for g in ('homography', 'warp_only', 'genwarp') for m in MAGS]
CONTROLS = [('resize_only', 'resize_only', 'zero'), ('vae_roundtrip', 'vae_roundtrip', 'zero'), ('warp_only', 'warp_only', 'zero')] + \
    [(g, g, m) for g in ('homography_512', 'homography_512_inpaint', 'warp_inpaint') for m in MAGS] + [('homography_512_crop', 'homography_512_crop', 'high')]
DIFFS = [('genwarp − homography_512', 'genwarp', 'homography_512'), ('genwarp − homography_512_inpaint', 'genwarp', 'homography_512_inpaint'),
         ('genwarp − warp_inpaint', 'genwarp', 'warp_inpaint'), ('warp_inpaint − warp_only', 'warp_inpaint', 'warp_only'),
         ('homography_512_inpaint − homography_512', 'homography_512_inpaint', 'homography_512')]
ID_DIFFS = [('resize_only − source', 'resize_only', None), ('vae_roundtrip − resize_only', 'vae_roundtrip', 'resize_only'),
            ('genwarp − vae_roundtrip', 'zero', 'vae_roundtrip')]


def read_rank(ds, d, gen, mag, s):
    p = os.path.join(RANKS, f'{ds}__{d}__query__synth_only__{gen}__{mag}__s{s}__n{gen_n(gen, ds)}.csv')
    if not os.path.exists(p):
        return None
    out = {}
    for r in csv.DictReader(open(p, newline='')):
        if r['rank'] != '' and r['source_rank'] != '':
            out[r['source_stem']] = (int(r['rank']) == 1, int(r['source_rank']) == 1)
    return out


def cluster_of(ds, stem):
    if ds != 'Pitts30k':
        return stem
    f = stem.split('@'); return (f[1], f[2])


def boot_indices(ds, stems_by_seed):
    """cluster ids per seed and B x n_clusters resample matrices (saved once, reused by every condition and part)."""
    os.makedirs(BOOT, exist_ok=True); p = os.path.join(BOOT, f'{ds}.npz')
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        if all(list(z[f'stems_s{s}']) == stems_by_seed[s] for s in SEEDS):
            return {s: (z[f'cl_s{s}'], z[f'idx_s{s}']) for s in SEEDS}
    rng = np.random.default_rng(20261123 + DATASETS_ALL.index(ds)); res, save = {}, {}
    for s in SEEDS:
        keys = [cluster_of(ds, x) for x in stems_by_seed[s]]; u = {k: i for i, k in enumerate(dict.fromkeys(keys))}
        cl = np.array([u[k] for k in keys]); idx = rng.integers(0, len(u), size=(B, len(u))).astype(np.int32)
        res[s] = (cl, idx); save.update({f'stems_s{s}': np.array(stems_by_seed[s], dtype=object), f'cl_s{s}': cl, f'idx_s{s}': idx})
    np.savez(p, **save)
    return res


def cell_stats(vals_by_seed, bidx):
    """vals_by_seed[s]: per-source values (aligned with the seed's stems). -> mean, sd over seeds, boot vector (B,)."""
    num = np.zeros(B); den = np.zeros(B); tot, n, per_seed = 0.0, 0, []
    for s in SEEDS:
        v = vals_by_seed[s]; cl, idx = bidx[s]
        cs = np.bincount(cl, weights=v, minlength=idx.shape[1]); cc = np.bincount(cl, minlength=idx.shape[1]).astype(float)
        num += cs[idx].sum(1); den += cc[idx].sum(1); tot += v.sum(); n += len(v); per_seed.append(v.mean())
    return tot / n, float(np.std(per_seed, ddof=1)), num / den


def ci(bv):
    return float(np.percentile(bv, 2.5)), float(np.percentile(bv, 97.5))


def load_dataset(ds, conditions):
    """per condition: {s: (stems, view_ok (n, 9), src_ok (n, 9))} with NaN where a descriptor's file is missing."""
    ref = {s: read_rank(ds, 'SALAD', 'genwarp', 'zero', s) for s in SEEDS}
    stems = {s: sorted(ref[s]) for s in SEEDS}
    data = {}
    for name, gen, mag in conditions:
        per = {}
        for s in SEEDS:
            V = np.full((len(stems[s]), len(DESCRIPTORS)), np.nan); Sr = V.copy()
            for j, d in enumerate(DESCRIPTORS):
                rk = read_rank(ds, d, gen, mag, s)
                if rk is None:
                    continue
                for i, st in enumerate(stems[s]):
                    if st in rk:
                        V[i, j], Sr[i, j] = rk[st]
            per[s] = (V, Sr)
        data[(name, mag)] = per
    return stems, data


def group_vec(V, Sr, group, what):
    cols = [DESCRIPTORS.index(d) for d in GROUPS[group]]
    v, s_ = V[:, cols], Sr[:, cols]
    if what == 'paired':
        return np.nanmean(v - s_, 1)
    if what == 'view':
        return np.nanmean(v, 1)
    if what == 'source':
        return np.nanmean(s_, 1)
    raise ValueError(what)


def compute(ds, part):
    conds = EXISTING if part == 'existing' else EXISTING + CONTROLS
    stems, data = load_dataset(ds, conds); bidx = boot_indices(ds, stems)
    out = dict(dataset=ds, part=part, n_sources={s: len(stems[s]) for s in SEEDS}, cells={}, diffs={}, per_desc={}, ratio={}, missing=[])
    for (name, mag), per in data.items():
        if all(np.isnan(per[s][0]).all() for s in SEEDS):
            out['missing'].append((name, mag)); continue
        for g in GROUPS:
            for what in ('paired', 'view', 'source'):
                m, sd, bv = cell_stats({s: group_vec(*per[s], g, what) for s in SEEDS}, bidx)
                out['cells'][(name, mag, g, what)] = (m, sd, *ci(bv))
                if what == 'paired':
                    out.setdefault('boot', {})[(name, mag, g)] = bv
            # survival P(view correct | source correct), pooled over descriptor-source pairs of the group
            cols = [DESCRIPTORS.index(d) for d in GROUPS[g]]
            okv = {s: np.where(per[s][1][:, cols] == 1, per[s][0][:, cols], np.nan) for s in SEEDS}
            num = {s: np.nansum(okv[s], 1) for s in SEEDS}; den = {s: np.sum(~np.isnan(okv[s]), 1).astype(float) for s in SEEDS}
            nb = np.zeros(B); db = np.zeros(B)
            for s in SEEDS:
                cl, idx = bidx[s]; nb += np.bincount(cl, weights=num[s], minlength=idx.shape[1])[idx].sum(1); db += np.bincount(cl, weights=den[s], minlength=idx.shape[1])[idx].sum(1)
            out['cells'][(name, mag, g, 'survival')] = (sum(num[s].sum() for s in SEEDS) / sum(den[s].sum() for s in SEEDS),
                                                        float(np.std([num[s].sum() / den[s].sum() for s in SEEDS], ddof=1)), *ci(nb / db))
    bt = out['boot']
    for g in GROUPS:          # C3 identity share: genwarp paired dR@1 at zero / at high, same resamples
        if ('zero', 'zero', g) in bt and ('genwarp', 'high', g) in bt:
            num_, den_ = bt[('zero', 'zero', g)], bt[('genwarp', 'high', g)]
            mz, mh = out['cells'][('zero', 'zero', g, 'paired')][0], out['cells'][('genwarp', 'high', g, 'paired')][0]
            dlo, dhi = ci(den_)
            out['ratio'][g] = dict(zero=mz, high=mh, high_ci=(dlo, dhi), ratio=mz / mh if mh else np.nan,
                                   ratio_ci=ci(num_ / den_) if not (dlo <= 0 <= dhi) else None, denominator_ci_includes_zero=bool(dlo <= 0 <= dhi))
    if part == 'controls':
        for g in GROUPS:
            for lab, a, b in DIFFS:
                for mag in MAGS:
                    if (a, mag, g) in bt and (b, mag, g) in bt:
                        va = {s: group_vec(*data[(a, mag)][s], g, 'view') for s in SEEDS}; vb = {s: group_vec(*data[(b, mag)][s], g, 'view') for s in SEEDS}
                        m, sd, bv = cell_stats({s: va[s] - vb[s] for s in SEEDS}, bidx); out['diffs'][(lab, mag, g)] = (m, sd, *ci(bv))
            for lab, a, b in ID_DIFFS:
                va = {s: group_vec(*data[(a, 'zero')][s], g, 'paired') for s in SEEDS}
                vb = {s: (group_vec(*data[(b, 'zero')][s], g, 'paired') if b else np.zeros_like(va[s])) for s in SEEDS}
                if (a, 'zero', g) in bt and (b is None or (b, 'zero', g) in bt):
                    m, sd, bv = cell_stats({s: va[s] - vb[s] for s in SEEDS}, bidx); out['diffs'][(lab, 'zero', g)] = (m, sd, *ci(bv))
        # per-descriptor genwarp minus homography at high
        for d in DESCRIPTORS:
            j = DESCRIPTORS.index(d)
            for b in ('homography_512', 'homography_512_inpaint', 'homography'):
                if ('genwarp', 'high') in data and (b, 'high') in data:
                    v = {s: data[('genwarp', 'high')][s][0][:, j] - data[(b, 'high')][s][0][:, j] for s in SEEDS}
                    if all(np.isfinite(v[s]).all() for s in SEEDS):
                        m, sd, bv = cell_stats(v, bidx); out['per_desc'][(d, b)] = (m, sd, *ci(bv))
    out.pop('boot', None)
    os.makedirs(CACHE, exist_ok=True)
    pickle.dump(out, open(os.path.join(CACHE, f'46_{part}_{ds}.pkl'), 'wb'))
    print(f'{ds} {part}: {len(out["cells"])} cells, {len(out["diffs"])} differences, missing {out["missing"]}', flush=True)


def ref_side(ds):
    """A5b: reference side, real queries, n = 100: per query mean over seeds of 1[rank1 with synthetic refs] - 1[rank1 baseline];
    group mean over descriptors; 95 % bootstrap CI over queries (B = 2000)."""
    res = {}
    rng = np.random.default_rng(777 + DATASETS.index(ds))
    for mag in MAGS:
        M = {}
        for d in DESCRIPTORS:
            bp = os.path.join(RANKS, f'{ds}__{d}__real_only.csv')
            base = {r['query_index']: int(r['rank']) == 1 for r in csv.DictReader(open(bp)) if r['rank'] != ''}
            acc = []
            for s in SEEDS:
                rp = os.path.join(RANKS, f'{ds}__{d}__ref__mixed__genwarp__{mag}__s{s}__n100.csv')
                rk = {r['query_index']: int(r['rank']) == 1 for r in csv.DictReader(open(rp)) if r['rank'] != ''}
                acc.append({q: float(rk[q]) - float(base[q]) for q in base if q in rk})
            qs = sorted(set.intersection(*[set(a) for a in acc]), key=int)
            M[d] = (qs, np.mean([[a[q] for q in qs] for a in acc], 0))
        qs = M[DESCRIPTORS[0]][0]
        for g, ds_ in GROUPS.items():
            X = np.mean([M[d][1] for d in ds_], 0); idx = rng.integers(0, len(X), size=(B, len(X)))
            bv = X[idx].mean(1); res[(mag, g)] = (float(X.mean()), *ci(bv), len(X))
    pickle.dump(res, open(os.path.join(CACHE, f'46_ref_{ds}.pkl'), 'wb')); print(f'{ds} reference side done', flush=True)


def baseline_groups(ds):
    """A5c: baseline R@1 per group with a CI over queries (Pitts30k: panorama positions; PatchNetVLAD has no full-query baseline there)."""
    res = {}; rng = np.random.default_rng(999 + DATASETS_ALL.index(ds)); cols = {}
    for d in DESCRIPTORS:
        p = os.path.join(RANKS, f'{ds}__{d}__real_only.csv')
        if os.path.exists(p):
            cols[d] = {r['source_stem']: int(r['rank']) == 1 for r in csv.DictReader(open(p)) if r['rank'] != ''}
    for g, dl in GROUPS.items():
        use = [d for d in dl if d in cols]; qs = sorted(set.intersection(*[set(cols[d]) for d in use]))
        X = np.array([np.mean([cols[d][q] for d in use]) for q in qs])
        keys = [cluster_of(ds, q) for q in qs]; u = {k: i for i, k in enumerate(dict.fromkeys(keys))}; cl = np.array([u[k] for k in keys])
        cs = np.bincount(cl, weights=X); cc = np.bincount(cl).astype(float); idx = rng.integers(0, len(u), size=(B, len(u)))
        res[g] = (float(X.mean()), *ci(cs[idx].sum(1) / cc[idx].sum(1)), len(X), use)
    pickle.dump(res, open(os.path.join(CACHE, f'46_base_{ds}.pkl'), 'wb')); print(f'{ds} baseline groups done', flush=True)


def fmt(t, sign=True):
    m, sd, lo, hi = t[:4]
    f = (lambda x: f'{x:+.3f}') if sign else (lambda x: f'{x:.3f}')
    return f'{f(m)} ± {sd:.3f} [{f(lo)}, {f(hi)}]'


def aggregate():
    L = lambda p: pickle.load(open(os.path.join(CACHE, p), 'rb')) if os.path.exists(os.path.join(CACHE, p)) else None
    md = lambda h, r: '| ' + ' | '.join(h) + ' |\n|' + '---|' * len(h) + '\n' + '\n'.join('| ' + ' | '.join(str(c) for c in x) + ' |' for x in r) + '\n'
    hdr = f'Convention {GT_CONVENTION}. Cells: mean ± SD over the three seeds [95 % paired bootstrap CI, B = {B}, sources resampled within dataset and seed; Pitts30k panorama positions].\n'
    # ---- A5
    S = ['# Descriptor groups and paired bootstrap CIs (A5, 2026-11-23)\n', hdr]
    rows_csv = []
    S.append('## a. Decomposition ladder (T3) by group: paired ΔR@1\n')
    for g in GROUPS:
        rows = []
        for ds in DATASETS_ALL:
            c = L(f'46_controls_{ds}.pkl') or L(f'46_existing_{ds}.pkl')
            if not c:
                continue
            for mag in MAGS:
                cells = [c['cells'].get((n, m_, g, 'paired')) for n, m_ in (('zero', 'zero'), ('homography', mag), ('warp_only', mag), ('genwarp', mag))]
                rows.append([ds, mag] + [fmt(x) if x else 'n/a' for x in cells] + [fmt(c['cells'][('genwarp', mag, g, 'survival')], False)])
                for (n, m_), x in zip((('zero', 'zero'), ('homography', mag), ('warp_only', mag), ('genwarp', mag)), cells):
                    if x:
                        rows_csv.append([g, ds, mag, n, *[f'{v:.4f}' for v in x]])
        S.append(f'### {g}\n'); S.append(md(['dataset', 'magnitude', 'zero (identity) ΔR@1', 'homography ΔR@1', 'depth warp ΔR@1', 'GenWarp ΔR@1', 'GenWarp survival'], rows))
    with open(os.path.join(REPO, 'tables', 'T3_groups.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['group', 'dataset', 'magnitude', 'condition', 'mean_paired_dR1', 'sd_over_seeds', 'ci_lo', 'ci_hi']); w.writerows(rows_csv)
    S.append('## b. Reference side, n = 100: real-query ΔR@1, descriptor-group mean [95 % bootstrap CI over queries]\n')
    rows = []
    for ds in DATASETS:
        r = L(f'46_ref_{ds}.pkl')
        if r:
            rows += [[ds, mag] + [f'{r[(mag, g)][0]:+.4f} [{r[(mag, g)][1]:+.4f}, {r[(mag, g)][2]:+.4f}] ({r[(mag, g)][3]} q)' for g in GROUPS] for mag in MAGS]
    S.append(md(['dataset', 'magnitude'] + list(GROUPS), rows))
    S.append('## c. Baseline R@1, synthetic-query R@1 (T2), survival, label agreement and relative change (T10) by group\n')
    rows = []
    for ds in DATASETS_ALL:
        bse = L(f'46_base_{ds}.pkl'); c = L(f'46_controls_{ds}.pkl') or L(f'46_existing_{ds}.pkl')
        if not (bse and c):
            continue
        for g in GROUPS:
            b0 = bse[g]
            row = [ds, g, f'{b0[0]:.3f} [{b0[1]:.3f}, {b0[2]:.3f}]' + ('' if len(b0[4]) == len(GROUPS[g]) else f' ({len(b0[4])} of {len(GROUPS[g])})')]
            for mag in ['zero'] + MAGS:
                n = 'zero' if mag == 'zero' else 'genwarp'
                v = c['cells'][(n, mag, g, 'view')]; sv = c['cells'][(n, mag, g, 'survival')]; src = c['cells'][(n, mag, g, 'source')]
                row.append(f'{v[0]:.3f} [{v[2]:.3f}, {v[3]:.3f}] / src {src[0]:.3f} / surv {sv[0]:.3f} / rel {(v[0] - src[0]) / src[0]:+.3f}')
            rows.append(row)
    S.append('Per magnitude: synth_only R@1 of the GenWarp views [CI] / R@1 of their sources (= label agreement of view and source with the '
             'inherited positive set, group mean) / survival / relative change (view − source) / source on the same sources (T10-style, paired).\n')
    S.append(md(['dataset', 'group', 'baseline R@1 (all queries)', 'zero', 'low', 'mid', 'high'], rows))
    open(os.path.join(REPO, 'results', 'ci_groups.md'), 'w').write('\n'.join(S))
    S = ['# Identity share (C3, 2026-11-23)\n', hdr, 'share = (GenWarp paired ΔR@1 at the identity pose) / (GenWarp paired ΔR@1 at high), 95 % CI from the same paired resamples. '
         'Where the CI of the denominator includes zero no ratio is given.\n']
    rows = []
    for ds in DATASETS_ALL:
        c = L(f'46_controls_{ds}.pkl') or L(f'46_existing_{ds}.pkl')
        if not c:
            continue
        for g in GROUPS:
            r = c['ratio'].get(g)
            if r:
                rows.append([ds, g, f'{r["zero"]:+.3f}', f'{r["high"]:+.3f} [{r["high_ci"][0]:+.3f}, {r["high_ci"][1]:+.3f}]',
                             'denominator CI includes zero: no ratio' if r['denominator_ci_includes_zero'] else f'{100 * r["ratio"]:.0f} % [{100 * r["ratio_ci"][0]:.0f}, {100 * r["ratio_ci"][1]:.0f} %]'])
    S.append(md(['dataset', 'group', 'paired ΔR@1 at identity', 'paired ΔR@1 at high [CI]', 'identity share [95 % CI]'], rows))
    open(os.path.join(REPO, 'results', 'identity_share.md'), 'w').write('\n'.join(S))
    # ---- C2 / C3
    if not any(L(f'46_controls_{ds}.pkl') for ds in DATASETS_ALL):
        print('controls not yet available'); return
    S = ['# Control conditions (C2, 2026-11-23)\n', hdr]
    order = [('resize_only', 'zero'), ('vae_roundtrip', 'zero'), ('warp_only', 'zero'), ('zero', 'zero')] + [(n, m) for m in MAGS for n in
             ('homography', 'homography_512', 'homography_512_inpaint', 'homography_512_crop', 'warp_only', 'warp_inpaint', 'genwarp')]
    lab = {'zero': 'genwarp (identity)'}
    rows_csv = []
    for g in GROUPS:
        rows = []
        for ds in DATASETS_ALL:
            c = L(f'46_controls_{ds}.pkl')
            if not c:
                continue
            for n, m in order:
                x = c['cells'].get((n, m, g, 'paired'))
                if x:
                    rows.append([ds, m, lab.get(n, n) + (' (identity)' if n == 'warp_only' and m == 'zero' else ''), fmt(x), fmt(c['cells'][(n, m, g, 'survival')], False)]); rows_csv.append([g, ds, m, lab.get(n, n) + (' (identity)' if n == 'warp_only' and m == 'zero' else ''), *[f'{v:.4f}' for v in x]])
        S.append(f'## Paired ΔR@1 of every condition, {g}\n'); S.append(md(['dataset', 'magnitude', 'condition', 'paired ΔR@1', 'survival'], rows))
    with open(os.path.join(REPO, 'tables', 'controls_groups.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['group', 'dataset', 'magnitude', 'condition', 'mean_paired_dR1', 'sd_over_seeds', 'ci_lo', 'ci_hi']); w.writerows(rows_csv)
    rows_csv = []
    for g in GROUPS:
        rows = []
        for ds in DATASETS_ALL:
            c = L(f'46_controls_{ds}.pkl')
            if not c:
                continue
            for (l, m, gg), x in sorted(c['diffs'].items(), key=lambda t: (['zero'] + MAGS).index(t[0][1])):
                if gg == g:
                    rows.append([ds, m, l, fmt(x)]); rows_csv.append([g, ds, m, l, *[f'{v:.4f}' for v in x]])
        S.append(f'## Differences on identical sources, {g} (view R@1 of A − view R@1 of B; identity rows: paired ΔR@1 differences)\n')
        S.append(md(['dataset', 'magnitude', 'difference', 'mean ± SD [95 % CI]'], rows))
    with open(os.path.join(REPO, 'tables', 'controls_differences.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['group', 'dataset', 'magnitude', 'difference', 'mean', 'sd_over_seeds', 'ci_lo', 'ci_hi']); w.writerows(rows_csv)
    S.append('## Per descriptor, high magnitude: GenWarp − homography (view R@1 on identical sources) [95 % CI]\n')
    rows = []
    for ds in DATASETS_ALL:
        c = L(f'46_controls_{ds}.pkl')
        if c:
            for d in DESCRIPTORS:
                rows.append([ds, d] + [fmt(c['per_desc'][(d, b)]) if (d, b) in c['per_desc'] else 'n/a' for b in ('homography', 'homography_512', 'homography_512_inpaint')])
    S.append(md(['dataset', 'descriptor', 'GenWarp − homography (old, full resolution)', 'GenWarp − homography_512', 'GenWarp − homography_512_inpaint'], rows))
    open(os.path.join(REPO, 'results', 'controls_compare.md'), 'w').write('\n'.join(S))
    print('aggregate written')



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=['existing', 'controls']); ap.add_argument('--datasets', nargs='+', default=[])
    ap.add_argument('--aggregate', action='store_true'); a = ap.parse_args()
    for ds in a.datasets:
        if a.part:
            compute(ds, a.part)
        if a.part == 'existing':
            baseline_groups(ds)
            if ds in DATASETS:
                ref_side(ds)
    if a.aggregate:
        aggregate()


if __name__ == '__main__':
    main()
