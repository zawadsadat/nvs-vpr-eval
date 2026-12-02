#!/usr/bin/env python
"""Summarise results/runs.csv + results/ranks/ into results/summary_main.md.

All synthetic numbers are mean ± SD over synth seeds 1–3 (three decimals). Latest row per key wins.
Tables: Q1 (synth_only R@1 per magnitude, n=100; n=10/50 appendix), Q2 (R@5, AUC_single appendix),
Q3 (ΔR@1 vs baseline), Q4 (paired survival / rescue), Q5 (legacy mixed-set AUC_multi and R@1 vs n),
R1 (ref side ΔR@1), mask_fraction per dataset × magnitude,
and the three sanity checks of Task 4 (2026-11-08).
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DATASETS, DESCRIPTORS, MAGNITUDES

RUNS = os.path.join(REPO, 'results', 'runs.csv')
RANKS = os.path.join(REPO, 'results', 'ranks')
OUT = os.path.join(REPO, 'results', 'summary_main.md')
SEEDS = [1, 2, 3]
NS = [10, 50, 100]
GEN = 'genwarp'


def load_runs():
    latest = {}
    with open(RUNS, newline='') as f:
        for r in csv.DictReader(f):
            key = (r['dataset'], r['descriptor'], r['side'], r['generator'], r['magnitude'],
                   r['N'], r['synth_seed'], r['subset'], r['metric'])
            latest[key] = float(r['value'])
    return latest


def val(latest, ds, desc, subset, metric, side='', mag='', n='', seed=''):
    gen = GEN if subset != 'real_only' else ''
    return latest.get((ds, desc, side, gen, mag, str(n), str(seed), subset, metric))


def seeds_vals(latest, ds, desc, subset, metric, side, mag, n):
    v = [val(latest, ds, desc, subset, metric, side, mag, n, s) for s in SEEDS]
    v = [x for x in v if x is not None]
    return np.array(v, float)


def fmt(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 'n/a'
    if v.size == 1:
        return f'{v[0]:.3f}'
    return f'{v.mean():.3f} ± {v.std(ddof=1):.3f}'


def md_table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out) + '\n'


def read_ranks(spec_id):
    p = os.path.join(RANKS, f'{spec_id}.csv')
    if not os.path.exists(p):
        return None
    with open(p, newline='') as f:
        return [r for r in csv.DictReader(f) if r['rank'] != '']      # empty rank = query excluded under the gt_convention


def spec_id(ds, desc, side, subset, mag, seed, n):
    return f'{ds}__{desc}__{side}__{subset}__{GEN}__{mag}__s{seed}__n{n}'


def mask_fraction_table():
    mf = defaultdict(list)
    with open(os.path.join(REPO, 'manifests', 'generated.csv'), newline='') as f:
        for r in csv.DictReader(f):
            if r['generator'] == GEN and r['mask_fraction']:
                mf[(r['dataset'], r['magnitude'])].append(float(r['mask_fraction']))
    return {k: float(np.mean(v)) for k, v in mf.items()}


def main():
    L = load_runs()
    base = {(ds, d, m): val(L, ds, d, 'real_only', m) for ds in DATASETS for d in DESCRIPTORS
            for m in ('R@1', 'R@5', 'R@10', 'AUC_single', 'AUC_multi')}
    mf = mask_fraction_table()
    S = []  # markdown sections
    S.append('# Main results summary (GenWarp, seeds 1–3)\n\nValues are mean ± SD over synth seeds 1–3 '
             '(SD with ddof=1). R@K use GTsoft as the positive set. "baseline" = real_only.\n')

    # ---------------- mask fraction
    S.append('## Mean mask_fraction per dataset × magnitude (read Q3 / R1 against this)\n')
    S.append(md_table(['dataset'] + MAGNITUDES, [[ds] + [f'{mf.get((ds, m), float("nan")):.3f}' for m in MAGNITUDES] for ds in DATASETS]))

    # ---------------- Q1
    S.append('## Q1. Query side, synth_only R@1 (N synthetic queries vs real database), n = 100\n')
    for mag in MAGNITUDES:
        S.append(f'### magnitude = {mag}\n')
        S.append(md_table(['dataset'] + DESCRIPTORS,
                          [[ds] + [fmt(seeds_vals(L, ds, d, 'synth_only', 'R@1', 'query', mag, 100)) for d in DESCRIPTORS] for ds in DATASETS]))
    S.append('Baseline (real_only) R@1 for reference:\n')
    S.append(md_table(['dataset'] + DESCRIPTORS, [[ds] + [f'{base[(ds, d, "R@1")]:.3f}' for d in DESCRIPTORS] for ds in DATASETS]))

    # ---------------- Q3
    S.append('## Q3. ΔR@1 = synth_only R@1 − baseline R@1 (query side, n = 100)\n')
    for mag in MAGNITUDES:
        S.append(f'### magnitude = {mag}\n')
        rows = []
        for ds in DATASETS:
            row = [ds]
            for d in DESCRIPTORS:
                v = seeds_vals(L, ds, d, 'synth_only', 'R@1', 'query', mag, 100)
                row.append(fmt(v - base[(ds, d, 'R@1')]) if v.size else 'n/a')
            rows.append(row)
        S.append(md_table(['dataset'] + DESCRIPTORS, rows))

    # ---------------- Q4 paired survival / rescue
    S.append('## Q4. Paired source vs synthetic (query side, synth_only, n = 100)\n\n'
             'survival = P(synthetic query R@1 correct | its real source R@1 correct); '
             'rescue = P(synthetic correct | source wrong). "correct" = rank of best GTsoft positive == 1. '
             f'Per dataset × magnitude, averaged over the {len(DESCRIPTORS)} descriptors (mean ± SD over seeds of the descriptor average).\n')
    q4 = {}       # (ds, mag, desc, seed) -> (surv, resc, n_src_ok, n_src_bad)
    for ds in DATASETS:
        for mag in MAGNITUDES:
            for d in DESCRIPTORS:
                for s in SEEDS:
                    rk = read_ranks(spec_id(ds, d, 'query', 'synth_only', mag, s, 100))
                    if rk is None:
                        continue
                    sr = np.array([int(r['source_rank']) if r['source_rank'] else -1 for r in rk])
                    rr = np.array([int(r['rank']) if r['rank'] else -1 for r in rk])
                    ok = (sr > 0) & (rr > 0)
                    src_ok, src_bad = ok & (sr == 1), ok & (sr > 1)
                    surv = (rr[src_ok] == 1).mean() if src_ok.any() else np.nan
                    resc = (rr[src_bad] == 1).mean() if src_bad.any() else np.nan
                    q4[(ds, mag, d, s)] = (surv, resc, int(src_ok.sum()), int(src_bad.sum()))
    rows, foot = [], []
    for ds in DATASETS:
        for mag in MAGNITUDES:
            surv_s, resc_s, n_ok, n_bad = [], [], 0, 0
            for s in SEEDS:
                sv = [q4[(ds, mag, d, s)][0] for d in DESCRIPTORS if (ds, mag, d, s) in q4]
                rv = [q4[(ds, mag, d, s)][1] for d in DESCRIPTORS if (ds, mag, d, s) in q4]
                if sv:
                    surv_s.append(np.nanmean(sv)); resc_s.append(np.nanmean(rv))
                n_ok += sum(q4[(ds, mag, d, s)][2] for d in DESCRIPTORS if (ds, mag, d, s) in q4)
                n_bad += sum(q4[(ds, mag, d, s)][3] for d in DESCRIPTORS if (ds, mag, d, s) in q4)
            rows.append([ds, mag, fmt(surv_s), fmt(resc_s), f'{mf.get((ds, mag), float("nan")):.3f}'])
            foot.append(f'{ds}/{mag}: {n_ok} source-correct, {n_bad} source-wrong query events (summed over {len(DESCRIPTORS)} descriptors × 3 seeds)')
    S.append(md_table(['dataset', 'magnitude', 'survival', 'rescue', 'mask_fraction'], rows))
    S.append('Counts: ' + '; '.join(foot) + '\n')
    S.append('### Q4 appendix: per descriptor (dataset × magnitude rows; survival / rescue)\n')
    hdr = ['dataset', 'magnitude'] + [f'{d} surv' for d in DESCRIPTORS] + [f'{d} resc' for d in DESCRIPTORS]
    rows = []
    for ds in DATASETS:
        for mag in MAGNITUDES:
            sv = [fmt([q4[(ds, mag, d, s)][0] for s in SEEDS if (ds, mag, d, s) in q4]) for d in DESCRIPTORS]
            rv = [fmt([q4[(ds, mag, d, s)][1] for s in SEEDS if (ds, mag, d, s) in q4]) for d in DESCRIPTORS]
            rows.append([ds, mag] + sv + rv)
    S.append(md_table(hdr, rows))

    # ---------------- Q5 legacy mixed
    S.append('## Q5. Legacy protocol: mixed query set (real + n synthetic), averaged over datasets, per descriptor\n\n'
             'The old Table IV protocol. Each cell: mean over 5 datasets of the seed-mean, ± SD over seeds of the dataset-average.\n')
    for metric in ('AUC_multi', 'R@1'):
        S.append(f'### {metric}, mixed set\n')
        hdr = ['descriptor', 'baseline'] + [f'{mag} n={n}' for mag in MAGNITUDES for n in NS]
        rows = []
        for d in DESCRIPTORS:
            row = [d, f'{np.mean([base[(ds, d, metric)] for ds in DATASETS]):.3f}']
            for mag in MAGNITUDES:
                for n in NS:
                    per_seed = []
                    for s in SEEDS:
                        v = [val(L, ds, d, 'mixed', metric, 'query', mag, n, s) for ds in DATASETS]
                        v = [x for x in v if x is not None]
                        if len(v) == len(DATASETS):
                            per_seed.append(np.mean(v))
                    row.append(fmt(per_seed))
            rows.append(row)
        S.append(md_table(hdr, rows))

    # ---------------- R1 reference side
    S.append('## R1. Reference side: real-query R@1 with real_db + n synthetic refs, minus baseline R@1\n')
    for mag in MAGNITUDES:
        S.append(f'### magnitude = {mag}\n')
        hdr = ['dataset', 'descriptor'] + [f'n={n}' for n in NS]
        rows = []
        for ds in DATASETS:
            for d in DESCRIPTORS:
                row = [ds, d]
                for n in NS:
                    v = seeds_vals(L, ds, d, 'mixed', 'R@1', 'ref', mag, n)
                    row.append(fmt(v - base[(ds, d, 'R@1')]) if v.size else 'n/a')
                rows.append(row)
        S.append(md_table(hdr, rows))

    # ---------------- Task 4 sanity checks
    S.append('## Sanity checks (Task 4)\n')
    # (a) flatness of synth_only R@1 across n
    diffs, exceed, total = [], [], 0
    for ds in DATASETS:
        for d in DESCRIPTORS:
            for mag in MAGNITUDES:
                v10, v100 = seeds_vals(L, ds, d, 'synth_only', 'R@1', 'query', mag, 10), seeds_vals(L, ds, d, 'synth_only', 'R@1', 'query', mag, 100)
                v50 = seeds_vals(L, ds, d, 'synth_only', 'R@1', 'query', mag, 50)
                if v10.size < 2 or v100.size < 2:
                    continue
                total += 1
                dd = abs(v10.mean() - v100.mean()); sd = v100.std(ddof=1)
                diffs.append((dd, sd, ds, d, mag, v10.mean(), v50.mean() if v50.size else np.nan, v100.mean()))
                if dd > sd:
                    exceed.append((dd, sd, ds, d, mag))
    diffs.sort(reverse=True)
    S.append('### (a) Is synth_only R@1 flat across n = 10 / 50 / 100? (nested selection; n=10 is a 10-query subsample)\n')
    if diffs:
        S.append(f'{total} (dataset, descriptor, magnitude) cells. Max |R@1(n=10) − R@1(n=100)| = {diffs[0][0]:.3f} '
                 f'({diffs[0][2]} / {diffs[0][3]} / {diffs[0][4]}: n=10 {diffs[0][5]:.3f}, n=50 {diffs[0][6]:.3f}, n=100 {diffs[0][7]:.3f}; seed SD at n=100 {diffs[0][1]:.3f}). '
                 f'Median |diff| = {np.median([x[0] for x in diffs]):.3f}. Cells where |diff| exceeds the n=100 seed SD: {len(exceed)} of {total}. '
                 'Note: with 10 queries one query is 0.1 in R@1, so n=10 is expected to scatter more than the seed SD at n=100.\n')
        S.append(md_table(['|diff|', 'seed SD (n=100)', 'dataset', 'descriptor', 'magnitude', 'R@1 n=10', 'n=50', 'n=100'],
                          [[f'{x[0]:.3f}', f'{x[1]:.3f}', x[2], x[3], x[4], f'{x[5]:.3f}', f'{x[6]:.3f}', f'{x[7]:.3f}'] for x in diffs[:10]]))
    # (b) legacy mixed AUC_multi vs n per magnitude (averaged over datasets and descriptors) vs synth_only R@1
    S.append(f'### (b) Legacy mixed-set AUC_multi vs n (mean over 5 datasets × {len(DESCRIPTORS)} descriptors × 3 seeds) against synth_only R@1\n')
    hdr = ['magnitude', 'baseline AUC_multi'] + [f'mixed AUC_multi n={n}' for n in NS] + [f'synth_only R@1 n={n}' for n in NS]
    rows = []
    for mag in MAGNITUDES:
        row = [mag, f'{np.mean([base[(ds, d, "AUC_multi")] for ds in DATASETS for d in DESCRIPTORS]):.3f}']
        for subset, metric, side in (('mixed', 'AUC_multi', 'query'), ('synth_only', 'R@1', 'query')):
            for n in NS:
                v = [val(L, ds, d, subset, metric, side, mag, n, s) for ds in DATASETS for d in DESCRIPTORS for s in SEEDS]
                v = [x for x in v if x is not None]
                row.append(f'{np.mean(v):.3f}' if v else 'n/a')
        rows.append(row)
    S.append(md_table(hdr, rows))
    # (c) Spearman between ΔR@1 (mean over descriptors and seeds) and mask_fraction across 15 dataset × magnitude points
    pts = []
    for ds in DATASETS:
        for mag in MAGNITUDES:
            dl = []
            for d in DESCRIPTORS:
                v = seeds_vals(L, ds, d, 'synth_only', 'R@1', 'query', mag, 100)
                if v.size:
                    dl.append(v.mean() - base[(ds, d, 'R@1')])
            if dl and (ds, mag) in mf:
                pts.append((mf[(ds, mag)], float(np.mean(dl)), ds, mag))
    S.append('### (c) Spearman correlation between ΔR@1 (query synth_only, n=100, mean over descriptors and seeds) and mask_fraction\n')
    if len(pts) >= 3:
        from scipy.stats import spearmanr
        rho, pval = spearmanr([p[0] for p in pts], [p[1] for p in pts])
        S.append(f'{len(pts)} dataset × magnitude points: Spearman ρ = {rho:.3f} (p = {pval:.3g}).\n')
        S.append(md_table(['dataset', 'magnitude', 'mask_fraction', 'mean ΔR@1'],
                          [[p[2], p[3], f'{p[0]:.3f}', f'{p[1]:+.3f}'] for p in sorted(pts)]))

    # ---------------- appendix Q1 n=10/50, Q2
    S.append('## Appendix A. Q1 at n = 10 and n = 50 (synth_only R@1)\n')
    for n in (10, 50):
        for mag in MAGNITUDES:
            S.append(f'### n = {n}, magnitude = {mag}\n')
            S.append(md_table(['dataset'] + DESCRIPTORS,
                              [[ds] + [fmt(seeds_vals(L, ds, d, 'synth_only', 'R@1', 'query', mag, n)) for d in DESCRIPTORS] for ds in DATASETS]))
    S.append('## Appendix B. Q2: synth_only R@5 and AUC_single, n = 100\n')
    for metric in ('R@5', 'AUC_single'):
        for mag in MAGNITUDES:
            S.append(f'### {metric}, magnitude = {mag} (baseline in parentheses)\n')
            S.append(md_table(['dataset'] + DESCRIPTORS,
                              [[ds] + [f'{fmt(seeds_vals(L, ds, d, "synth_only", metric, "query", mag, 100))} ({base[(ds, d, metric)]:.3f})' for d in DESCRIPTORS] for ds in DATASETS]))

    with open(OUT, 'w') as f:
        f.write('\n'.join(S))
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
