#!/usr/bin/env python
"""Evaluate every spec of a config: compose (S, GT) from cached features, compute metrics, append
rows to results/runs.csv (schema in README.md) and write per-query ranks to results/ranks/<spec_id>.csv.

  python scripts/03_evaluate.py --config configs/baseline.yaml
  python scripts/03_evaluate.py --config configs/main.yaml [--dry-run] [--skip-missing]

Config keys (lists are expanded as a grid):
  datasets, descriptors, subsets (real_only|synth_only|mixed), sides (query|ref), generator,
  magnitudes, synth_seeds, ns
Query-side synthetic specs use subsets; ref-side specs are always subset=mixed (real queries vs
real_db + synthetic refs). real_only ignores side/magnitude/seed/n.
For synth_only query specs the paired source-vs-synthetic ranks are written next to the ranks
(source_rank column) and summarised as paired_* metrics; they need the real_only features.
"""
import argparse
import csv
import itertools
import os
import sys
import time

import numpy as np
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

from nvsvpr.eval import Spec, compose, all_metrics, per_query_rank, paired
from nvsvpr import datasets as _datasets, features as _features
from nvsvpr.synth import manifest as _man

RUNS_COLS = ['dataset', 'descriptor', 'side', 'generator', 'magnitude', 'N', 'synth_seed', 'sel_seed',
             'subset', 'metric', 'value', 'n_queries', 'timestamp']
# NVSVPR_RESULTS: alternative results directory (runs.csv + ranks/) for diagnostic runs, e.g. the Corridor hard-GT tables
RES_DIR = os.environ.get('NVSVPR_RESULTS') or os.path.join(REPO, 'results')
RUNS_PATH = os.path.join(RES_DIR, 'runs.csv')
RANKS_DIR = os.path.join(RES_DIR, 'ranks')


def expand(cfg) -> list:
    specs = []
    gens = cfg.get('generators') or [cfg.get('generator', 'genwarp')]
    for ds, desc in itertools.product(cfg['datasets'], cfg['descriptors']):
        for subset in cfg.get('subsets', ['real_only']):
            if subset == 'real_only':
                if (ds, desc) != ('Pitts30k', 'PatchNetVLAD'):      # no exhaustive PatchNetVLAD on Pitts30k (top-100 re-rank on sources only)
                    specs.append(Spec(ds, desc, 'real_only'))
                continue
            for gen in gens:
                for side in cfg.get('sides', ['query']):
                    if side == 'ref' and subset != 'mixed':
                        continue  # ref side is only defined as mixed db
                    for mag, seed, n in itertools.product(cfg['magnitudes'], cfg['synth_seeds'], cfg['ns']):
                        specs.append(Spec(ds, desc, subset, side, gen, mag, seed, n))
    # de-duplicate while keeping order
    seen, out = set(), []
    for s in specs:
        if s.spec_id not in seen:
            seen.add(s.spec_id); out.append(s)
    return out


def append_runs(rows, path=None):
    path = path or RUNS_PATH
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=RUNS_COLS)
        if new:
            w.writeheader()
        w.writerows(rows)


def write_ranks(spec_id, comp, ranks, source_ranks=None):
    """Per-query rows: rank of best positive, paired source rank (query synth_only), and the top-1
    database match (index, whether it is a synthetic reference, whether it is GTsoft-consistent)."""
    os.makedirs(RANKS_DIR, exist_ok=True)
    top1 = comp.S.argmax(0)
    top1_ok = comp.GTsoft[top1, np.arange(comp.S.shape[1])]
    with open(os.path.join(RANKS_DIR, f'{spec_id}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['query_index', 'is_synthetic', 'source_stem', 'rank', 'source_rank',
                    'top1_db_index', 'top1_is_synthetic', 'top1_correct'])
        for j, ((is_syn, stem), r) in enumerate(zip(comp.query_labels, ranks)):
            sr = '' if source_ranks is None or j >= len(source_ranks) or not np.isfinite(source_ranks[j]) else int(source_ranks[j])
            w.writerow([j, int(is_syn), stem, '' if not np.isfinite(r) else int(r), sr,
                        int(top1[j]), int(comp.db_labels[top1[j]][0]), int(top1_ok[j])])


def evaluate(spec: Spec, real_cache: dict):
    comp = compose(spec)
    metrics, ranks = all_metrics(comp.S, comp.GThard, comp.GTsoft)
    source_ranks = None
    if spec.subset == 'synth_only' and spec.side == 'query':
        if (spec.dataset, spec.descriptor) == ('Pitts30k', 'PatchNetVLAD'):
            # sources are re-ranked per seed (scripts/21_pitts_pnv.py): S_source_query_s<seed>_n1000__real_ref, columns in selection order
            key = (spec.dataset, spec.descriptor, spec.synth_seed)
            if key not in real_cache:
                dsp = _datasets.load('Pitts30k'); n_src = 1000
                idx = np.array([dsp.query_stem_to_index[s] for s in _man.selection_order('Pitts30k', 'query', spec.synth_seed)[:n_src]])
                S_src = np.load(_features.s_block_path('Pitts30k', f'source_query_s{spec.synth_seed}_n{n_src}', 'real_ref'))
                real_cache[key] = (idx, per_query_rank(S_src, dsp.GTsoft[:, idx]))
            idx, rk = real_cache[key]
            assert np.array_equal(idx[:len(ranks)], comp.source_index), 'source block order != synthetic set order'
            pr = np.stack([rk[:len(ranks)], ranks], axis=1)
        else:
            key = (spec.dataset, spec.descriptor)
            if key not in real_cache:
                rc = compose(Spec(spec.dataset, spec.descriptor, 'real_only'))
                real_cache[key] = per_query_rank(rc.S, rc.GTsoft)
            pr = paired(real_cache[key], ranks, comp.source_index)        # (n, 2): source_rank, synth_rank
        ok = np.isfinite(pr).all(1)
        source_ranks = pr[:, 0]
        if ok.any():
            d = pr[ok, 1] - pr[ok, 0]
            metrics.update({'paired_source_rank_median': float(np.median(pr[ok, 0])),
                            'paired_synth_rank_median': float(np.median(pr[ok, 1])),
                            'paired_rank_delta_median': float(np.median(d)),
                            'paired_rank_delta_mean': float(np.mean(d)),
                            'paired_frac_synth_worse': float(np.mean(d > 0)),
                            'paired_frac_synth_better': float(np.mean(d < 0))})
    return comp, metrics, ranks, source_ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--dry-run', action='store_true', help='list specs only')
    ap.add_argument('--skip-missing', action='store_true', help='skip specs whose cached features are missing')
    ap.add_argument('--assert-baseline', action='store_true', help='assert real_only metrics equal the baseline run; list violations')
    ap.add_argument('--skip-done', action='store_true', help='skip specs that already have rows in results/runs.csv')
    ap.add_argument('--descriptors', nargs='+', default=None, help='override the config descriptor list')
    ap.add_argument('--datasets', nargs='+', default=None, help='override the config dataset list')
    ap.add_argument('--runs-out', default=None, help='append result rows to this file instead of results/runs.csv (parallel jobs; merge afterwards)')
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.descriptors:
        cfg['descriptors'] = args.descriptors
    if args.datasets:
        cfg['datasets'] = [d for d in cfg['datasets'] if d in args.datasets]
    specs = expand(cfg)
    print(f'{len(specs)} specs from {args.config}')
    if args.skip_done and os.path.exists(RUNS_PATH):
        with open(RUNS_PATH, newline='') as f:
            have = {(r['dataset'], r['descriptor'], r['side'], r['generator'], r['magnitude'], r['N'], r['synth_seed'], r['subset']) for r in csv.DictReader(f)}
        def key(s):
            return (s.dataset, s.descriptor, '' if s.is_real_only else s.side, '' if s.is_real_only else s.generator, s.magnitude or '',
                    str(s.n) if s.n else '', str(s.synth_seed) if s.synth_seed is not None else '', s.subset)
        before = len(specs); specs = [s for s in specs if key(s) not in have]
        print(f'--skip-done: {before - len(specs)} already in runs.csv, {len(specs)} to evaluate')
    if args.dry_run:
        for s in specs:
            print(' ', s.spec_id)
        return
    baseline = {}
    if args.assert_baseline:
        # reference = real_only rows already in runs.csv (6 decimals, from configs/baseline.yaml) and results/baseline.csv (3 decimals)
        with open(RUNS_PATH, newline='') as f:
            for r in csv.DictReader(f):
                if r['subset'] == 'real_only':
                    baseline[(r['dataset'], r['descriptor'], r['metric'])] = float(r['value'])
        base_csv = {}
        bp = os.path.join(REPO, 'results', 'baseline.csv')
        if os.path.exists(bp):
            with open(bp, newline='') as f:
                for r in csv.DictReader(f):
                    for m in ('R@1', 'R@5', 'R@10', 'AUC_single', 'AUC_multi'):
                        base_csv[(r['dataset'], r['descriptor'], m)] = float(r[m])
        print(f'baseline assertion enabled: {len(baseline)} reference values from runs.csv, {len(base_csv)} from baseline.csv')
    violations = []
    real_cache, done, skipped = {}, 0, 0
    for spec in specs:
        t0 = time.time()
        try:
            comp, metrics, ranks, source_ranks = evaluate(spec, real_cache)
        except FileNotFoundError as e:
            if args.skip_missing:
                skipped += 1; print(f'  skip {spec.spec_id}: {e}'); continue
            raise
        if args.assert_baseline and spec.is_real_only:
            for k, v in metrics.items():
                ref = baseline.get((spec.dataset, spec.descriptor, k))
                if ref is None:
                    violations.append((spec.spec_id, k, 'no baseline row', v)); continue
                if abs(float(f'{v:.6f}') - ref) > 1e-6:
                    violations.append((spec.spec_id, k, ref, v))
                ref3 = base_csv.get((spec.dataset, spec.descriptor, k))
                if ref3 is not None and abs(v - ref3) > 5e-4 + 1e-9:
                    violations.append((spec.spec_id, k, f'baseline.csv {ref3}', v))
        ts = time.strftime('%Y-%m-%dT%H:%M:%S')
        n_q = comp.S.shape[1]
        rows = [dict(dataset=spec.dataset, descriptor=spec.descriptor, side='' if spec.is_real_only else spec.side,
                     generator='' if spec.is_real_only else spec.generator, magnitude=spec.magnitude or '',
                     N=spec.n if spec.n else '', synth_seed=spec.synth_seed if spec.synth_seed is not None else '',
                     sel_seed=spec.synth_seed if spec.synth_seed is not None else '', subset=spec.subset,
                     metric=k, value=f'{v:.6f}', n_queries=n_q, timestamp=ts) for k, v in metrics.items()]
        append_runs(rows, args.runs_out)
        write_ranks(spec.spec_id, comp, ranks, source_ranks)
        done += 1
        print(f'  {spec.spec_id}: ' + ' '.join(f'{k}={v:.3f}' for k, v in metrics.items() if k in ('R@1', 'R@5', 'R@10', 'AUC_single'))
              + f' ({time.time() - t0:.1f}s)', flush=True)
    print(f'done: {done} evaluated, {skipped} skipped -> {RUNS_PATH}')
    if args.assert_baseline:
        if violations:
            print(f'BASELINE ASSERTION FAILED: {len(violations)} violating cells')
            for v in violations:
                print('  ', v)
            sys.exit(2)
        print('BASELINE ASSERTION PASSED: every real_only metric equals the baseline run (1e-6) and baseline.csv (5e-4)')


if __name__ == '__main__':
    main()
