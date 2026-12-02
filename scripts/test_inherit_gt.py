#!/usr/bin/env python
"""TEST: GT inheritance on real manifest rows.

Default: ESSEX3IN1, seed 1, mid. Takes the first 5 query-side and 5 ref-side rows (selection order),
prints source_stem and the original index the inherited GT points to, and asserts that the inherited
column/row equals the source's own GT column/row (hard and soft). Also checks that n=10 ⊂ n=50 ⊂ n=100.
"""
import argparse
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

from nvsvpr import datasets
from nvsvpr.synth import manifest as man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='ESSEX3IN1')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--magnitude', default='mid')
    ap.add_argument('--k', type=int, default=5)
    a = ap.parse_args()

    ds = datasets.load(a.dataset)
    print(f'{a.dataset}: n_ref={ds.n_ref} n_query={ds.n_query} GThard {ds.GThard.shape} GTsoft {ds.GTsoft.shape}')
    for side in ('query', 'ref'):
        rows = man.load_rows(a.dataset, side, a.magnitude, a.seed, 100)
        # nestedness by construction
        s10 = [r.source_stem for r in man.load_rows(a.dataset, side, a.magnitude, a.seed, 10)]
        s50 = [r.source_stem for r in man.load_rows(a.dataset, side, a.magnitude, a.seed, 50)]
        s100 = [r.source_stem for r in rows]
        assert s10 == s100[:10] and s50 == s100[:50], 'selection prefixes are not nested'
        stem_to_index = ds.query_stem_to_index if side == 'query' else ds.ref_stem_to_index
        H, S, src = man.inherit_gt(ds.GThard, ds.GTsoft, rows, side, stem_to_index)
        exp = (ds.n_ref, ds.n_query + 100) if side == 'query' else (ds.n_ref + 100, ds.n_query)
        assert H.shape == exp and S.shape == exp, (H.shape, exp)
        print(f'\n--- side={side} seed={a.seed} magnitude={a.magnitude}: {len(rows)} rows, inherited GT {H.shape}; '
              f'n=10/50/100 nested: OK')
        print(f'{"k":>2} {"idx":>4} {"source_stem":>12} {"inherits_from_index":>20} {"hard_pos":>9} {"soft_pos":>9} {"synth_file"}')
        for k, r in enumerate(rows[:a.k]):
            i = stem_to_index[r.source_stem]
            assert i == src[k]
            if side == 'query':
                col = ds.n_query + k
                h_eq = np.array_equal(H[:, col], ds.GThard[:, i]); s_eq = np.array_equal(S[:, col], ds.GTsoft[:, i])
                npos = (int(ds.GThard[:, i].sum()), int(ds.GTsoft[:, i].sum()))
                where = f'column {col}'
            else:
                row = ds.n_ref + k
                h_eq = np.array_equal(H[row, :], ds.GThard[i, :]); s_eq = np.array_equal(S[row, :], ds.GTsoft[i, :])
                npos = (int(ds.GThard[i, :].sum()), int(ds.GTsoft[i, :].sum()))
                where = f'row {row}'
            print(f'{k:>2} {where:>10} {r.source_stem:>12} {i:>20} {npos[0]:>9} {npos[1]:>9}  {os.path.basename(r.path)}')
            assert h_eq and s_eq, f'inherited GT for {r.source_stem} differs from source {where}'
        # full check over all 100
        for k, r in enumerate(rows):
            i = stem_to_index[r.source_stem]
            if side == 'query':
                assert np.array_equal(H[:, ds.n_query + k], ds.GThard[:, i]) and np.array_equal(S[:, ds.n_query + k], ds.GTsoft[:, i])
            else:
                assert np.array_equal(H[ds.n_ref + k, :], ds.GThard[i, :]) and np.array_equal(S[ds.n_ref + k, :], ds.GTsoft[i, :])
        print(f'all {len(rows)} inherited {"columns" if side == "query" else "rows"} equal their source GT (hard and soft): OK')
    # unknown stem must fail loudly
    bad = man.SynthRow(a.dataset, 'query', 100, a.magnitude, 'genwarp', a.seed, a.seed, 'x.jpg', 'no_such_stem',
                       0, 0, 0, None, None)
    try:
        man.inherit_gt(ds.GThard, ds.GTsoft, [bad], 'query', ds.query_stem_to_index)
        raise SystemExit('ERROR: unknown source_stem did not raise')
    except KeyError as e:
        print(f'\nunknown source_stem raises KeyError: OK ({e})')
    print('\ntest_inherit_gt: PASS')


if __name__ == '__main__':
    main()
