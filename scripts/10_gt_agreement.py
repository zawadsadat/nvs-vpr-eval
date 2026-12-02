#!/usr/bin/env python
"""Descriptor-consensus agreement with the inherited GT -> results/gt_agreement.csv + results/gt_agreement.md.

For every GenWarp synthetic view (seeds 1-3, both sides, low/mid/high; n = 100 per set) and for its source:
  query side : the view is matched against the real reference database; agree = its top-1 reference lies in the
               source query's soft-GT column (GTsoft[top1, source] == 1). Source: the real query itself.
  ref side   : the view is matched against the real query set (the only real images it has GT against); agree = its
               top-1 query lies in the source reference's soft-GT row (GTsoft[source, top1] == 1). Source: the real ref.
Descriptors: PatchNetVLAD (cached local-match S blocks, as in the evaluation), EigenPlaces and SALAD (cosine on
cached descriptors). consensus = agree under >= 2 of the 3 descriptors. Only cached features are used; no GT is
written or changed.
"""
import csv
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DATASETS, MAGNITUDES, SIDES, datasets, features
from nvsvpr.synth import manifest as man

OUT_CSV = os.path.join(REPO, 'results', 'gt_agreement.csv')
OUT_MD = os.path.join(REPO, 'results', 'gt_agreement.md')
DESCS = ['PatchNetVLAD', 'EigenPlaces', 'SALAD']
EXCLUDE = datasets.GT_CONVENTION != 'soft_positive'      # exclusion of sources without a positive applies to the hard conventions only
SEEDS = [1, 2, 3]


def cos_S(db, q):
    db = db / np.linalg.norm(db, axis=1, keepdims=True); q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return db @ q.T                       # (n_db, n_q)


def md(header, rows):
    return '| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n' + '\n'.join('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows) + '\n'


def main():
    out = []
    for ds in DATASETS:
        sp = datasets.load(ds)
        GT = np.asarray(sp.GTsoft, bool)                 # positive set under the active gt_convention
        IGN = sp.GTignore if sp.GTignore is not None and sp.GTignore.shape == GT.shape and sp.GTignore.any() else None

        def masked(S, ign):                              # convention's ranking rule: ignored pairs can never be retrieved
            if ign is None:
                return S
            S = np.array(S, dtype=np.float64); S[ign] = -np.inf
            return S
        qidx = {s: i for i, s in enumerate(sp.query_stems)}; ridx = {s: i for i, s in enumerate(sp.ref_stems)}
        F = {d: (features.load_cached(ds, d, 'real_ref'), features.load_cached(ds, d, 'real_query')) for d in DESCS if d != 'PatchNetVLAD'}
        S_real = np.load(features.s_block_path(ds, 'real_query', 'real_ref'))        # (n_ref, n_q)
        # source agreement (real images), per descriptor
        src_q, src_r = {}, {}
        for d in DESCS:
            S = masked(S_real if d == 'PatchNetVLAD' else cos_S(F[d][0], F[d][1]), IGN)
            top_ref = S.argmax(0)                                   # per real query
            src_q[d] = GT[top_ref, np.arange(S.shape[1])]
            top_q = S.argmax(1)                                     # per real ref
            src_r[d] = GT[np.arange(S.shape[0]), top_q]
        for side in SIDES:
            for mag in MAGNITUDES:
                for seed in SEEDS:
                    rows = man.load_rows(ds, side, mag, seed, 100, 'genwarp')
                    sid = features.synth_set_id('genwarp', side, mag, seed)
                    agree = {}
                    for d in DESCS:
                        if side == 'query':
                            S = np.load(features.s_block_path(ds, sid, 'real_ref')) if d == 'PatchNetVLAD' else cos_S(F[d][0], features.load_cached(ds, d, sid))
                            src = np.array([qidx[r.source_stem] for r in rows])
                            top = masked(S, IGN[:, src] if IGN is not None else None).argmax(0)       # (100,) ref index
                            valid = GT[:, src].any(0) if EXCLUDE else np.ones(len(src), bool)        # hard conventions: sources without a positive are excluded
                            agree[d] = GT[top, src]; agree_src = src_q[d][src]
                        else:
                            S = np.load(features.s_block_path(ds, 'real_query', sid)) if d == 'PatchNetVLAD' else cos_S(features.load_cached(ds, d, sid), F[d][1])
                            src = np.array([ridx[r.source_stem] for r in rows])
                            top = masked(S, IGN[src, :] if IGN is not None else None).argmax(1)       # (100,) query index
                            valid = GT[src, :].any(1) if EXCLUDE else np.ones(len(src), bool)
                            agree[d] = GT[src, top]; agree_src = src_r[d][src]
                        agree[d + '_src'] = agree_src
                    for i, r in enumerate(rows):
                        if not valid[i]:
                            continue
                        a = [int(agree[d][i]) for d in DESCS]; s = [int(agree[d + '_src'][i]) for d in DESCS]
                        out.append(dict(dataset=ds, side=side, magnitude=mag, synth_seed=seed, idx=i + 1, source_stem=r.source_stem,
                                        path=os.path.relpath(r.path, REPO), mask_fraction=r.mask_fraction,
                                        agree_PatchNetVLAD=a[0], agree_EigenPlaces=a[1], agree_SALAD=a[2], consensus_synth=int(sum(a) >= 2),
                                        src_PatchNetVLAD=s[0], src_EigenPlaces=s[1], src_SALAD=s[2], consensus_source=int(sum(s) >= 2)))
                print(f'  {ds} {side} {mag}: done', flush=True)
    with open(OUT_CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    # summary
    S = ['# Descriptor-consensus agreement with the inherited GT (GenWarp, seeds 1–3, n = 100 per set)\n\n'
         'A_synth = share of synthetic views whose top-1 (query side: top-1 real reference; ref side: top-1 real query) lies in the '
         'inherited soft GT under ≥ 2 of {PatchNetVLAD, EigenPlaces, SALAD}; A_source = the same for the source image. '
         'src✓/synth✗ = share of views whose source agrees but the synthetic view does not; synth✓/src✗ the reverse. 300 views per cell.\n']
    rows = []
    tot = dict(n=0, a_s=0, a_src=0, d1=0, d2=0)
    for ds in DATASETS:
        for side in SIDES:
            for mag in MAGNITUDES:
                sel = [o for o in out if o['dataset'] == ds and o['side'] == side and o['magnitude'] == mag]
                n = len(sel); a_s = sum(o['consensus_synth'] for o in sel); a_src = sum(o['consensus_source'] for o in sel)
                d1 = sum(1 for o in sel if o['consensus_source'] and not o['consensus_synth']); d2 = sum(1 for o in sel if o['consensus_synth'] and not o['consensus_source'])
                per_d = ' / '.join(f"{np.mean([o['agree_' + d] for o in sel]):.2f}" for d in DESCS)
                rows.append([ds, side, mag, n, f'{a_s / n:.3f}', f'{a_src / n:.3f}', f'{d1 / n:.3f}', f'{d2 / n:.3f}', per_d])
                for k, v in zip(['n', 'a_s', 'a_src', 'd1', 'd2'], [n, a_s, a_src, d1, d2]):
                    tot[k] += v
    rows.append(['**all**', '', '', tot['n'], f"{tot['a_s'] / tot['n']:.3f}", f"{tot['a_src'] / tot['n']:.3f}", f"{tot['d1'] / tot['n']:.3f}", f"{tot['d2'] / tot['n']:.3f}", ''])
    S.append(md(['dataset', 'side', 'magnitude', 'views', 'A_synth', 'A_source', 'src✓/synth✗', 'synth✓/src✗', 'per-descriptor A_synth (PNV / Eigen / SALAD)'], rows))
    with open(OUT_MD, 'w') as f:
        f.write('\n'.join(S))
    print('wrote', OUT_CSV, OUT_MD)
    print('\n'.join(S))


if __name__ == '__main__':
    main()
