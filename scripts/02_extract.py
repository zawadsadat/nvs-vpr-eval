#!/usr/bin/env python
"""Extract and cache descriptors for image sets.

  python scripts/02_extract.py --descriptor CosPlace --dataset GardensPoint --sets real_ref real_query
  python scripts/02_extract.py --descriptor PatchNetVLAD --dataset SFU --sets all --seeds 1 2 3
  python scripts/02_extract.py --descriptor HDC-DELF --dataset all --sets real   # ENV_TF

--sets: any of real_ref, real_query, real (= both), synth (= every generator/side/magnitude/seed
set with a complete n=100 manifest), all (= real + synth), or explicit synth set ids such as
genwarp_query_mid_s1_n100.
For PatchNetVLAD the needed S blocks (real_query×real_ref, synth_query×real_ref, real_query×synth_ref)
are computed and cached after extraction (--no-sblocks to skip).
Run from the right env: HDC-DELF -> vpr_tf, everything else -> vpr. Needs a GPU.
"""
import argparse
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

from nvsvpr import DATASETS, MAGNITUDES, SIDES, datasets, features, gen_n
from nvsvpr.synth import manifest as man


def synth_sets(dataset, generator, seeds, magnitudes=MAGNITUDES):
    out = []
    for seed in seeds:
        for side in SIDES:
            for mag in magnitudes:
                try:
                    rows = man.load_rows(dataset, side, mag, seed, gen_n(generator), generator)
                except (FileNotFoundError, ValueError) as e:
                    print(f'  skip {dataset} {side} {mag} seed{seed}: {e}')
                    continue
                out.append((features.synth_set_id(generator, side, mag, seed), side, [r.path for r in rows]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--descriptor', required=True)
    ap.add_argument('--dataset', required=True, help='dataset name or "all"')
    ap.add_argument('--sets', nargs='+', default=['all'])
    ap.add_argument('--generator', default='genwarp')
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    ap.add_argument('--magnitudes', nargs='+', default=list(MAGNITUDES), help='e.g. zero low mid high')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-sblocks', action='store_true')
    args = ap.parse_args()

    for dataset in (DATASETS if args.dataset == 'all' else [args.dataset]):
        ds = datasets.load(dataset)
        desc = features.get(args.descriptor, dataset)
        plan = []  # (set_id, side, paths)
        want = set(args.sets)
        if want & {'all', 'real', 'real_ref'}:
            plan.append(('real_ref', 'ref', ds.ref_paths))
        if want & {'all', 'real', 'real_query'}:
            plan.append(('real_query', 'query', ds.query_paths))
        if want & {'all', 'synth'}:
            plan += synth_sets(dataset, args.generator, args.seeds, args.magnitudes)
        for s in want - {'all', 'real', 'real_ref', 'real_query', 'synth'}:
            gen, side, mag, sseed, _ = s.split('_')
            rows = man.load_rows(dataset, side, mag, int(sseed[1:]), gen_n(gen), gen)
            plan.append((s, side, [r.path for r in rows]))

        for set_id, side, paths in plan:
            t0 = time.time()
            D = desc.extract_cached(dataset, set_id, paths, force=args.force)
            print(f'[{dataset}/{args.descriptor}] {set_id}: {D.shape} ({time.time() - t0:.0f}s)', flush=True)

        if args.descriptor == 'PatchNetVLAD' and not args.no_sblocks:
            have = {s for s, _, _ in plan}
            pairs = [('real_query', 'real_ref')]
            pairs += [(s, 'real_ref') for s, side, _ in plan if side == 'query' and s != 'real_query']
            pairs += [('real_query', s) for s, side, _ in plan if side == 'ref' and s != 'real_ref']
            paths_of = {s: p for s, _, p in plan}
            for q, db in pairs:
                if os.path.exists(features.s_block_path(dataset, q, db)) and not args.force:
                    continue
                for sid in (q, db):                       # patch scratch may have been deleted: regenerate
                    if not os.path.exists(features.patches_path(dataset, sid)):
                        t0 = time.time(); desc.ensure_patches(dataset, sid, paths_of[sid])
                        print(f'[{dataset}/PatchNetVLAD] regenerated patches for {sid} ({time.time() - t0:.0f}s)', flush=True)
                t0 = time.time()
                S = desc.s_block_cached(dataset, q, db, force=args.force)
                print(f'[{dataset}/PatchNetVLAD] S_{q}__{db}: {S.shape} ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
