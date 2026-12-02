#!/usr/bin/env python
"""B1 (2026-11-23): extract one descriptor for the control views of one dataset and generator (query side).
Paths come from manifests/generated.csv (first n of the selection, as everywhere). Database features are cached and are
not recomputed. PatchNetVLAD: small datasets = exhaustive local matching (patches of the view set, S block against the
cached real_ref patches, then the view patches are deleted as scratch); Pitts30k = NetVLAD top-100 + local re-ranking
(scripts/21_pitts_pnv.py, database patches loaded into RAM once per process).

  python scripts/43_extract_controls.py --descriptor CosPlace --dataset SFU --generator homography_512 --magnitudes low mid high
"""
import argparse
import importlib.util
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); os.chdir(REPO)
from nvsvpr import features, gen_n
from nvsvpr.synth import manifest as man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--descriptor', required=True); ap.add_argument('--dataset', required=True); ap.add_argument('--generator', required=True)
    ap.add_argument('--magnitudes', nargs='+', required=True); ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    a = ap.parse_args()
    ds, d, gen = a.dataset, a.descriptor, a.generator; n = gen_n(gen, ds)
    sets = []
    for mag in a.magnitudes:
        for s in a.seeds:
            rows = man.load_rows(ds, 'query', mag, s, n, gen)
            assert len(rows) == n, (ds, gen, mag, s, len(rows))
            sets.append((features.synth_set_id(gen, 'query', mag, s, ds), [r.path for r in rows]))
    t_all = time.time(); n_img = 0
    if d == 'PatchNetVLAD' and ds == 'Pitts30k':
        spec = importlib.util.spec_from_file_location('pnv', os.path.join(REPO, 'scripts', '21_pitts_pnv.py'))
        pnv = importlib.util.module_from_spec(spec); spec.loader.exec_module(pnv)
        desc = features.get(d, ds); db = None
        for sid, paths in sets:
            if os.path.exists(features.s_block_path(ds, sid, 'real_ref')) and os.path.exists(features.feature_path(ds, d, sid)):
                print('have', sid, flush=True); continue
            db = db or pnv.load_db(); t0 = time.time()
            pnv.rerank(desc, sid, paths, db); n_img += len(paths)
            print(f'[{ds}/{d}] {sid}: {len(paths)} views re-ranked ({time.time() - t0:.0f}s)', flush=True)
    else:
        desc = features.get(d, ds)
        for sid, paths in sets:
            t0 = time.time()
            if d == 'PatchNetVLAD':
                sp = features.s_block_path(ds, sid, 'real_ref')
                if os.path.exists(sp) and os.path.exists(features.feature_path(ds, d, sid)):
                    print('have', sid, flush=True); continue
                desc.ensure_patches(ds, sid, paths, force=True)
                S = desc.s_block_cached(ds, sid, 'real_ref', force=True)
                pp = features.patches_path(ds, sid)
                if os.path.exists(pp):
                    os.remove(pp)                  # scratch: only the S block and the global descriptors are kept
                print(f'[{ds}/{d}] {sid}: S block {S.shape} ({time.time() - t0:.0f}s)', flush=True)
            else:
                D = desc.extract_cached(ds, sid, paths)
                print(f'[{ds}/{d}] {sid}: {D.shape} ({time.time() - t0:.0f}s)', flush=True)
            n_img += len(paths)
    print(f'DONE {ds} {gen} {d}: {n_img} images in {time.time() - t_all:.0f}s ({(time.time() - t_all) / max(1, n_img):.3f} s per image)', flush=True)


if __name__ == '__main__':
    main()
