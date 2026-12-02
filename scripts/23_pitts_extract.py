#!/usr/bin/env python
"""Pitts30k Stage B: extract one descriptor for the 12 synthetic query sets of one seed (4 magnitudes x genwarp /
warp_only / homography, 1,000 views each). Paths come straight from the folder's genwarp_params_log.csv (rows in idx =
selection order), so the job can start as soon as its GenWarp + homography tasks are done, without waiting for the
manifest rebuild. The final manifest is asserted to list the same paths in the same order (25_pitts_manifest_check).

  python scripts/23_pitts_extract.py --descriptor CosPlace --seed 1 [--generators viewcrafter]
"""
import argparse
import csv
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); os.chdir(REPO)
from nvsvpr import features
from nvsvpr.synth import manifest as man

DS, N = 'Pitts30k', 1000


def set_paths(seed, mag, gen):
    folder = os.path.join(REPO, 'Generatedviews', f'seed{seed}', f'{DS}_query_{N}_{mag}')
    rows = sorted(csv.DictReader(open(os.path.join(folder, 'genwarp_params_log.csv'))), key=lambda r: int(r['idx']))
    order = man.selection_order(DS, 'query', seed)[:N]
    assert [r['source_stem'] for r in rows] == order, f'{folder}: params log is not the first {N} of the selection ({len(rows)} rows)'
    name = {'genwarp': lambda r: r['out_file'], 'warp_only': lambda r: r['warped_file'], 'homography': lambda r: r['out_file'][:-4] + '_homog.jpg'}[gen]
    paths = [os.path.join(folder, name(r)) for r in rows]
    missing = [p for p in paths if not os.path.exists(p)]
    assert not missing, f'{len(missing)} files missing, e.g. {missing[0]}'
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--descriptor', required=True); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--generators', nargs='+', default=['genwarp', 'warp_only', 'homography'])
    a = ap.parse_args()
    desc = features.get(a.descriptor, DS)
    for gen in a.generators:
        if gen == 'viewcrafter':
            for mag in ['zero', 'mid', 'high']:
                rows = man.load_rows(DS, 'query', mag, 1, 50, 'viewcrafter'); sid = features.synth_set_id('viewcrafter', 'query', mag, 1, DS)
                t0 = time.time(); D = desc.extract_cached(DS, sid, [r.path for r in rows]); print(f'[{DS}/{a.descriptor}] {sid}: {D.shape} ({time.time() - t0:.0f}s)', flush=True)
            continue
        for mag in ['zero', 'low', 'mid', 'high']:
            sid = features.synth_set_id(gen, 'query', mag, a.seed, DS); t0 = time.time()
            D = desc.extract_cached(DS, sid, set_paths(a.seed, mag, gen))
            assert D.shape[0] == N
            print(f'[{DS}/{a.descriptor}] {sid}: {D.shape} ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
