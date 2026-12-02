#!/usr/bin/env python
"""Prepare and check the six datasets after a fresh clone (no image is shipped with the repository). CPU, ENV_VPR.

  python scripts/00_prepare_datasets.py            # download / prepare what is missing, then check everything
  python scripts/00_prepare_datasets.py --check    # check only, write nothing

GardensPoint, StLucia, SFU   downloaded by the VPR_Tutorial loaders (datasets/load_dataset.py) into images/ on first use,
                             together with their ground truth.
Corridor                     images/Corridor/{ref,query}/ from VPR-Bench (111 + 111 frames, 7-digit stems). The loader reads
                             images/Corridor/ground_truth_111.npy = the dataset's own ground_truth_new.npy (111 rows of
                             [query index, list of 3-5 reference indices]); it is copied under that name here.
ESSEX3IN1                    images/ESSEX3IN1/{ref,query}/ from VPR-Bench (210 + 210 frames, stems 0..209). Query and
                             reference frames are in frame-to-frame correspondence (dataset README), so the positive set is
                             the identity; the loader reads it from images/ESSEX3IN1/GT.npz, which is built here.
Pitts30k (test)              outside the repository, <root>/{database,queries}/ (10,000 + 6,816 images); <root> from
                             configs/datasets.yaml or the environment variable PITTS30K_ROOT. Skipped with a note if absent.

An existing ground-truth file is never overwritten: if the file is there, it is only checked.
"""
import argparse
import os
import shutil
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def _stems(folder):
    return sorted(int(os.path.splitext(f)[0]) for f in os.listdir(folder) if f.lower().endswith('.jpg'))


def prepare_corridor(root, write=True):
    """root = images/Corridor. Returns a status string."""
    for d in ('ref', 'query'):
        if not os.path.isdir(os.path.join(root, d)):
            return f'MISSING {os.path.join(root, d)} (download Corridor from VPR-Bench)'
    nr, nq = len(_stems(os.path.join(root, 'ref'))), len(_stems(os.path.join(root, 'query')))
    if (nr, nq) != (111, 111):
        return f'WRONG COUNT ref {nr} / query {nq}, expected 111 / 111'
    dst, src = os.path.join(root, 'ground_truth_111.npy'), os.path.join(root, 'ground_truth_new.npy')
    if not os.path.isfile(dst):
        if not os.path.isfile(src):
            return f'MISSING {src} (the ground truth shipped with the dataset)'
        gt = np.load(src, allow_pickle=True)
        if len(gt) != 111:
            return f'{src} has {len(gt)} rows, expected the original 111'
        if not write:
            return 'ground_truth_111.npy not yet created (run without --check)'
        shutil.copyfile(src, dst)
    gt = np.load(dst, allow_pickle=True)
    ok = len(gt) == 111 and [int(r[0]) for r in gt] == list(range(111)) and all(3 <= len(list(r[1])) <= 5 for r in gt)
    return 'ok (111 queries, 3-5 listed references each)' if ok else f'UNEXPECTED CONTENT in {dst}'


def prepare_essex(root, write=True):
    """root = images/ESSEX3IN1. Returns a status string."""
    for d in ('ref', 'query'):
        if not os.path.isdir(os.path.join(root, d)):
            return f'MISSING {os.path.join(root, d)} (download ESSEX3IN1 from VPR-Bench)'
    rs, qs = _stems(os.path.join(root, 'ref')), _stems(os.path.join(root, 'query'))
    if rs != list(range(210)) or qs != list(range(210)):
        return f'WRONG FRAMES ref {len(rs)} / query {len(qs)}, expected stems 0..209 in both'
    dst = os.path.join(root, 'GT.npz')
    if not os.path.isfile(dst):
        if not write:
            return 'GT.npz not yet created (run without --check)'
        eye = np.eye(210, dtype=bool)      # rows = reference frame, columns = query frame (indexed by frame stem)
        np.savez_compressed(dst, GThard=eye, GTsoft=eye,
                            meta=np.array({'note': 'frame-to-frame correspondence (identity), built by scripts/00_prepare_datasets.py'}, dtype=object))
    g = np.load(dst, allow_pickle=True)
    ok = g['GThard'].shape == (210, 210) and bool((g['GThard'].astype(bool) == np.eye(210, dtype=bool)).all())
    return 'ok (210 queries, one-to-one positives)' if ok else f'UNEXPECTED CONTENT in {dst}: GThard is not the 210 x 210 identity'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='check only; download nothing and write nothing')
    a = ap.parse_args()
    from nvsvpr import datasets
    status = {}
    status['Corridor'] = prepare_corridor(os.path.join(REPO, 'images', 'Corridor'), write=not a.check)
    status['ESSEX3IN1'] = prepare_essex(os.path.join(REPO, 'images', 'ESSEX3IN1'), write=not a.check)
    tutorial_dirs = {'GardensPoint': 'GardensPoint', 'StLucia': 'StLucia_small', 'SFU': 'SFU'}
    bad = False
    for name in ['GardensPoint', 'StLucia', 'SFU', 'Corridor', 'ESSEX3IN1', 'Pitts30k']:
        if name in tutorial_dirs and a.check and not os.path.isdir(os.path.join(REPO, 'images', tutorial_dirs[name])):
            print(f'{name:13s} not downloaded yet (run without --check)'); bad = True; continue
        if name in status and not status[name].startswith('ok'):
            print(f'{name:13s} {status[name]}'); bad = True; continue
        try:
            sp = datasets.load(name)       # downloads GardensPoint / StLucia / SFU on first use; asserts counts and GT shapes
        except AssertionError as e:
            if name == 'Pitts30k':
                print(f'{name:13s} not found at {e} (set PITTS30K_ROOT or configs/datasets.yaml; query side only, optional)'); continue
            raise
        pos = sp.GTsoft.sum(0)
        print(f'{name:13s} ok: {len(sp.ref_paths)} reference / {len(sp.query_paths)} query images, positives per query '
              f'{int(pos.min())}-{int(pos.max())} (convention {datasets.GT_CONVENTION})' + (f'; {status[name]}' if name in status else ''))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
