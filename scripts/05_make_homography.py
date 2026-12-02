#!/usr/bin/env python
"""Homography baseline (Task 2b): for every GenWarp view in Generatedviews/seed*/*/genwarp_params_log.csv,
warp the ORIGINAL full-resolution source image with the plane-induced homography of the same pose
(ele, radius, logged mean_depth) and save it as <out_file base>_homog.jpg next to the GenWarp outputs.
Resume-safe (skips existing files). CPU only.

  python scripts/05_make_homography.py [--sign-check] [--only <substring of folder>]

--sign-check also writes results/homography_sign_check.jpg: source | GenWarp warped | homography for one
GardensPoint query view, and prints where the image centre moves under +ele for both, so the sign
convention can be verified (content must move the same way as GenWarp's warped output).
"""
import argparse
import csv
import os
import sys
import time
from glob import glob

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

from nvsvpr import datasets
from nvsvpr.synth import homography as hg


def source_lookup(with_pitts=False):
    look = {}
    for ds in list(datasets.EXPECTED) + (['Pitts30k'] if with_pitts else []):
        d = datasets.load(ds)
        look[(ds, 'query')] = {s: p for s, p in zip(d.query_stems, d.query_paths)}
        look[(ds, 'ref')] = {s: p for s, p in zip(d.ref_stems, d.ref_paths)}
    return look


def sign_check(look):
    import re
    folder = os.path.join(REPO, 'Generatedviews', 'seed1', 'GardensPoint_query_100_mid')
    rows = list(csv.DictReader(open(os.path.join(folder, 'genwarp_params_log.csv'))))
    r = max(rows, key=lambda r: int(r['ele_deg']))           # the largest elevation in the folder
    src = np.array(Image.open(look[('GardensPoint', 'query')][r['source_stem']]).convert('RGB'))
    H, pad, res = hg.homography_for_image(int(r['orig_w']), int(r['orig_h']), int(r['ele_deg']), float(r['radius']),
                                          float(r['mean_depth']))
    hom = hg.apply_homography(src, H, pad)
    warped = np.array(Image.open(os.path.join(folder, r['warped_file'])).convert('RGB'))
    mask = np.array(Image.open(os.path.join(folder, r['mask_file'])).convert('L')) > 127
    # where does the image centre go?  (padded coords, so use pad offsets)
    cx, cy = src.shape[1] / 2 + pad[0], src.shape[0] / 2 + pad[1]
    p = H @ np.array([cx, cy, 1.0]); p = p[:2] / p[2]
    print(f'sign check on {r["out_file"]}: ele={r["ele_deg"]} r={r["radius"]} mean_depth={r["mean_depth"]} '
          f'DLT residual {res:.2e} px; image centre ({cx:.0f},{cy:.0f}) -> ({p[0]:.1f},{p[1]:.1f}), i.e. dx={p[0]-cx:+.1f} dy={p[1]-cy:+.1f} px')
    # agreement with GenWarp's warped output inside its valid mask, vs. the mirrored-elevation alternative
    Hm, _, _ = hg.homography_for_image(int(r['orig_w']), int(r['orig_h']), -int(r['ele_deg']), float(r['radius']), float(r['mean_depth']))
    hom_m = hg.apply_homography(src, Hm, pad)
    g = lambda a: a.astype(np.float32).mean(2)
    e_ok = np.abs(g(hom) - g(warped))[mask].mean(); e_mirror = np.abs(g(hom_m) - g(warped))[mask].mean(); e_src = np.abs(g(src) - g(warped))[mask].mean()
    print(f'mean |homography - warped| inside valid mask: +ele {e_ok:.2f}, mirrored -ele {e_mirror:.2f}, unwarped source {e_src:.2f} '
          f'(grey levels; +ele must be the smallest)')
    trip = np.concatenate([src, warped, hom], axis=1)
    out = os.path.join(REPO, 'results', 'homography_sign_check.jpg')
    Image.fromarray(trip).save(out, quality=92)
    print('wrote', out, '(source | GenWarp warped | homography)')
    return e_ok < e_mirror and e_ok < e_src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sign-check', action='store_true')
    ap.add_argument('--only', default=None)
    a = ap.parse_args()
    look = source_lookup(with_pitts=bool(a.only and 'Pitts30k' in a.only))
    if a.sign_check:
        ok = sign_check(look)
        print('SIGN CHECK', 'PASS' if ok else 'FAIL')
        if not ok:
            sys.exit(1)
    logs = sorted(glob(os.path.join(REPO, 'Generatedviews', 'seed*', '*', 'genwarp_params_log.csv')))
    n_new = n_skip = 0; worst = 0.0; t0 = time.time()
    for log in logs:
        folder = os.path.dirname(log)
        if a.only and a.only not in folder:
            continue
        parts = os.path.basename(folder).split('_')
        ds, side = parts[0], parts[1]
        if (ds, side) not in look:        # Pitts30k folders are handled only with --only ...Pitts30k...
            continue
        for r in csv.DictReader(open(log)):
            out = os.path.join(folder, r['out_file'][:-4] + '_homog.jpg')
            if os.path.exists(out):
                n_skip += 1; continue
            src = np.array(Image.open(look[(ds, side)][r['source_stem']]).convert('RGB'))
            H, pad, res = hg.homography_for_image(int(r['orig_w']), int(r['orig_h']), int(r['ele_deg']), float(r['radius']),
                                                  float(r['mean_depth']), float(r['azi_deg']))
            worst = max(worst, res)
            Image.fromarray(hg.apply_homography(src, H, pad)).save(out, quality=95)
            n_new += 1
    print(f'homography images: {n_new} written, {n_skip} already present, worst DLT residual {worst:.2e} px, {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
