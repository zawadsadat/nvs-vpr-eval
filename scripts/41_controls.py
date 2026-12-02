#!/usr/bin/env python
"""A1 (2026-11-23): control images on the query side, same sources and poses as the existing GenWarp views, every
condition through GenWarp's exact 512 x 512 path and back (nvsvpr/synth/path512.py), JPEG q95. CPU only.

  python scripts/41_controls.py --dataset SFU --seed 1 [--limit N]

Per view folder Generatedviews/seed<s>/<ds>_query_<n>_<mag>/ (files next to the GenWarp outputs, base = GenWarp out_file):
  zero            <base>_resize.jpg            resize_only: source -> 512 path -> back, no model
  low / mid / high <base>_h512.jpg             homography_512: plane homography in the 512 frame (same H GenWarp's
                                               camera implies for a flat scene at the logged mean depth), black outside
                   <base>_h512mask.png         255 = black (out-of-frame) pixel of homography_512, 512 x 512
                   <base>_h512inp.jpg          homography_512_inpaint: black pixels filled by cv2.inpaint TELEA r = 3 (512 frame)
                   <base>_h512crop.jpg (high)  homography_512_crop: largest fully valid square of the 512 frame (= the source
                                               aspect ratio, since the 512 frame is a squash), resized to the source size
                   <base>_winp.jpg             warp_inpaint: the saved depth-warped image (_warped.png, original size) with its
                                               holes (_mask.png == 0) filled by the same TELEA call, at the saved resolution
  zero / warp_inpaint only if the mean mask_fraction at zero exceeds 0.001 (it is 0.000 everywhere: skipped).
Log: controls_params_log.csv in each folder (idx, source_stem, condition, file, black_frac, crop_box, seconds).
Resume-safe: a file that exists and is in the log is skipped.
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import datasets, gen_n
from nvsvpr.synth import homography as hg
from nvsvpr.synth import path512 as P

cv2.setNumThreads(2)
COLS = ['idx', 'source_stem', 'condition', 'file', 'black_frac', 'crop_box', 'seconds']


def read_log(p):
    return {r['file']: r for r in csv.DictReader(open(p))} if os.path.exists(p) else {}


def write_log(p, rows):
    tmp = f'{p}.tmp{os.getpid()}'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda r: (int(r['idx']), r['condition'])))
    os.replace(tmp, p)


def largest_valid_square(valid):
    """largest axis-aligned square fully inside `valid` (H x W bool); the one closest to the centre. (y, x, s)."""
    h, w = valid.shape
    ii = np.zeros((h + 1, w + 1), np.int64); ii[1:, 1:] = valid.astype(np.int64).cumsum(0).cumsum(1)

    def ok(s):
        S = ii[s:, s:] - ii[:-s, s:] - ii[s:, :-s] + ii[:-s, :-s]
        return np.argwhere(S == s * s)
    lo, hi, best = 1, min(h, w), None
    while lo <= hi:
        mid = (lo + hi) // 2; pos = ok(mid)
        if len(pos):
            best = (mid, pos); lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        return None
    s, pos = best
    c = np.array([(h - s) / 2, (w - s) / 2]); y, x = pos[np.argmin(((pos - c) ** 2).sum(1))]
    return int(y), int(x), int(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--magnitudes', nargs='+', default=['zero', 'low', 'mid', 'high'])
    a = ap.parse_args()
    ds = a.dataset; n = gen_n('genwarp', ds)
    sp = datasets.load(ds); src_of = dict(zip(sp.query_stems, sp.query_paths))
    t_all = time.time(); counts = {}
    bad = []
    for mag in a.magnitudes:
        folder = os.path.join(REPO, 'Generatedviews', f'seed{a.seed}', f'{ds}_query_{n}_{mag}')
        prm = sorted(csv.DictReader(open(os.path.join(folder, 'genwarp_params_log.csv'))), key=lambda r: int(r['idx']))
        if a.limit:
            prm = prm[:a.limit]
        logp = os.path.join(folder, 'controls_params_log.csv'); log = read_log(logp)
        zero_warp = mag == 'zero' and np.mean([float(r['mask_fraction']) for r in prm]) > 0.001
        for k, r in enumerate(prm):
            base = r['out_file'][:-4]; t0 = time.time()
            todo = []
            if mag == 'zero':
                todo.append(('resize_only', base + '_resize.jpg'))
                if zero_warp:
                    todo.append(('warp_inpaint', base + '_winp.jpg'))
            else:
                todo += [('homography_512', base + '_h512.jpg'), ('homography_512_inpaint', base + '_h512inp.jpg'), ('warp_inpaint', base + '_winp.jpg')]
                if mag == 'high':
                    todo.append(('homography_512_crop', base + '_h512crop.jpg'))
            todo = [(c, f) for c, f in todo if not (f in log and os.path.exists(os.path.join(folder, f)))]
            if not todo:
                continue
            pil = Image.open(src_of[r['source_stem']]).convert('RGB'); orig = pil.size
            t512, pad, padded = P.to512_tensor(pil); arr = P.tensor_to_uint8(t512)
            need_h = any(c.startswith('homography') for c, _ in todo)
            if need_h:
                H, res = hg.plane_homography_512(padded[0] / padded[1], float(r['ele_deg']), float(r['radius']), float(r['mean_depth']), float(r['azi_deg']))
                assert res < 1e-3, res
                warped = cv2.warpPerspective(arr, H, (P.SIZE, P.SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
                cover = cv2.warpPerspective(np.ones((P.SIZE, P.SIZE), np.float32), H, (P.SIZE, P.SIZE), flags=cv2.INTER_LINEAR,
                                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                black = cover < 0.5; warped[black] = 0; bf = float(black.mean())
            rows = []
            for cond, fn in todo:
                out = os.path.join(folder, fn); bfrac, box = '', ''
                if cond == 'resize_only':
                    P.save_jpeg(P.back(arr, pad, orig), out)
                elif cond == 'homography_512':
                    P.save_jpeg(P.back(warped, pad, orig), out)
                    Image.fromarray((black * 255).astype(np.uint8)).save(os.path.join(folder, base + '_h512mask.png')); bfrac = f'{bf:.5f}'
                elif cond == 'homography_512_inpaint':
                    filled = cv2.inpaint(warped, (black * 255).astype(np.uint8), 3, cv2.INPAINT_TELEA) if black.any() else warped
                    P.save_jpeg(P.back(filled, pad, orig), out); bfrac = f'{bf:.5f}'
                elif cond == 'homography_512_crop':
                    sq = largest_valid_square(cover >= 0.999)
                    y, x, s = sq if sq else (0, 0, P.SIZE)
                    Image.fromarray(warped[y:y + s, x:x + s]).resize(orig, Image.BICUBIC).save(out, quality=95)
                    bfrac, box = f'{bf:.5f}', f'{y} {x} {s}'
                elif cond == 'warp_inpaint':
                    w = np.asarray(Image.open(os.path.join(folder, r['warped_file'])).convert('RGB')).copy()
                    holes = np.asarray(Image.open(os.path.join(folder, r['mask_file'])).convert('L')) < 128
                    filled = cv2.inpaint(w, (holes * 255).astype(np.uint8), 3, cv2.INPAINT_TELEA) if holes.any() else w
                    P.save_jpeg(Image.fromarray(filled), out); bfrac = f'{holes.mean():.5f}'
                rows.append(dict(idx=r['idx'], source_stem=r['source_stem'], condition=cond, file=fn, black_frac=bfrac, crop_box=box))
                counts[cond] = counts.get(cond, 0) + 1
            dt = (time.time() - t0) / max(1, len(rows))
            for x in rows:
                x['seconds'] = f'{dt:.3f}'; log[x['file']] = x
            if k % 50 == 49:
                write_log(logp, log)
        write_log(logp, log)
        print(f'[{ds} s{a.seed}] {mag}: {len(prm)} sources, log {len(log)} rows ({time.time() - t_all:.0f}s)', flush=True)
        want = (['resize_only'] + (['warp_inpaint'] if zero_warp else [])) if mag == 'zero' else \
            ['homography_512', 'homography_512_inpaint', 'warp_inpaint'] + (['homography_512_crop'] if mag == 'high' else [])
        for c in want:
            have = sum(1 for x in log.values() if x['condition'] == c and os.path.exists(os.path.join(folder, x['file'])))
            if have != len(prm):
                bad.append((mag, c, have, len(prm)))
    n_out = sum(counts.values())
    print(f'DONE {ds} seed {a.seed}: {n_out} new images {counts}; {time.time() - t_all:.0f}s total, '
          f'{(time.time() - t_all) / max(1, n_out):.3f} s per image', flush=True)
    if bad:
        print('INCOMPLETE', bad, flush=True); sys.exit(1)


if __name__ == '__main__':
    main()
