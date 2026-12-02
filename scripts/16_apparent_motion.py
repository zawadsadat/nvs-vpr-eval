#!/usr/bin/env python
"""Apparent motion source -> view for the cross-generator comparison -> results/apparent_motion.{csv,md}.

For the 50 shared query sources per dataset (GardensPoint, Corridor, SFU; seed 1), mid and high, and the three
views warp_only (GenWarp's depth warp), genwarp (synthesised) and viewcrafter:
  flow  : dense Farneback optical flow source -> view on grayscale at source size; statistic = median flow
          magnitude over pixels where the view is not black (holes of warp_only / borders excluded), in pixels and
          normalised by the image diagonal.
  homog : ORB (2000 features) + ratio test + RANSAC homography source -> view; statistic = translation of the
          image centre |H c - c| in pixels and / diagonal (NaN if < 8 inliers).
Per cell (dataset x magnitude x generator): medians over the 50 views, plus the number of successful fits.
"""
import csv
import os
import sys

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import datasets
from nvsvpr.synth import manifest as man

DS = ['GardensPoint', 'Corridor', 'SFU'] + (['Pitts30k'] if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Generatedviews_viewcrafter', 'seed1', 'Pitts30k_query_50_high', 'viewcrafter_params_log.csv')) else [])
MAGS = ['zero', 'mid', 'high']      # zero = re-rendering at the identical camera: the apparent-motion floor
GENS = ['warp_only', 'genwarp', 'viewcrafter']
N, SEED = 50, 1
OUT_CSV = os.path.join(REPO, 'results', 'apparent_motion.csv')
OUT_MD = os.path.join(REPO, 'results', 'apparent_motion.md')


def gray(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    return im, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def flow_stat(g0, g1, valid):
    f = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag = np.sqrt(f[..., 0] ** 2 + f[..., 1] ** 2)
    return float(np.median(mag[valid])) if valid.any() else np.nan


def homog_centre_shift(g0, g1):
    orb = cv2.ORB_create(2000)
    k0, d0 = orb.detectAndCompute(g0, None); k1, d1 = orb.detectAndCompute(g1, None)
    if d0 is None or d1 is None or len(k0) < 8 or len(k1) < 8:
        return np.nan, 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d0, d1, k=2)
    good = [a for a, b in (p for p in m if len(p) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < 8:
        return np.nan, len(good)
    p0 = np.float32([k0[a.queryIdx].pt for a in good]); p1 = np.float32([k1[a.trainIdx].pt for a in good])
    H, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 4.0)
    if H is None or inl is None or inl.sum() < 8:
        return np.nan, int(inl.sum()) if inl is not None else 0
    h, w = g0.shape; c = np.array([w / 2, h / 2, 1.0]); p = H @ c; p = p[:2] / p[2]
    return float(np.hypot(p[0] - w / 2, p[1] - h / 2)), int(inl.sum())


def md(header, rows):
    return '| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n' + '\n'.join('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows) + '\n'


def main():
    out = []
    for ds in DS:
        sp = datasets.load(ds); look = dict(zip(sp.query_stems, sp.query_paths))
        for mag in MAGS:
            rows = {g: man.load_rows(ds, 'query', mag, SEED, N, g) for g in GENS}
            for i in range(N):
                stem = rows['genwarp'][i].source_stem
                assert all(rows[g][i].source_stem == stem for g in GENS)
                src_bgr, g0 = gray(look[stem]); h, w = g0.shape; diag = float(np.hypot(w, h))
                for g in GENS:
                    im, g1 = gray(rows[g][i].path)
                    assert g1.shape == g0.shape, (g, g1.shape, g0.shape)
                    valid = im.max(2) > 8
                    fl = flow_stat(g0, g1, valid); sh, ninl = homog_centre_shift(g0, g1)
                    out.append(dict(dataset=ds, magnitude=mag, generator=g, idx=i + 1, source_stem=stem, ele=rows[g][i].ele_deg, r=rows[g][i].radius,
                                    flow_px=f'{fl:.3f}', flow_norm=f'{fl / diag:.5f}', centre_shift_px='' if np.isnan(sh) else f'{sh:.2f}',
                                    centre_shift_norm='' if np.isnan(sh) else f'{sh / diag:.5f}', inliers=ninl, valid_frac=f'{valid.mean():.3f}', diag=f'{diag:.1f}'))
            print(f'  {ds} {mag}: done', flush=True)
    with open(OUT_CSV, 'w', newline='') as f:
        wri = csv.DictWriter(f, fieldnames=list(out[0].keys())); wri.writeheader(); wri.writerows(out)
    S = ['# Apparent motion source → view (50 shared sources per dataset, seed 1)\n\n'
         'flow = median Farneback flow magnitude over non-black view pixels (median over the 50 views), in px and / image diagonal; '
         'centre shift = translation of the image centre under an ORB + RANSAC homography source → view (median over views with ≥ 8 inliers; '
         'n_fit = number of such views). Diagonals: GardensPoint 734 px, Corridor 200 px, SFU 892 px, Pitts30k 800 px.\n']
    rows = []
    cell = {}
    for ds in DS:
        for mag in MAGS:
            for g in GENS:
                sel = [o for o in out if o['dataset'] == ds and o['magnitude'] == mag and o['generator'] == g]
                fl = np.array([float(o['flow_px']) for o in sel]); fn = np.array([float(o['flow_norm']) for o in sel])
                sh = np.array([float(o['centre_shift_px']) for o in sel if o['centre_shift_px']]); sn = np.array([float(o['centre_shift_norm']) for o in sel if o['centre_shift_norm']])
                cell[(ds, mag, g)] = dict(flow_px=float(np.median(fl)), flow_norm=float(np.median(fn)), shift_px=float(np.median(sh)) if sh.size else np.nan,
                                          shift_norm=float(np.median(sn)) if sn.size else np.nan, n_fit=int(sh.size), valid=float(np.mean([float(o['valid_frac']) for o in sel])))
                c = cell[(ds, mag, g)]
                rows.append([ds, mag, g, f"{c['flow_px']:.2f}", f"{100 * c['flow_norm']:.2f} %", f"{c['shift_px']:.2f}" if np.isfinite(c['shift_px']) else 'n/a',
                             f"{100 * c['shift_norm']:.2f} %" if np.isfinite(c['shift_norm']) else 'n/a', c['n_fit'], f"{c['valid']:.2f}"])
    S.append(md(['dataset', 'magnitude', 'generator', 'median flow [px]', 'flow / diag', 'median centre shift [px]', 'shift / diag', 'n_fit (of 50)', 'mean valid frac'], rows))
    S.append('## ViewCrafter vs GenWarp (synthesised): apparent motion NET of re-rendering\n\n'
             'flow(zero) is the Farneback response to the re-rendering alone (identical camera); net motion = median flow(mag) − median flow(zero) '
             'per cell. The ±25 % displacement criterion is applied to the net motion. Homography centre shift at zero is the sanity floor.\n')
    rows = []
    for ds in DS:
        for mag in ['mid', 'high']:
            a, b = cell[(ds, mag, 'genwarp')], cell[(ds, mag, 'viewcrafter')]; a0, b0 = cell[(ds, 'zero', 'genwarp')], cell[(ds, 'zero', 'viewcrafter')]
            an, bn = a['flow_norm'] - a0['flow_norm'], b['flow_norm'] - b0['flow_norm']
            ratio_raw = b['flow_norm'] / a['flow_norm']; ratio_net = bn / an if an > 0 else float('nan')
            rows.append([ds, mag, f"{100 * a0['flow_norm']:.2f} % / {100 * b0['flow_norm']:.2f} %",
                         f"{100 * a0['shift_norm']:.2f} % / {100 * b0['shift_norm']:.2f} %" if np.isfinite(a0['shift_norm']) and np.isfinite(b0['shift_norm']) else 'n/a',
                         f"{100 * a['flow_norm']:.2f} % / {100 * b['flow_norm']:.2f} %", f'{ratio_raw:.2f}', f'{100 * an:.2f} % / {100 * bn:.2f} %', f'{ratio_net:.2f}',
                         'not displacement-matched' if (not np.isfinite(ratio_net)) or ratio_net > 1.25 or ratio_net < 0.75 else 'matched (±25 %)'])
    S.append(md(['dataset', 'magnitude', 'flow(zero) GW / VC', 'centre shift(zero) GW / VC', 'flow(mag) GW / VC', 'VC/GW raw', 'net motion GW / VC', 'VC/GW net', 'verdict (net, ±25 %)'], rows))
    cg, cv = [cell[('Corridor', m, 'genwarp')]['shift_norm'] for m in ('mid', 'high')], [cell[('Corridor', m, 'viewcrafter')]['shift_norm'] for m in ('mid', 'high')]
    S.append(f'\nNote (2026-11-19): on Corridor the ORB + RANSAC centre shift disagrees with the flow-based "matched" verdict: ViewCrafter {100 * cv[0]:.2f} / {100 * cv[1]:.2f} % '
             f'vs GenWarp {100 * cg[0]:.2f} / {100 * cg[1]:.2f} % of the diagonal at mid / high, while the net Farneback flow ratios are matched. '
             'The Corridor displacement match therefore rests on the flow measure alone.\n')
    with open(OUT_MD, 'w') as f:
        f.write('\n'.join(S))
    print('\n'.join(S)); print('wrote', OUT_CSV, OUT_MD)


if __name__ == '__main__':
    main()
