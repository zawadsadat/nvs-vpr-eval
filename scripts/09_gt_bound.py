#!/usr/bin/env python
"""Geometric bound on the synthetic-view camera motion vs the GT tolerance -> results/gt_bound.md.

Camera model (genwarp_runner.py): the target camera orbits the look-at point at distance mean_depth + r,
eye = sph2cart(0, ele, mean_depth + r), i.e. the source camera is at distance mean_depth from the look-at point.
Translation reported per view = chord 2 (mean_depth + r) sin(ele / 2) + r (task definition: chord of the
orbit at radius mean_depth + r plus the radial offset r). Exact source-to-target distance
sqrt(mean_depth^2 + (mean_depth + r)^2 - 2 mean_depth (mean_depth + r) cos ele) is reported too.
GT tolerance from the loaders' GThard / GTsoft matrices: positives per query and, for sequence datasets, the
index band |ref - query| covered by the positives.
"""
import csv
import os
import sys
from glob import glob

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DATASETS, datasets

OUT = os.path.join(REPO, 'results', 'gt_bound.md')
MAGS = ['zero', 'low', 'mid', 'high']


def md(header, rows):
    return '| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n' + '\n'.join('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows) + '\n'


def main():
    per = {}   # (ds, mag) -> dict of arrays
    for log in sorted(glob(os.path.join(REPO, 'Generatedviews', 'seed*', '*', 'genwarp_params_log.csv'))):
        folder = os.path.basename(os.path.dirname(log))
        ds, side, n, mag = folder.rsplit('_', 3)
        rows = list(csv.DictReader(open(log)))
        ele = np.array([float(r['ele_deg']) for r in rows]); rr = np.array([float(r['radius']) for r in rows])
        D = np.array([float(r['mean_depth']) for r in rows])
        e = np.deg2rad(ele)
        chord = 2 * (D + rr) * np.sin(e / 2) + rr
        exact = np.sqrt(D ** 2 + (D + rr) ** 2 - 2 * D * (D + rr) * np.cos(e))
        d = per.setdefault((ds, mag), dict(ele=[], r=[], D=[], chord=[], exact=[]))
        d['ele'].append(ele); d['r'].append(rr); d['D'].append(D); d['chord'].append(chord); d['exact'].append(exact)
    rows = []
    for ds in DATASETS:
        for mag in MAGS:
            if (ds, mag) not in per:
                continue
            d = {k: np.concatenate(v) for k, v in per[(ds, mag)].items()}
            rows.append([ds, mag, len(d['ele']), f"{d['ele'].max():.0f}°", f"{d['r'].max():.2f}",
                         f"{np.median(d['D']):.2f} [{d['D'].min():.2f}, {d['D'].max():.2f}]",
                         f"{d['chord'].max():.3f}", f"{np.median(d['chord']):.3f}",
                         f"{d['exact'].max():.3f}", f"{np.median(d['exact']):.3f}"])
    S = ['# Geometric bound of the synthetic camera motion vs the GT tolerance\n\n'
         'Per dataset × magnitude over all GenWarp views (seeds 1–3, both sides, n = 100 each). mean_depth = ZoeDepth mean depth of the '
         'source (metres, as logged). translation = 2·(mean_depth + r)·sin(ele/2) + r (chord of the orbit at radius mean_depth + r, '
         'plus the radial offset r); exact = |target eye − source eye| = sqrt(D² + (D+r)² − 2D(D+r)cos ele). Azimuth is 0 everywhere; '
         'the target camera looks at the same point as the source (pure orbit + push-back), so the viewing direction tilts by ele.\n']
    S.append(md(['dataset', 'magnitude', 'views', 'max ele', 'max r [m]', 'median mean_depth [min, max] [m]',
                 'max translation [m]', 'median translation [m]', 'max exact [m]', 'median exact [m]'], rows))

    # GT tolerance
    S.append('## GT tolerance per dataset\n\n'
             'From the loaders (`nvsvpr.datasets.load`): GThard / GTsoft are (n_ref, n_query) boolean matrices. '
             '"positives per query" = column sums; "band" = max |ref index − query index| over positives (sequence datasets only; '
             'both splits are time-ordered frame sequences so the index band is the tolerance in frames).\n')
    rows = []
    notes = []
    for ds in DATASETS:
        sp = datasets.load(ds)
        H, Sft = np.asarray(sp.GThard, bool), np.asarray(sp.GTsoft, bool)
        nref, nq = H.shape
        hard_cnt = H.sum(0); soft_cnt = Sft.sum(0)

        def band(M):
            ri, qi = np.where(M)
            return int(np.abs(ri - qi).max()) if ri.size else 0
        rows.append([ds, f'{nref} / {nq}', f'{np.median(hard_cnt):.0f} (max {hard_cnt.max()}, {int((hard_cnt == 0).sum())} queries with none)',
                     f'±{band(H)}', f'{np.median(soft_cnt):.0f} (max {soft_cnt.max()})', f'±{band(Sft)}', ''])
    S.append(md(['dataset', 'n_ref / n_query', 'hard positives per query (median)', 'hard band [frames]',
                 'soft positives per query (median)', 'soft band [frames]', 'metres per frame'], rows))
    S.append('**Metres per frame: left blank for every dataset.** None of the five datasets ships camera poses or GPS per frame '
             'in this repository (StLucia\'s tutorial GT was built from GPS, but the coordinates are not distributed with the images; '
             'GardensPoint is a hand-held walking sequence; SFU, Corridor and ESSEX3IN1 give no odometry). Estimating the inter-frame '
             'baseline from consecutive-frame image overlap would require a metric depth per frame and a correct focal length; with '
             'ZoeDepth\'s monocular scale (which is also what defines our r) the estimate would be circular, so no number is reported. '
             'The comparison therefore stays in the camera\'s own units: the synthetic camera is displaced from the source camera by the '
             '"exact" column above (median ≈ 0.23 / 0.5–0.6 / 0.9–1.1 m at low / mid / high, max 1.9 m) and tilted by ≤ 20° while looking '
             'at the same point; whether that lies inside the GT tolerance of a given dataset cannot be settled from the images alone, '
             'which is why the descriptor-consensus agreement (results/gt_agreement.md) and the manual audit (audit/) are reported next to it.\n'
             '\nStLucia: the tutorial GT is GPS-based and the route contains revisits, so the index band (±168 / ±178 frames) is not a '
             'tolerance in frames; the positives-per-query columns are the meaningful numbers there. The other four datasets are single '
             'passes with frame-aligned splits (identity hard GT ±0 or ±2 frames, soft GT ±8 or ±10 frames), except ESSEX3IN1: it is not a frame '
             'sequence (frame-to-frame correspondence only), so since 2026-11-19 its positive set is the one-to-one hard GT (1 positive per query, band ±0; '
             'the ±8 band stored in its GT.npz is not used, see results/gt_provenance.md and results/essex_gt_check.md). Since 2026-11-21 Corridor also '
             'uses its dataset hard GT (3–5 references per query, band ±2) without the ±8 dilation that this repository\'s loader had added.\n')
    with open(OUT, 'w') as f:
        f.write('\n'.join(S))
    print('wrote', OUT)
    print('\n'.join(S))


if __name__ == '__main__':
    main()
