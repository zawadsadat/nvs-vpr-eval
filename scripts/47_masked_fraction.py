#!/usr/bin/env python
"""C4 (2026-11-23): mean share of black (out-of-frame) pixels of homography_512 in the 512 frame at low / mid / high per dataset
(the pixels homography_512_inpaint fills), next to the existing mask_fraction of warp_only (pixels without a source
correspondence, which warp_inpaint fills) -> results/masked_fraction.md. Query side, seeds 1-3. Reads the per-folder logs."""
import csv, os, sys
import numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DATASETS_ALL, gen_n
rows = []
for ds in DATASETS_ALL:
    row = [ds]
    for mag in ('low', 'mid', 'high'):
        h, w, nh = [], [], 0
        for s in (1, 2, 3):
            f = os.path.join(REPO, 'Generatedviews', f'seed{s}', f'{ds}_query_{gen_n("genwarp", ds)}_{mag}')
            w += [float(r['mask_fraction']) for r in csv.DictReader(open(os.path.join(f, 'genwarp_params_log.csv')))]
            cp = os.path.join(f, 'controls_params_log.csv')
            if os.path.exists(cp):
                h += [float(r['black_frac']) for r in csv.DictReader(open(cp)) if r['condition'] == 'homography_512']
        row += [f'{np.mean(h):.3f} ({len(h)})' if h else 'pending', f'{np.mean(w):.3f}']
    rows.append(row)
S = ['# Masked fraction (C4, 2026-11-23)\n',
     'homography_512: mean share of pixels of the 512 × 512 frame left black by the planar homography (out of the source frame), i.e. the '
     'pixels homography_512_inpaint fills (number of views in brackets). warp_only: GenWarp\'s logged mask_fraction, the share of target '
     'pixels with no source correspondence after the depth warp (512 frame), i.e. the pixels warp_inpaint fills. Query side, seeds 1–3.\n',
     '| dataset | homography_512 low | warp_only low | homography_512 mid | warp_only mid | homography_512 high | warp_only high |',
     '|---|---|---|---|---|---|---|'] + ['| ' + ' | '.join(r) + ' |' for r in rows]
open(os.path.join(REPO, 'results', 'masked_fraction.md'), 'w').write('\n'.join(S) + '\n'); print('\n'.join(S))
