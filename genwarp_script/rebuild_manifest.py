#!/usr/bin/env python
"""Rebuild manifests/generated.csv deterministically from every
Generatedviews/seed<seed>/<dataset>_<side>_<n>_<magnitude>/genwarp_params_log.csv.
Safe to run any time; the result is independent of job ordering."""
import os, re, csv, sys
from glob import glob
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLS = ['dataset', 'side', 'N', 'magnitude', 'generator', 'synth_seed', 'sel_seed', 'path',
        'source_stem', 'ele_deg', 'azi_deg', 'radius', 'mask_fraction', 'warped_path']
rows = []
for log in sorted(glob(os.path.join(REPO, 'Generatedviews', 'seed*', '*', 'genwarp_params_log.csv'))):
    d = os.path.dirname(log); rel = os.path.relpath(d, REPO)
    m = re.match(r'Generatedviews/seed(\d+)/(\w+?)_(query|ref)_(\d+)_(zero|low|mid|high)$', rel)
    if not m:
        print('skip', rel); continue
    seed, ds, side, n, mag = m.groups()
    # control conditions of 2026-11-23 (scripts/41_controls.py, scripts/42_vae_roundtrip.py): registered when the file exists
    cp = os.path.join(d, 'controls_params_log.csv')
    ctl = {x['file']: x for x in csv.DictReader(open(cp, newline=''))} if os.path.exists(cp) else {}
    with open(log, newline='') as f:
        for r in csv.DictReader(f):
            if not os.path.exists(os.path.join(d, r['out_file'])):
                print('WARNING params row without file:', rel, r['out_file']); continue
            base = dict(dataset=ds, side=side, N=n, magnitude=mag, synth_seed=seed, sel_seed=seed,
                        source_stem=r['source_stem'], ele_deg=r['ele_deg'], azi_deg=r['azi_deg'], radius=r['radius'],
                        mask_fraction=r['mask_fraction'], warped_path=os.path.join(rel, r['warped_file']))
            rows.append(dict(base, generator='genwarp', path=os.path.join(rel, r['out_file'])))
            # non-generative baselines on the same sources and poses (Task 2, 2026-11-08):
            #   warp_only  = GenWarp's depth-warp before diffusion (holes as-is), the *_warped.png file
            #   homography = plane-induced homography of the original image, the *_homog.jpg file (if present)
            if os.path.exists(os.path.join(d, r['warped_file'])):
                rows.append(dict(base, generator='warp_only', path=os.path.join(rel, r['warped_file'])))
            homog = r['out_file'][:-4] + '_homog.jpg'
            if os.path.exists(os.path.join(d, homog)):
                rows.append(dict(base, generator='homography', path=os.path.join(rel, homog)))
            stem_base = r['out_file'][:-4]
            for gen, suffix in (('resize_only', '_resize.jpg'), ('vae_roundtrip', '_vae.jpg'), ('homography_512', '_h512.jpg'),
                                ('homography_512_inpaint', '_h512inp.jpg'), ('homography_512_crop', '_h512crop.jpg'), ('warp_inpaint', '_winp.jpg')):
                fn = stem_base + suffix
                if os.path.exists(os.path.join(d, fn)) and (gen == 'vae_roundtrip' or fn in ctl):
                    # mask_fraction: homography_512* = share of black (out-of-frame) pixels in the 512 frame; warp_inpaint = holes filled
                    mf = '' if gen in ('resize_only', 'vae_roundtrip') else ctl[fn]['black_frac']
                    rows.append(dict(base, generator=gen, path=os.path.join(rel, fn), mask_fraction=mf))
# ViewCrafter (second generator, 2026-11-08): Generatedviews_viewcrafter/seed<seed>/<folder>/viewcrafter_params_log.csv
for log in sorted(glob(os.path.join(REPO, 'Generatedviews_viewcrafter', 'seed*', '*', 'viewcrafter_params_log.csv'))):
    d = os.path.dirname(log); rel = os.path.relpath(d, REPO)
    m = re.match(r'Generatedviews_viewcrafter/seed(\d+)/(\w+?)_(query|ref)_(\d+)_(zero|low|mid|high)$', rel)
    if not m:
        print('skip', rel); continue
    seed, ds, side, n, mag = m.groups()
    with open(log, newline='') as f:
        for r in csv.DictReader(f):
            if not os.path.exists(os.path.join(d, r['out_file'])):
                print('WARNING params row without file:', rel, r['out_file']); continue
            rows.append(dict(dataset=ds, side=side, N=n, magnitude=mag, generator='viewcrafter', synth_seed=seed, sel_seed=seed,
                             path=os.path.join(rel, r['out_file']), source_stem=r['source_stem'], ele_deg=r['ele_deg'], azi_deg=r['azi_deg'],
                             radius=r['radius'], mask_fraction='', warped_path=''))
rows.sort(key=lambda r: (r['generator'], int(r['synth_seed']), r['dataset'], r['side'], r['magnitude'], r['path']))
from collections import Counter
print('rows per generator:', dict(Counter(r['generator'] for r in rows)))
out = os.path.join(REPO, 'manifests', 'generated.csv')
tmp = f'{out}.tmp{os.getpid()}'
with open(tmp, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
os.replace(tmp, out)
print(f'wrote {len(rows)} rows -> {out}')
