#!/usr/bin/env python
"""Smoke sheet for the ViewCrafter runner -> results/viewcrafter_smoke.jpg.

One row per generated view in Generatedviews_viewcrafter/seed<seed>/<folder>/: source | GenWarp view (same source,
same (ele, r), from Generatedviews/seed<seed>/<folder>) | ViewCrafter view, annotated with ele / r, D_centre, d_r,
seconds and peak VRAM from viewcrafter_params_log.csv.

  python scripts/13_viewcrafter_smoke_sheet.py [--folder GardensPoint_query_100_mid] [--seed 1] [--out results/viewcrafter_smoke.jpg]
"""
import argparse
import csv
import os
import sys

from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import datasets

H = 260


def font(size=14, bold=False):
    try:
        import matplotlib
        return ImageFont.truetype(os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf', 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'), size)
    except Exception:
        return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folder', default='GardensPoint_query_100_mid')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(REPO, 'results', 'viewcrafter_smoke.jpg'))
    a = ap.parse_args()
    vc_dir = os.path.join(REPO, 'Generatedviews_viewcrafter', f'seed{a.seed}', a.folder)
    gw_dir = os.path.join(REPO, 'Generatedviews', f'seed{a.seed}', a.folder)
    rows = list(csv.DictReader(open(os.path.join(vc_dir, 'viewcrafter_params_log.csv'))))
    ds, side = a.folder.split('_')[0], a.folder.split('_')[1]
    sp = datasets.load(ds)
    stems, paths = (sp.query_stems, sp.query_paths) if side == 'query' else (sp.ref_stems, sp.ref_paths)
    look = dict(zip(stems, paths))
    tiles = []
    for r in rows:
        src = Image.open(look[r['source_stem']]).convert('RGB')
        gw = Image.open(os.path.join(gw_dir, r['out_file'])).convert('RGB') if os.path.exists(os.path.join(gw_dir, r['out_file'])) else Image.new('RGB', src.size, 'grey')
        vc = Image.open(os.path.join(vc_dir, r['out_file'])).convert('RGB')
        ims = [im.resize((int(round(im.width * H / im.height)), H), Image.BILINEAR) for im in (src, gw, vc)]
        w = sum(im.width for im in ims) + 2 * 8
        t = Image.new('RGB', (w, H + 44), 'white'); d = ImageDraw.Draw(t)
        d.text((2, 2), f"#{r['idx']} {r['source_stem']}  ele {r['ele_deg']}°, r {r['radius']} m  →  ViewCrafter d_theta {r['d_theta']}, d_phi {r['d_phi']}, "
                       f"d_r {r['d_r']} (D_centre {r['D_centre']}); {r['seconds_per_view']} s, peak {r['peak_vram_gb']} GB, {r['precision']}, {r['steps']} steps, frame {r['frame_index']}",
               fill='black', font=font(13, True))
        x = 0
        for im, lab in zip(ims, ['source', 'GenWarp', 'ViewCrafter']):
            t.paste(im, (x, 22)); d.text((x + 4, H + 24), lab, fill='black', font=font(14, True)); x += im.width + 8
        tiles.append(t)
    W = max(t.width for t in tiles); sheet = Image.new('RGB', (W, sum(t.height for t in tiles) + 30), 'white')
    ImageDraw.Draw(sheet).text((4, 6), f'ViewCrafter smoke test: {a.folder} seed {a.seed} — source | GenWarp | ViewCrafter (same source, same ele / r)', fill='black', font=font(16, True))
    y = 30
    for t in tiles:
        sheet.paste(t, (0, y)); y += t.height
    sheet.save(a.out, quality=90)
    print('wrote', a.out, f'({len(tiles)} rows)')


if __name__ == '__main__':
    main()
