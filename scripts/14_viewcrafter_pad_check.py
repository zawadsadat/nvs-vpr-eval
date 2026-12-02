#!/usr/bin/env python
"""Pad check for the ViewCrafter runner -> results/viewcrafter_pad_check.jpg.

For each dataset given (default Corridor, SFU): the first selected query source (seed 1) shown as
source | ViewCrafter zero | ViewCrafter mid, with the saved view's size, the share of pure-black pixels in the view
vs the source (canvas check: must be 0 % beyond what the source itself has), and the logged d_r / depths.
"""
import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import datasets

H = 300


def font(size=14, bold=False):
    try:
        import matplotlib
        return ImageFont.truetype(os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf', 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'), size)
    except Exception:
        return ImageFont.load_default()


def black_frac(im, thr=8):
    a = np.asarray(im.convert('RGB'))
    return float((a.max(2) < thr).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['Corridor', 'SFU'])
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(REPO, 'results', 'viewcrafter_pad_check.jpg'))
    a = ap.parse_args()
    tiles = []
    for ds in a.datasets:
        sp = datasets.load(ds); look = dict(zip(sp.query_stems, sp.query_paths))
        ims, labs = [], []
        src_im = None
        for mag in ['zero', 'mid']:
            d = os.path.join(REPO, 'Generatedviews_viewcrafter', f'seed{a.seed}', f'{ds}_query_{a.n}_{mag}')
            rows = list(csv.DictReader(open(os.path.join(d, 'viewcrafter_params_log.csv'))))
            r = rows[0]
            view = Image.open(os.path.join(d, r['out_file'])).convert('RGB')
            if src_im is None:
                src_im = Image.open(look[r['source_stem']]).convert('RGB')
                ims.append(src_im); labs.append(f'source {src_im.size[0]}x{src_im.size[1]}, black {100 * black_frac(src_im):.1f} %')
            ims.append(view)
            labs.append(f"{mag}: {view.size[0]}x{view.size[1]}, black {100 * black_frac(view):.1f} %, ele {r['ele_deg']} r {r['radius']} -> d_theta {r['d_theta']} d_r {r['d_r']} "
                        f"(D_zoe {r['D_zoe']} m, D_centre {r['D_centre']}), pad {r['pad_box']}, {r['seconds_per_view']} s, {r['peak_vram_gb']} GB")
            print(f"{ds} {mag}: view {view.size} (source {src_im.size}), black {100 * black_frac(view):.2f} % vs source {100 * black_frac(src_im):.2f} %")
        th = [im.resize((int(round(im.width * H / im.height)), H), Image.BILINEAR) for im in ims]
        w = sum(t.width for t in th) + 2 * 8
        tile = Image.new('RGB', (w, H + 86), 'white'); dr = ImageDraw.Draw(tile)
        dr.text((2, 2), f'{ds} query seed {a.seed}, source {rows[0]["source_stem"]}: source | ViewCrafter zero | ViewCrafter mid', fill='black', font=font(15, True))
        x = 0
        for t, lab in zip(th, labs):
            tile.paste(t, (x, 24)); x += t.width + 8
        for i, lab in enumerate(labs):
            dr.text((2, H + 28 + 18 * i), lab, fill='black', font=font(12))
        tiles.append(tile)
    W = max(t.width for t in tiles); sheet = Image.new('RGB', (W, sum(t.height for t in tiles)), 'white'); y = 0
    for t in tiles:
        sheet.paste(t, (0, y)); y += t.height
    sheet.save(a.out, quality=90); print('wrote', a.out)


if __name__ == '__main__':
    main()
