#!/usr/bin/env python
"""FIGURE (2026-11-23): paper_figures/fig_controls.png (300 dpi, <= 2600 px wide). Same four sources as fig_examples (seed 1, high,
median-mask GenWarp view of GardensPoint, Corridor, SFU, Pitts30k). Block 1 (high magnitude): Source | Homography | Homography,
inpainted | Depth warp | Depth warp, inpainted | GenWarp. Block 2 (identity pose, same sources): Source | Resize only | VAE round-trip |
GenWarp. Column headers only; serif; white background. CPU."""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import datasets, gen_n
from nvsvpr.synth import manifest as man
import matplotlib

FD = os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf')
serif = lambda s: ImageFont.truetype(os.path.join(FD, 'DejaVuSerif-Bold.ttf'), s)
MAXW, GX, GY, TOP, BLOCKGAP = 2600, 8, 8, 44, 36
EXPECT = {'GardensPoint': 86, 'Corridor': 84, 'SFU': 2, 'Pitts30k': 144}     # idx of the fig_examples views (seed 1, high)


def pick(ds):
    rows = man.load_rows(ds, 'query', 'high', 1, gen_n('genwarp', ds), 'genwarp')
    order = sorted(range(len(rows)), key=lambda i: rows[i].mask_fraction)          # stable, as in 12_galleries / 33_paper_figures
    i = order[len(order) // 2]
    assert i + 1 == EXPECT[ds], (ds, i + 1)
    return rows[i]


def by_stem(ds, gen, mag, stem):
    return next(r for r in man.load_rows(ds, 'query', mag, 1, gen_n(gen, ds), gen) if r.source_stem == stem)


def main():
    blocks = [[], []]
    for ds in EXPECT:
        sp = datasets.load(ds); src = dict(zip(sp.query_stems, sp.query_paths))[pick(ds).source_stem]; st = pick(ds).source_stem
        g = by_stem(ds, 'genwarp', 'high', st)
        blocks[0].append([src, by_stem(ds, 'homography_512', 'high', st).path, by_stem(ds, 'homography_512_inpaint', 'high', st).path,
                          g.warped_path, by_stem(ds, 'warp_inpaint', 'high', st).path, g.path])
        blocks[1].append([src, by_stem(ds, 'resize_only', 'zero', st).path, by_stem(ds, 'vae_roundtrip', 'zero', st).path, by_stem(ds, 'genwarp', 'zero', st).path])
    heads = [['Source', 'Homography', 'Homography, inpainted', 'Depth warp', 'Depth warp, inpainted', 'GenWarp'],
             ['Source', 'Resize only', 'VAE round-trip', 'GenWarp']]
    cw = (MAXW - 5 * GX) // 6; f = serif(24); parts = []
    for b, rows in enumerate(blocks):
        ims = [[Image.open(p).convert('RGB') for p in r] for r in rows]
        ims = [[im.resize((cw, int(round(im.height * cw / im.width))), Image.LANCZOS) for im in r] for r in ims]
        hs = [max(im.height for im in r) for r in ims]; ncol = len(heads[b])
        W = ncol * cw + (ncol - 1) * GX; img = Image.new('RGB', (W, TOP + sum(hs) + (len(hs) - 1) * GY), 'white'); d = ImageDraw.Draw(img)
        for c, lab in enumerate(heads[b]):
            d.text((c * (cw + GX) + cw / 2 - f.getlength(lab) / 2, 8), lab, fill='black', font=f)
        y = TOP
        for r, h in zip(ims, hs):
            for c, im in enumerate(r):
                img.paste(im, (c * (cw + GX), y + (h - im.height) // 2))
            y += h + GY
        parts.append(img)
    W = max(p.width for p in parts); out = Image.new('RGB', (W, sum(p.height for p in parts) + BLOCKGAP), 'white')
    out.paste(parts[0], (0, 0)); out.paste(parts[1], (0, parts[0].height + BLOCKGAP))
    assert out.width <= MAXW
    p = os.path.join(REPO, 'paper_figures', 'fig_controls.png'); out.save(p, dpi=(300, 300)); print('wrote', p, out.size)


if __name__ == '__main__':
    main()
