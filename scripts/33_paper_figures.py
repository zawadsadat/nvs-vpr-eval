#!/usr/bin/env python
"""Paper versions of the four image figures -> paper_figures/fig_{examples,failures,successes,disagreement}.png (300 dpi).

Same views as figures/ladder_examples, gallery_failures, gallery_successes, gallery_descriptor_disagreement: the
selection code of scripts/12_galleries.py is replicated statement by statement (same rngs, same order). Only the
rendering differs: no figure title, no row headings, no seed / index / file name / mask / d_self text. Column headers
only on fig_examples. Above each gallery pair: dataset name and identity / small / medium / large. Outcome strip kept
(green = view correct, red = wrong, dot = source also wrong), descriptor order SAD ... SALAD. Serif font, white background.
CPU only, cached results only."""
import importlib.util, os, random, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); os.chdir(REPO)
spec = importlib.util.spec_from_file_location('gal', os.path.join(REPO, 'scripts', '12_galleries.py')); gal = importlib.util.module_from_spec(spec); spec.loader.exec_module(gal)
from nvsvpr import DATASETS, DESCRIPTORS
import matplotlib
OUT = os.path.join(REPO, 'paper_figures'); os.makedirs(OUT, exist_ok=True)
FD = os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf')
serif = lambda s, bold=False: ImageFont.truetype(os.path.join(FD, 'DejaVuSerif-Bold.ttf' if bold else 'DejaVuSerif.ttf'), s)
MAGWORD = {'zero': 'identity', 'low': 'small', 'mid': 'medium', 'high': 'large'}
STRIP = [('SAD', 'SAD'), ('AlexNet', 'AlexNet'), ('HDC-DELF', 'HDC-DELF'), ('NetVLAD', 'NetVLAD'), ('PatchNetVLAD', 'PatchNV'), ('CosPlace', 'CosPlace'),
         ('EigenPlaces', 'EigenPl.'), ('MixVPR', 'MixVPR'), ('SALAD', 'SALAD')]
IH, GAP, PAD = 300, 8, 28


def select():
    """verbatim selection logic of 12_galleries.main()"""
    rng = gal.rng
    V = gal.collect(); VP = gal.collect(['Pitts30k']); rng_p = random.Random(20261119)
    cand = [v for v in V if v['n_fail_src_ok'] >= 5 and v['mag'] != 'zero']; cand0 = [v for v in V if v['n_fail_src_ok'] >= 5 and v['mag'] == 'zero']
    used = set()

    def take(seq, k):
        out = []
        for v in seq:
            key = (v['ds'], v['mag'], v['seed'], v['idx'])
            if key in used:
                continue
            used.add(key); out.append(v)
            if len(out) == k:
                break
        return out
    g1 = take(sorted(cand, key=lambda v: -v['mask']), 4); g2 = take(sorted(cand0, key=lambda v: -v['dself']), 4); g3 = take(sorted(cand, key=lambda v: -(v['n_hom'] - v['n_ok'])), 4)
    pc = [v for v in VP if v['n_fail_src_ok'] >= 5 and v['mag'] != 'zero']; pc0 = [v for v in VP if v['n_fail_src_ok'] >= 5 and v['mag'] == 'zero']
    g4 = sorted(pc, key=lambda v: -v['mask'])[:2] + sorted(pc0, key=lambda v: -v['dself'])[:2]
    if len(g4) < 4:
        g4 += [v for v in sorted(pc, key=lambda v: -(v['n_hom'] - v['n_ok'])) if v not in g4][:4 - len(g4)]
    fails = [g for g in (g1, g2, g3, g4) if g]      # one row per selection group (a group may have fewer than 4 qualifying views)
    succ = [v for v in V if v['mag'] == 'high' and v['n_ok'] == 9]
    V = [v for v in V if v['mag'] != 'zero']
    pick = []
    for ds in DATASETS:
        c = [v for v in succ if v['ds'] == ds]
        if c:
            pick.append(rng.choice(c))
    rest = [v for v in succ if v not in pick]
    while len(pick) < 6 and rest:
        pick.append(rest.pop(rng.randrange(len(rest))))
    sp_ = [v for v in VP if v['mag'] == 'high' and v['n_ok'] == 9]
    pick += rng_p.sample(sp_, min(3, len(sp_)))
    succs = pick
    dis = [v for v in V if v['n_ok'] >= 4 and 9 - v['n_ok'] >= 4]
    pick = []
    for ds in DATASETS:
        c = [v for v in dis if v['ds'] == ds]
        if c:
            pick.append(rng.choice(c))
    rest = [v for v in dis if v not in pick]
    while len(pick) < 6 and rest:
        pick.append(rest.pop(rng.randrange(len(rest))))
    ladder = []
    for ds in ['GardensPoint', 'Corridor', 'SFU', 'Pitts30k']:
        c = sorted([v for v in (VP if ds == 'Pitts30k' else V) if v['ds'] == ds and v['mag'] == 'high' and v['seed'] == 1], key=lambda v: v['mask'])
        ladder.append(c[len(c) // 2])
    return ladder, fails, succs, pick


def load(p, h=None):
    h = h or IH
    im = Image.open(p).convert('RGB'); return im.resize((int(round(im.width * h / im.height)), h), Image.LANCZOS)


def strip(v, w):
    cell = w // 9; h_box = 22
    fs = 14
    while fs > 8 and max(serif(fs).getlength(lab) for _, lab in STRIP) > cell - 4:
        fs -= 1
    img = Image.new('RGB', (w, h_box + fs + 10), 'white'); d = ImageDraw.Draw(img)
    for j, (desc, lab) in enumerate(STRIP):
        k = DESCRIPTORS.index(desc); ok = bool(v['syn'][k]); x0 = j * cell
        d.rectangle([x0 + 1, 0, x0 + cell - 2, h_box], fill=(60, 160, 70) if ok else (200, 60, 50))
        mark = '✓' if ok else '✗'; f = ImageFont.truetype(os.path.join(FD, 'DejaVuSans-Bold.ttf'), 18)      # tick / cross glyphs
        d.text((x0 + cell / 2 - f.getlength(mark) / 2 - (5 if not v['src'][k] else 0), 2), mark, fill='white', font=f)
        if not v['src'][k]:
            d.ellipse([x0 + cell / 2 + 9, 10, x0 + cell / 2 + 15, 16], fill='white')                         # source also wrong
        d.text((x0 + cell / 2 - serif(fs).getlength(lab) / 2, h_box + 4), lab, fill='black', font=serif(fs))
    return img


MAXW, GX, GY, IGAP = 2600, 14, 14, 4


def pair_tile(v, h):
    a, b = load(v['src_path'], h), load(v['path'], h); w = a.width + b.width + IGAP; s = strip(v, w)
    fs = max(13, min(20, h // 11)); pad = fs + 8
    t = Image.new('RGB', (w, pad + h + 4 + s.height), 'white'); d = ImageDraw.Draw(t)
    d.text((0, 2), f"{v['ds']}, {MAGWORD[v['mag']]}", fill='black', font=serif(fs, True))
    t.paste(a, (0, pad)); t.paste(b, (a.width + IGAP, pad)); t.paste(s, (0, pad + h + 4))
    return t


def save(img, name):
    p = os.path.join(OUT, name); img.save(p, dpi=(300, 300)); print('wrote', p, img.size)


def grid(views, ncol, name):
    """Equal pair height for the whole figure; pairs packed side by side with a fixed small gap (no column grid, so no
    empty space between columns); the height is the largest (<= IH) for which the widest row fits in MAXW pixels."""
    from PIL import Image as _I
    asp = lambda v: sum(_I.open(p).size[0] / _I.open(p).size[1] for p in (v['src_path'], v['path']))
    rows = views if views and isinstance(views[0], list) else [views[i:i + ncol] for i in range(0, len(views), ncol)]
    h = IH
    while max(sum(int(round(asp(v) * h)) + IGAP for v in r) + (len(r) - 1) * GX for r in rows) > MAXW:
        h -= 2
    tiles = [[pair_tile(v, h) for v in r] for r in rows]
    W = max(sum(t.width for t in r) + (len(r) - 1) * GX for r in tiles); TH_ = max(t.height for r in tiles for t in r)
    img = Image.new('RGB', (W, len(tiles) * TH_ + (len(tiles) - 1) * GY), 'white')
    for i, r in enumerate(tiles):
        x = 0
        for t in r:
            img.paste(t, (x, i * (TH_ + GY))); x += t.width + GX
    assert img.width <= MAXW, img.width
    save(img, name)


def examples(ladder):
    rows = [[load(p) for p in (v['src_path'], v['hpath'], v['wpath'], v['path'])] for v in ladder]
    cw = max(im.width for r in rows for im in r); gx, gy, top = 10, 10, 40
    img = Image.new('RGB', (4 * cw + 3 * gx, top + len(rows) * IH + (len(rows) - 1) * gy), 'white'); d = ImageDraw.Draw(img); f = serif(26, True)
    for c, lab in enumerate(['Source', 'Homography', 'Depth warp', 'GenWarp']):
        d.text((c * (cw + gx) + cw / 2 - f.getlength(lab) / 2, 4), lab, fill='black', font=f)
    for r, ims in enumerate(rows):
        for c, im in enumerate(ims):
            img.paste(im, (c * (cw + gx) + (cw - im.width) // 2, top + r * (IH + gy)))
    save(img, 'fig_examples.png')


if __name__ == '__main__':
    ladder, fails, succs, dis = select()
    key = lambda v: (v['ds'], v['mag'], v['seed'], v['idx'])
    print('examples:', [key(v) for v in ladder]); print('failures:', [[key(v) for v in g] for g in fails]); print('successes:', [key(v) for v in succs]); print('disagreement:', [key(v) for v in dis])
    if '--galleries-only' not in sys.argv:
        examples(ladder)
    grid(fails, 4, 'fig_failures.png'); grid(succs, 3, 'fig_successes.png'); grid(dis, 3, 'fig_disagreement.png')
