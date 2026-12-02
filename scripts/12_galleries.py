#!/usr/bin/env python
"""Qualitative galleries -> figures/*.png and *.pdf.

Per query-side GenWarp view (seeds 1-3, low/mid/high, n = 100): correctness under the 9 descriptors from the
synth_only rank files (rank == 1) and of its source (source_rank == 1); mask_fraction from the manifest; d_self =
CosPlace cosine distance source -> view; homography correctness from the homography rank files of the same
(dataset, magnitude, seed) set (same sources, same order).

(a) gallery_failures.png: 12 views that fail under >= 5 descriptors whose source succeeds (per descriptor:
    source correct & view wrong), 4 each by: highest mask_fraction (disocclusion fill); highest d_self with
    mask_fraction < 0.05 (re-rendering drift); largest homography-minus-genwarp count of correct descriptors
    (geometric). Tile: source | synthetic, dataset/magnitude/seed/idx and a 9-cell tick/cross strip.
(b) gallery_successes.png: 6 views correct under all 9 descriptors at high magnitude (one per dataset + 1).
(c) gallery_descriptor_disagreement.png: 6 views correct under >= 4 and wrong under >= 4 descriptors.
(d) ladder_examples.png: one source each from GardensPoint, Corridor, SFU at high: source | homography |
    warp_only | genwarp.
"""
import csv
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DATASETS, DESCRIPTORS, MAGNITUDES, datasets, features, gen_n
from nvsvpr.synth import manifest as man

FIG = os.path.join(REPO, 'figures')
RANKS = os.path.join(REPO, 'results', 'ranks')
SHORT = {'HDC-DELF': 'HDC', 'AlexNet': 'Alex', 'NetVLAD': 'NetV', 'PatchNetVLAD': 'PNV', 'CosPlace': 'CosP', 'EigenPlaces': 'Eigen',
         'SAD': 'SAD', 'MixVPR': 'MixV', 'SALAD': 'SALAD'}
TH = 200          # tile image height
rng = random.Random(7)


def font(size=15, bold=False):
    try:
        import matplotlib
        name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
        return ImageFont.truetype(os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf', name), size)
    except Exception:
        return ImageFont.load_default()


def read_ranks(ds, d, gen, mag, s):
    p = os.path.join(RANKS, f'{ds}__{d}__query__synth_only__{gen}__{mag}__s{s}__n{gen_n(gen, ds)}.csv')
    rk = list(csv.DictReader(open(p, newline='')))
    r = np.array([int(x['rank']) if x['rank'] else 10 ** 6 for x in rk]); sr = np.array([int(x['source_rank']) if x['source_rank'] else -1 for x in rk])   # '' = source has no positive under the gt_convention
    return r == 1, sr == 1


def collect(dss=DATASETS):
    V = []
    for ds in dss:
        n = gen_n('genwarp', ds)
        sp = datasets.load(ds)
        qidx = {s: i for i, s in enumerate(sp.query_stems)}
        Fq = features.load_cached(ds, 'CosPlace', 'real_query'); Fq = Fq / np.linalg.norm(Fq, axis=1, keepdims=True)
        for mag in ['zero'] + list(MAGNITUDES):
            for s in (1, 2, 3):
                rows = man.load_rows(ds, 'query', mag, s, n, 'genwarp')
                hrows = man.load_rows(ds, 'query', mag, s, n, 'homography'); wrows = man.load_rows(ds, 'query', mag, s, n, 'warp_only')
                Fs = features.load_cached(ds, 'CosPlace', features.synth_set_id('genwarp', 'query', mag, s, ds)); Fs = Fs / np.linalg.norm(Fs, axis=1, keepdims=True)
                qi = np.array([qidx[r.source_stem] for r in rows])
                dself = 1 - np.sum(Fq[qi] * Fs, axis=1)
                ok = {d: read_ranks(ds, d, 'genwarp', mag, s) for d in DESCRIPTORS}
                hok = {d: read_ranks(ds, d, 'homography', mag, s)[0] for d in DESCRIPTORS}
                for i, r in enumerate(rows):
                    syn = np.array([ok[d][0][i] for d in DESCRIPTORS]); src = np.array([ok[d][1][i] for d in DESCRIPTORS]); hom = np.array([hok[d][i] for d in DESCRIPTORS])
                    V.append(dict(ds=ds, mag=mag, seed=s, idx=i + 1, stem=r.source_stem if not r.source_stem.startswith('@') else 'pano ' + r.source_stem.split('@')[7] + ' view ' + r.source_stem.split('@')[8], src_path=sp.query_paths[qi[i]], path=r.path,
                                  hpath=hrows[i].path, wpath=wrows[i].path, mask=float(r.mask_fraction) if r.mask_fraction else np.nan,
                                  dself=float(dself[i]), syn=syn, src=src, hom=hom,
                                  n_fail_src_ok=int(np.sum(src & ~syn)), n_ok=int(syn.sum()), n_hom=int(hom.sum())))
    return V


def strip(v, w):
    """9-cell tick/cross strip: green = correct, red = wrong (for the synthetic view); small marker if the source is wrong too."""
    cell = w // 9; img = Image.new('RGB', (cell * 9, 34), 'white'); d = ImageDraw.Draw(img); f = font(11)
    for j, desc in enumerate(DESCRIPTORS):
        col = (60, 160, 70) if v['syn'][j] else (200, 60, 50)
        d.rectangle([j * cell + 1, 0, (j + 1) * cell - 2, 18], fill=col)
        d.text((j * cell + 4, 2), '✓' if v['syn'][j] else '✗', fill='white', font=font(13, True))
        if not v['src'][j]:
            d.text((j * cell + cell - 14, 2), '·', fill='white', font=font(13, True))   # source wrong as well
        d.text((j * cell + 2, 20), SHORT[desc], fill='black', font=f)
    return img


def tile(v, extra=''):
    ims = [Image.open(v['src_path']).convert('RGB'), Image.open(v['path']).convert('RGB')]
    ims = [im.resize((int(round(im.width * TH / im.height)), TH), Image.BILINEAR) for im in ims]
    w = ims[0].width + ims[1].width + 6
    t = Image.new('RGB', (w, TH + 22 + 36), 'white'); d = ImageDraw.Draw(t)
    d.text((2, 2), f"{v['ds']} / {v['mag']} / seed {v['seed']} / #{v['idx']} {v['stem']}  {extra}", fill='black', font=font(13, True))
    t.paste(ims[0], (0, 22)); t.paste(ims[1], (ims[0].width + 6, 22))
    t.paste(strip(v, w), (0, TH + 24))
    return t


def grid(tiles, ncol, title, out, group_labels=None, per_group=None):
    f_t = font(18, True)
    tw = max(t.width for t in tiles); th = max(t.height for t in tiles); gap = 14
    nrow = (len(tiles) + ncol - 1) // ncol
    extra = 30 if group_labels else 0
    img = Image.new('RGB', (ncol * (tw + gap) + gap, 40 + nrow * (th + gap + extra) + gap), 'white'); d = ImageDraw.Draw(img)
    d.text((gap, 10), title, fill='black', font=f_t)
    for i, t in enumerate(tiles):
        r, c = divmod(i, ncol); y = 40 + r * (th + gap + extra)
        if group_labels and per_group and i % per_group == 0:
            d.text((gap, y + 4), group_labels[i // per_group], fill=(30, 30, 120), font=font(15, True))
        img.paste(t, (gap + c * (tw + gap), y + extra))
    img.save(out + '.png'); img.convert('RGB').save(out + '.pdf', 'PDF', resolution=100)
    print('wrote', out + '.png/.pdf', f'({len(tiles)} tiles)')


def main():
    os.makedirs(FIG, exist_ok=True)
    V = collect()
    print(f'{len(V)} query-side GenWarp views collected')
    HAVE_P = os.path.exists(os.path.join(RANKS, 'Pitts30k__SALAD__query__synth_only__homography__high__s3__n1000.csv'))
    VP = collect(['Pitts30k']) if HAVE_P else []
    rng_p = random.Random(20261119)
    print(f'{len(VP)} Pitts30k views collected')
    # (a) failures
    cand = [v for v in V if v['n_fail_src_ok'] >= 5 and v['mag'] != 'zero']
    cand0 = [v for v in V if v['n_fail_src_ok'] >= 5 and v['mag'] == 'zero']
    print(f'(a) candidates failing under >=5 descriptors with source correct: {len(cand)} (low/mid/high), {len(cand0)} at zero pose')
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
    g1 = take(sorted(cand, key=lambda v: -v['mask']), 4)
    g2 = take(sorted(cand0, key=lambda v: -v['dself']), 4)        # re-rendering drift: zero pose, mask_fraction = 0 by construction
    g3 = take(sorted(cand, key=lambda v: -(v['n_hom'] - v['n_ok'])), 4)
    blank = lambda k: [Image.new('RGB', (10, 10), 'white')] * k        # a group may have fewer than 4 qualifying views: keep one row per group
    tiles = [tile(v, f"mask {v['mask']:.2f}") for v in g1] + blank(4 - len(g1)) + [tile(v, f"d_self {v['dself']:.2f} (zero pose)") for v in g2] + blank(4 - len(g2)) + \
            [tile(v, f"homography {v['n_hom']}/9 vs genwarp {v['n_ok']}/9") for v in g3] + blank(4 - len(g3))
    labels = ['highest mask_fraction (disocclusion fill)', 'zero pose (identical camera, mask_fraction = 0): highest CosPlace d_self (re-rendering drift)',
              'largest homography-vs-GenWarp disagreement (geometric)']
    if VP:
        pc = [v for v in VP if v['n_fail_src_ok'] >= 5 and v['mag'] != 'zero']; pc0 = [v for v in VP if v['n_fail_src_ok'] >= 5 and v['mag'] == 'zero']
        print(f'(a) Pitts30k candidates: {len(pc)} (low/mid/high), {len(pc0)} at zero pose')
        g4 = sorted(pc, key=lambda v: -v['mask'])[:2] + sorted(pc0, key=lambda v: -v['dself'])[:2]
        if len(g4) < 4:
            g4 += [v for v in sorted(pc, key=lambda v: -(v['n_hom'] - v['n_ok'])) if v not in g4][:4 - len(g4)]
        tiles += [tile(v, (f"d_self {v['dself']:.2f} (zero pose)" if v['mag'] == 'zero' else f"mask {v['mask']:.2f}, homography {v['n_hom']}/9 vs genwarp {v['n_ok']}/9")) for v in g4]
        labels.append('Pitts30k: highest mask_fraction' + (' and zero-pose re-rendering drift' if pc0 else ' and largest homography-vs-GenWarp disagreement (no zero-pose view fails under ≥5 descriptors on Pitts30k)'))
        print('   (a) Pitts30k tiles:', [(v['mag'], v['seed'], v['idx'], round(v['mask'], 2), round(v['dself'], 2), v['n_ok']) for v in g4])
    grid(tiles, 4, 'GenWarp failures (view wrong under ≥5 of 9 descriptors whose source is correct): source | synthetic; strip = synthetic ✓/✗ per descriptor (· = source also wrong)',
         os.path.join(FIG, 'gallery_failures'), labels, 4)
    print('   (a) groups:', [(v['ds'], v['mag'], v['seed'], v['idx'], round(v['mask'], 2), round(v['dself'], 2), v['n_ok'], v['n_hom']) for v in g1 + g2 + g3])
    # (b) successes at high
    succ = [v for v in V if v['mag'] == 'high' and v['n_ok'] == 9]
    V = [v for v in V if v['mag'] != 'zero']       # (b)-(d) use low/mid/high only
    print(f'(b) views correct under all 9 at high: {len(succ)} of {sum(1 for v in V if v["mag"] == "high")}')
    pick = []
    for ds in DATASETS:
        c = [v for v in succ if v['ds'] == ds]
        if c:
            pick.append(rng.choice(c))
    rest = [v for v in succ if v not in pick]
    while len(pick) < 6 and rest:
        pick.append(rest.pop(rng.randrange(len(rest))))
    if VP:
        sp_ = [v for v in VP if v['mag'] == 'high' and v['n_ok'] == 9]
        print(f'(b) Pitts30k views correct under all 9 at high: {len(sp_)} of {sum(1 for v in VP if v["mag"] == "high")}')
        pick += rng_p.sample(sp_, min(3, len(sp_)))
    grid([tile(v, f"mask {v['mask']:.2f}") for v in pick], 3, 'GenWarp successes at high magnitude: correct under all 9 descriptors (source | synthetic)', os.path.join(FIG, 'gallery_successes'))
    # (c) disagreement
    dis = [v for v in V if v['n_ok'] >= 4 and 9 - v['n_ok'] >= 4]
    print(f'(c) views correct under >=4 and wrong under >=4 descriptors: {len(dis)}')
    pick = []
    for ds in DATASETS:
        c = [v for v in dis if v['ds'] == ds]
        if c:
            pick.append(rng.choice(c))
    rest = [v for v in dis if v not in pick]
    while len(pick) < 6 and rest:
        pick.append(rest.pop(rng.randrange(len(rest))))
    grid([tile(v, f"{v['n_ok']}/9 correct, mask {v['mask']:.2f}") for v in pick], 3, 'Descriptor disagreement: correct under ≥4 and wrong under ≥4 of 9 descriptors (source | synthetic)',
         os.path.join(FIG, 'gallery_descriptor_disagreement'))
    # (d) ladder examples: median-mask high view of seed 1 per dataset
    tiles = []
    for ds in ['GardensPoint', 'Corridor', 'SFU'] + (['Pitts30k'] if VP else []):
        c = sorted([v for v in (VP if ds == 'Pitts30k' else V) if v['ds'] == ds and v['mag'] == 'high' and v['seed'] == 1], key=lambda v: v['mask'])
        v = c[len(c) // 2]
        ims = [Image.open(p).convert('RGB') for p in (v['src_path'], v['hpath'], v['wpath'], v['path'])]
        ims = [im.resize((int(round(im.width * 240 / im.height)), 240), Image.BILINEAR) for im in ims]
        w = sum(im.width for im in ims) + 3 * 6
        t = Image.new('RGB', (w, 240 + 44), 'white'); d = ImageDraw.Draw(t)
        d.text((2, 2), f"{ds} / high / seed 1 / #{v['idx']} {v['stem']}   ele {os.path.basename(v['path']).split('_ele')[1].split('_r')[0]}°, r {os.path.basename(v['path']).split('_r')[1][:4]} m, mask_fraction {v['mask']:.2f}; "
               f"correct under {v['n_hom']}/9 (homography), {v['n_ok']}/9 (GenWarp)", fill='black', font=font(13, True))
        x = 0
        for im, lab in zip(ims, ['source', 'homography', 'warp_only', 'genwarp']):
            t.paste(im, (x, 22)); d.text((x + 4, 240 + 24), lab, fill='black', font=font(14, True)); x += im.width + 6
        tiles.append(t)
    grid(tiles, 1, 'Ladder at high magnitude: source | planar homography | depth warp only | GenWarp (same pose)', os.path.join(FIG, 'ladder_examples'))


if __name__ == '__main__':
    main()
