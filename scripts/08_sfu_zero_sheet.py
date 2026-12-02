#!/usr/bin/env python
"""Qualitative sheet for the SFU zero-pose control -> results/sfu_zero_examples.jpg.

Pools the SFU query-side zero-pose GenWarp re-renders of seeds 1-3, computes the CosPlace and HDC-DELF
cosine distance between each source and its own re-render (d_self, same definition as 07_invariance.py), and
shows the 6 sources with the largest and the 6 with the smallest CosPlace d_self (distinct sources), one row per
source: source | zero-pose re-render, annotated with both distances.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import datasets, features
from nvsvpr.synth import manifest as man

OUT = os.path.join(REPO, 'results', 'sfu_zero_examples.jpg')
DS, SEEDS, K, H = 'SFU', [1, 2, 3], 6, 240


def cosd(A, B):
    An = A / np.linalg.norm(A, axis=1, keepdims=True); Bn = B / np.linalg.norm(B, axis=1, keepdims=True)
    return 1.0 - np.sum(An * Bn, axis=1)


def main():
    split = datasets.load(DS)
    qidx = {s: i for i, s in enumerate(split.query_stems)}
    F = {d: features.load_cached(DS, d, 'real_query') for d in ('CosPlace', 'HDC-DELF')}
    items = []   # (d_cos, d_hdc, seed, stem, src_path, synth_path)
    for seed in SEEDS:
        try:
            rows = man.load_rows(DS, 'query', 'zero', seed, 100, 'genwarp')
        except (FileNotFoundError, ValueError) as e:
            print(f'seed {seed}: {e}'); continue
        sid = features.synth_set_id('genwarp', 'query', 'zero', seed)
        Fs = {d: features.load_cached(DS, d, sid) for d in F}
        if any(v is None for v in Fs.values()):
            print(f'seed {seed}: features missing, skipped'); continue
        qi = np.array([qidx[r.source_stem] for r in rows])
        dc, dh = cosd(F['CosPlace'][qi], Fs['CosPlace']), cosd(F['HDC-DELF'][qi], Fs['HDC-DELF'])
        for r, q, a, b in zip(rows, qi, dc, dh):
            items.append((float(a), float(b), seed, r.source_stem, split.query_paths[q], os.path.join(REPO, r.path)))
    print(f'{len(items)} (seed, source) items pooled; CosPlace d_self mean {np.mean([i[0] for i in items]):.3f}, '
          f'median {np.median([i[0] for i in items]):.3f}, HDC-DELF mean {np.mean([i[1] for i in items]):.3f}')
    items.sort(key=lambda t: -t[0])

    def pick(seq):
        out, seen = [], set()
        for it in seq:
            if it[3] in seen:
                continue
            seen.add(it[3]); out.append(it)
            if len(out) == K:
                break
        return out
    hi, lo = pick(items), pick(items[::-1])
    try:
        import matplotlib
        font = ImageFont.truetype(os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf', 'DejaVuSans.ttf'), 15)
        bold = ImageFont.truetype(os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf', 'DejaVuSans-Bold.ttf'), 17)
    except Exception:
        font = bold = ImageFont.load_default()
    thumbs = []
    for it in hi + lo:
        s = Image.open(it[4]).convert('RGB'); g = Image.open(it[5]).convert('RGB')
        w = int(round(s.width * H / s.height))
        thumbs.append((s.resize((w, H), Image.BILINEAR), g.resize((w, H), Image.BILINEAR), it))
    W = max(t[0].width for t in thumbs)
    header, gap, label_w = 34, 6, 330
    sheet = Image.new('RGB', (label_w + 2 * W + 3 * gap, header * 2 + 2 * K * (H + gap) + 10), 'white')
    dr = ImageDraw.Draw(sheet)
    dr.text((gap, 8), f'SFU query, zero pose (ele 0, r 0): source | GenWarp re-render.  Top {K}: largest CosPlace d_self; bottom {K}: smallest.', fill='black', font=bold)
    dr.text((label_w + gap, header + 6), 'source (real query)', fill='black', font=bold); dr.text((label_w + W + 2 * gap, header + 6), 'zero-pose re-render', fill='black', font=bold)
    y = 2 * header
    for i, (s, g, it) in enumerate(thumbs):
        if i == K:
            y += 10
        sheet.paste(s, (label_w + gap, y)); sheet.paste(g, (label_w + W + 2 * gap, y))
        tag = 'LARGEST' if i < K else 'smallest'
        dr.text((gap, y + 4), f'{tag} #{i % K + 1}', fill='black', font=bold)
        dr.text((gap, y + 30), f'{it[3]}  (seed {it[2]})', fill='black', font=font)
        dr.text((gap, y + 56), f'CosPlace  d_self = {it[0]:.3f}', fill='black', font=font)
        dr.text((gap, y + 80), f'HDC-DELF  d_self = {it[1]:.3f}', fill='black', font=font)
        y += H + gap
    sheet.save(OUT, quality=90)
    print('wrote', OUT)
    for name, grp in (('largest', hi), ('smallest', lo)):
        for it in grp:
            print(f'  {name}: {it[3]} seed {it[2]} CosPlace {it[0]:.3f} HDC-DELF {it[1]:.3f}  {it[5]}')


if __name__ == '__main__':
    main()
