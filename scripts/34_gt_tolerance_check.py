#!/usr/bin/env python
"""Diagnostic only (no GT, no result, no table is changed): soft-GT tolerance of GardensPoint, SFU and StLucia.
-> results/{gp,sfu,stlucia}_gt_check.jpg (20 random queries each, seed 20261121; green frame = GTsoft positive, thick =
also a hard positive, red = not a positive) and the numeric parts of results/gt_tolerance_check.md (printed).
CPU, cached features only."""
import json, os, random, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); os.chdir(REPO)
from nvsvpr import DESCRIPTORS, datasets
from nvsvpr.eval import Spec, compose
import matplotlib
fnt = lambda s: ImageFont.truetype(os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf', 'DejaVuSans.ttf'), s)
TW, TH = 240, 150


def sheet(name, sp, qs, cols_of, labels, out):
    H, S = np.asarray(sp.GThard), np.asarray(sp.GTsoft)
    img = Image.new('RGB', (120 + (len(labels) + 1) * (TW + 6), 30 + len(qs) * (TH + 6)), 'white'); d = ImageDraw.Draw(img)
    for c, lab in enumerate(['query'] + labels):
        d.text((120 + c * (TW + 6) + 4, 8), lab, fill='black', font=fnt(13))
    log = []
    for r, q in enumerate(qs):
        y = 30 + r * (TH + 6); d.text((4, y + 60), f'q {sp.query_stems[q]}'[:16], fill='black', font=fnt(12))
        img.paste(Image.open(sp.query_paths[q]).convert('RGB').resize((TW, TH)), (120, y)); row = []
        for c, j in enumerate(cols_of(q)):
            if j is None or not (0 <= j < sp.n_ref):
                row.append(None); continue
            x = 120 + (c + 1) * (TW + 6); img.paste(Image.open(sp.ref_paths[j]).convert('RGB').resize((TW, TH)), (x, y))
            d.rectangle([x, y, x + TW - 1, y + TH - 1], outline=(60, 160, 70) if S[j, q] else (200, 60, 50), width=5 if H[j, q] else 2)
            d.text((x + 6, y + 4), f'ref idx {j}', fill='white', font=fnt(12))
            row.append((int(j), 'hard' if H[j, q] else 'soft' if S[j, q] else 'neg'))
        log.append((sp.query_stems[q], row))
    img.save(out, quality=88); print('wrote', out, img.size)
    return log


def main():
    out = {}
    for ds, fn in (('GardensPoint', 'gp'), ('SFU', 'sfu'), ('StLucia', 'stlucia')):
        sp = datasets.load(ds); H, S = np.asarray(sp.GThard), np.asarray(sp.GTsoft)
        rng = random.Random(20261121); qs = sorted(rng.sample(range(sp.n_query), 20))
        if ds != 'StLucia':
            OFF = [-8, -4, 0, 4, 8]
            log = sheet(ds, sp, qs, lambda q: [int(np.where(H[:, q])[0][0]) + o for o in OFF], [f'ref {o:+d}' if o else 'ref 0 (hard positive)' for o in OFF], f'results/{fn}_gt_check.jpg')
        else:
            def cols(q):
                hard = np.where(H[:, q])[0]; soft = np.where(S[:, q])[0]
                c = int(hard[len(hard) // 2]) if hard.size else int(soft[np.argmin(np.abs(soft - q))])
                lo, hi = int(soft.min()), int(soft.max())
                return [lo - 1, lo, c, hi, hi + 1]
            log = sheet(ds, sp, qs, cols, ['just outside (low side)', 'farthest soft + (low side)', 'hard + (or nearest soft +)', 'farthest soft + (high side)', 'just outside (high side)'], f'results/{fn}_gt_check.jpg')
        hc, sc = H.sum(0), S.sum(0)
        info = dict(n_ref=sp.n_ref, n_q=sp.n_query, hard=[int(hc.min()), float(np.median(hc)), int(hc.max())], soft=[int(sc.min()), float(np.median(sc)), int(sc.max())],
                    chance_hard=float(hc[hc > 0].mean() / sp.n_ref), chance_soft=float(sc.mean() / sp.n_ref), no_hard=int((hc == 0).sum()), log=log, qs=[int(q) for q in qs], rows=[])
        has = hc > 0
        for dsc in DESCRIPTORS:
            c = compose(Spec(ds, dsc)); Sm = np.asarray(c.S); top = Sm.argmax(0); q = np.arange(Sm.shape[1])
            r_soft = float(S[top, q].mean()); r_hard = float(H[top, q][has].mean()); r_soft_has = float(S[top, q][has].mean())
            info['rows'].append([dsc, r_soft, r_hard, r_soft_has, int((S[top, q] & ~H[top, q])[has].sum()), int((S[top, q] & ~H[top, q]).sum())])
        out[ds] = info
        print(ds, 'hard', info['hard'], 'soft', info['soft'], 'chance hard', round(info['chance_hard'], 4), 'soft', round(info['chance_soft'], 4), 'no hard', info['no_hard'])
        for r in info['rows']:
            print('  ', r[0], f'{r[1]:.3f} {r[2]:.3f} (soft on same queries {r[3]:.3f}) soft-only top1 {r[4]} (all queries {r[5]})')
    json.dump(out, open(os.path.join(os.environ.get('TMPDIR', '/tmp'), 'gt_tol.json'), 'w'))


if __name__ == '__main__':
    main()
