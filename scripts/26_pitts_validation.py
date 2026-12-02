#!/usr/bin/env python
"""Pitts30k label validation (Stage B5) -> marked sections in results/gt_bound.md and results/gt_agreement.md,
results/gt_agreement_pitts.csv, audit/sheets_pitts/ (40 sheets), 40 new ids appended to audit/KEY.csv,
audit/ratings_pitts_template.csv. The existing 200 ratings and results/gt_agreement.csv are not touched.

(a) geometric bound: camera displacement per magnitude (ZoeDepth metres, same definitions as 09_gt_bound.py) against the
    25 m positive radius of Pitts30k.
(b) consensus agreement, query side, GenWarp, seeds 1-3, 1,000 views per seed and magnitude: a view agrees under a
    descriptor if its top-1 database image is a positive of its source. PatchNetVLAD = NetVLAD top-100 + local re-rank
    (cached S blocks), EigenPlaces and SALAD = cosine. consensus = >= 2 of 3. Same for the sources.
(c) audit extension: 40 sheets (source | synthetic | nearest positive reference by UTM), balanced over low / mid / high
    (13 / 13 / 14) and consensus agree / disagree, ids continuing after the existing ones, shuffled.

  python scripts/26_pitts_validation.py [--no-audit]
"""
import argparse
import csv
import os
import random
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); os.chdir(REPO)
from nvsvpr import datasets, features
from nvsvpr.datasets import pitts30k
from nvsvpr.synth import manifest as man

DS, N, SEEDS, MAGS = 'Pitts30k', 1000, [1, 2, 3], ['low', 'mid', 'high']
DESCS = ['PatchNetVLAD', 'EigenPlaces', 'SALAD']
MARK = ('<!-- pitts30k:start -->', '<!-- pitts30k:end -->')


def md(header, rows):
    return '| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n' + '\n'.join('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows) + '\n'


def replace_section(path, section):
    s = open(path).read()
    if MARK[0] in s and MARK[1] in s:
        s = s[:s.index(MARK[0])] + MARK[0] + '\n' + section + '\n' + MARK[1] + s[s.index(MARK[1]) + len(MARK[1]):]
    else:
        s = s.rstrip('\n') + '\n\n' + MARK[0] + '\n' + section + '\n' + MARK[1] + '\n'
    open(path, 'w').write(s)


def bound():
    rows = []
    for mag in ['zero'] + MAGS:
        ele, rr, D = [], [], []
        for s in SEEDS:
            for r in csv.DictReader(open(os.path.join(REPO, 'Generatedviews', f'seed{s}', f'{DS}_query_{N}_{mag}', 'genwarp_params_log.csv'))):
                ele.append(float(r['ele_deg'])); rr.append(float(r['radius'])); D.append(float(r['mean_depth']))
        ele, rr, D = np.array(ele), np.array(rr), np.array(D); e = np.deg2rad(ele)
        chord = 2 * (D + rr) * np.sin(e / 2) + rr; exact = np.sqrt(D ** 2 + (D + rr) ** 2 - 2 * D * (D + rr) * np.cos(e))
        rows.append([DS, mag, len(ele), f'{ele.max():.0f}°', f'{rr.max():.2f}', f'{np.median(D):.2f} [{D.min():.2f}, {D.max():.2f}]',
                     f'{chord.max():.3f}', f'{np.median(chord):.3f}', f'{exact.max():.3f}', f'{np.median(exact):.3f}', f'{100 * exact.max() / 25:.1f} %'])
    sec = ('## Pitts30k (query side, seeds 1–3, n = 1000 per seed and magnitude)\n\n'
           'Same definitions as above. Here the GT tolerance IS metric: a database image is a positive if it lies within 25 m (UTM) of the query, '
           'so the camera displacement can be set against it directly (last column = max exact displacement as a share of the 25 m radius; the '
           'displacement is in ZoeDepth metres, a monocular estimate). Positives per query: min 24, median 120, max 360; no query without a positive.\n\n'
           + md(['dataset', 'magnitude', 'views', 'max ele', 'max r [m]', 'median mean_depth [min, max] [m]', 'max translation [m]', 'median translation [m]',
                 'max exact [m]', 'median exact [m]', 'max exact / 25 m'], rows))
    replace_section(os.path.join(REPO, 'results', 'gt_bound.md'), sec); print(sec)


def agreement():
    sp = datasets.load(DS); GT = sp.GTsoft; qidx = sp.query_stem_to_index
    F = {d: (features.load_cached(DS, d, 'real_ref'), features.load_cached(DS, d, 'real_query')) for d in DESCS if d != 'PatchNetVLAD'}
    Rn = {d: F[d][0] / np.linalg.norm(F[d][0], axis=1, keepdims=True) for d in F}

    def top1(d, Q):
        return (Rn[d] @ (Q / np.linalg.norm(Q, axis=1, keepdims=True)).T).argmax(0)
    out = []
    for seed in SEEDS:
        order = man.selection_order(DS, 'query', seed)[:N]; src = np.array([qidx[s] for s in order])
        s_src = {}
        for d in DESCS:
            t = np.load(features.s_block_path(DS, f'source_query_s{seed}_n{N}', 'real_ref')).argmax(0) if d == 'PatchNetVLAD' else top1(d, F[d][1][src])
            s_src[d] = GT[t, src]
        for mag in MAGS:
            rows = man.load_rows(DS, 'query', mag, seed, N, 'genwarp'); sid = features.synth_set_id('genwarp', 'query', mag, seed, DS)
            assert [r.source_stem for r in rows] == order
            a = {}
            for d in DESCS:
                t = np.load(features.s_block_path(DS, sid, 'real_ref')).argmax(0) if d == 'PatchNetVLAD' else top1(d, features.load_cached(DS, d, sid))
                a[d] = GT[t, src]
            for i, r in enumerate(rows):
                av = [int(a[d][i]) for d in DESCS]; sv = [int(s_src[d][i]) for d in DESCS]
                out.append(dict(dataset=DS, side='query', magnitude=mag, synth_seed=seed, idx=i + 1, source_stem=r.source_stem, path=os.path.relpath(r.path, REPO),
                                mask_fraction=r.mask_fraction, agree_PatchNetVLAD=av[0], agree_EigenPlaces=av[1], agree_SALAD=av[2], consensus_synth=int(sum(av) >= 2),
                                src_PatchNetVLAD=sv[0], src_EigenPlaces=sv[1], src_SALAD=sv[2], consensus_source=int(sum(sv) >= 2)))
    with open(os.path.join(REPO, 'results', 'gt_agreement_pitts.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    rows = []
    for mag in MAGS + ['all']:
        sel = [o for o in out if mag == 'all' or o['magnitude'] == mag]; n = len(sel)
        rows.append([DS, 'query', mag, n, f"{np.mean([o['consensus_synth'] for o in sel]):.3f}", f"{np.mean([o['consensus_source'] for o in sel]):.3f}",
                     f"{np.mean([o['consensus_source'] and not o['consensus_synth'] for o in sel]):.3f}", f"{np.mean([o['consensus_synth'] and not o['consensus_source'] for o in sel]):.3f}",
                     ' / '.join(f"{np.mean([o['agree_' + d] for o in sel]):.2f}" for d in DESCS)])
    sec = ('## Pitts30k (query side only, GenWarp, seeds 1–3, 1,000 views per seed and magnitude)\n\n'
           'Same definitions; positives = database images within 25 m. PatchNetVLAD on Pitts30k = NetVLAD top-100 retrieval + local re-ranking '
           '(its published protocol), for the views and for their sources. Rows are in results/gt_agreement_pitts.csv; results/gt_agreement.csv is unchanged.\n\n'
           + md(['dataset', 'side', 'magnitude', 'views', 'A_synth', 'A_source', 'src✓/synth✗', 'synth✓/src✗', 'per-descriptor A_synth (PNV / Eigen / SALAD)'], rows))
    replace_section(os.path.join(REPO, 'results', 'gt_agreement.md'), sec); print(sec)
    return out


def audit(out):
    from PIL import Image, ImageDraw, ImageFont
    AUD = os.path.join(REPO, 'audit'); key_path = os.path.join(AUD, 'KEY.csv')
    key = list(csv.DictReader(open(key_path)))
    if any(k['dataset'] == DS for k in key):
        print('audit: Pitts30k ids already in KEY.csv, nothing done'); return
    rng = random.Random(20261119); PER = {'low': 13, 'mid': 13, 'high': 14}; chosen = []
    for mag in MAGS:
        pool = [o for o in out if o['magnitude'] == mag]
        ag = [o for o in pool if o['consensus_synth']]; di = [o for o in pool if not o['consensus_synth']]; rng.shuffle(ag); rng.shuffle(di)
        k = PER[mag]; nd = min(len(di), k // 2); chosen += di[:nd] + ag[:k - nd]
    assert len(chosen) == 40; rng.shuffle(chosen)
    ref, qry, GT, ur, uq = pitts30k.load_raw(); sp = datasets.load(DS)
    os.makedirs(os.path.join(AUD, 'sheets_pitts'), exist_ok=True)
    import matplotlib
    fnt = lambda s: ImageFont.truetype(os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf', 'DejaVuSans-Bold.ttf'), s)
    n0 = max(int(k['id'][1:]) for k in key); H = 600; new = []
    for i, o in enumerate(chosen):
        q = sp.query_stem_to_index[o['source_stem']]; d2 = ((ur - uq[q]) ** 2).sum(1); r = int(np.argmin(d2)); assert GT[r, q]
        ims = [Image.open(p).convert('RGB') for p in (qry[q], os.path.join(REPO, o['path']), ref[r])]
        ims = [im.resize((int(round(im.width * H / im.height)), H), Image.BILINEAR) for im in ims]
        gap, top = 12, 44; sheet = Image.new('RGB', (sum(im.width for im in ims) + 2 * gap, H + top), 'white'); x = 0
        for im in ims:
            sheet.paste(im, (x, top)); x += im.width + gap
        aid = f'A{n0 + i + 1:03d}'; d = ImageDraw.Draw(sheet)
        d.text((8, 8), aid, fill='black', font=fnt(22)); d.text((ims[0].width + gap + 8, 8), 'source | synthetic | GT reference', fill=(90, 90, 90), font=fnt(18))
        sheet.save(os.path.join(AUD, 'sheets_pitts', f'{aid}.jpg'), quality=88)
        new.append(dict(id=aid, dataset=DS, magnitude=o['magnitude'], seed=o['synth_seed'], side='query', idx=o['idx'], source_stem=o['source_stem'], path=o['path'],
                        consensus_flag='agree' if o['consensus_synth'] else 'disagree', gt_ref_stem=sp.ref_stems[r],
                        gt_type=f'nearest positive by UTM ({np.sqrt(d2[r]):.1f} m)', mask_fraction=o['mask_fraction']))
    with open(key_path, 'a', newline='') as f:
        csv.DictWriter(f, fieldnames=list(key[0].keys())).writerows(new)
    with open(os.path.join(AUD, 'ratings_pitts_template.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['id', 'rater1', 'rater2']); w.writerows([[k['id'], '', ''] for k in new])
    from collections import Counter
    c = Counter((k['magnitude'], k['consensus_flag']) for k in new)
    print('audit sheets:', new[0]['id'], '…', new[-1]['id'], '; per stratum:', {f'{m}/{f}': c[(m, f)] for m in MAGS for f in ('agree', 'disagree')})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--no-audit', action='store_true'); a = ap.parse_args()
    bound(); o = agreement()
    if not a.no_audit:
        audit(o)
