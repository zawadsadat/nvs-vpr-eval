#!/usr/bin/env python
"""Manual GT audit pack -> audit/ (sheets/, ratings.csv, KEY.csv, kappa.py).

200 query-side GenWarp views, 40 per dataset, balanced across low/mid/high (13/13/14) and, within each
dataset x magnitude, across consensus-agree vs consensus-disagree (results/gt_agreement.csv) as far as the
disagree pool allows. Per view a contact sheet audit/sheets/<id>.jpg: source | synthetic | inherited-GT
reference (the hard positive; the middle one if several; the middle soft positive if the query has no hard
positive, flagged in KEY.csv), 600 px tall, labelled only by the anonymous id. Ids are shuffled so the sheet
order carries no dataset / magnitude / consensus information. ratings.csv (id, rater1, rater2) is empty; KEY.csv
holds the mapping and is kept separate. audit/kappa.py scores the ratings.
"""
import csv
import os
import random
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DATASETS, MAGNITUDES, datasets

AUD = os.path.join(REPO, 'audit')
H = 600
PER_DS = {'low': 13, 'mid': 13, 'high': 14}
rng = random.Random(20261108)


def font(size=22):
    try:
        import matplotlib
        return ImageFont.truetype(os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf', 'DejaVuSans-Bold.ttf'), size)
    except Exception:
        return ImageFont.load_default()


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(REPO, 'results', 'gt_agreement.csv'))) if r['side'] == 'query']
    chosen = []
    for ds in DATASETS:
        for mag in MAGNITUDES:
            pool = [r for r in rows if r['dataset'] == ds and r['magnitude'] == mag]
            agree = [r for r in pool if r['consensus_synth'] == '1']; dis = [r for r in pool if r['consensus_synth'] == '0']
            rng.shuffle(agree); rng.shuffle(dis)
            k = PER_DS[mag]; n_dis = min(len(dis), k // 2); n_ag = k - n_dis
            chosen += dis[:n_dis] + agree[:n_ag]
    assert len(chosen) == 200, len(chosen)
    rng.shuffle(chosen)
    os.makedirs(os.path.join(AUD, 'sheets'), exist_ok=True)
    splits = {ds: datasets.load(ds) for ds in DATASETS}
    key, f_lab = [], font()
    for i, r in enumerate(chosen):
        sp = splits[r['dataset']]
        q = sp.query_stems.index(r['source_stem'])
        hard = np.where(np.asarray(sp.GThard)[:, q])[0]; soft = np.where(np.asarray(sp.GTsoft)[:, q])[0]
        if hard.size:
            ref, gt_type = int(hard[len(hard) // 2]), 'hard'
        else:
            ref, gt_type = int(soft[len(soft) // 2]), 'soft (no hard positive)'
        ims = [Image.open(p).convert('RGB') for p in (sp.query_paths[q], os.path.join(REPO, r['path']), sp.ref_paths[ref])]
        ims = [im.resize((int(round(im.width * H / im.height)), H), Image.BILINEAR) for im in ims]
        gap, top = 12, 44
        sheet = Image.new('RGB', (sum(im.width for im in ims) + 2 * gap, H + top), 'white')
        x = 0
        for im in ims:
            sheet.paste(im, (x, top)); x += im.width + gap
        d = ImageDraw.Draw(sheet)
        aid = f'A{i + 1:03d}'
        d.text((8, 8), aid, fill='black', font=f_lab)
        d.text((ims[0].width + gap + 8, 8), 'source | synthetic | GT reference', fill=(90, 90, 90), font=font(18))
        sheet.save(os.path.join(AUD, 'sheets', f'{aid}.jpg'), quality=88)
        key.append(dict(id=aid, dataset=r['dataset'], magnitude=r['magnitude'], seed=r['synth_seed'], side='query', idx=r['idx'],
                        source_stem=r['source_stem'], path=r['path'], consensus_flag='agree' if r['consensus_synth'] == '1' else 'disagree',
                        gt_ref_stem=sp.ref_stems[ref], gt_type=gt_type, mask_fraction=r['mask_fraction']))
    with open(os.path.join(AUD, 'KEY.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(key[0].keys())); w.writeheader(); w.writerows(key)
    with open(os.path.join(AUD, 'ratings.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['id', 'rater1', 'rater2'])
        for k in key:
            w.writerow([k['id'], '', ''])
    with open(os.path.join(AUD, 'README.md'), 'w') as f:
        f.write('# Manual GT audit (200 query-side GenWarp views)\n\nRate each sheet in `sheets/<id>.jpg` (left: source query, middle: synthetic '
                'view, right: the reference the synthetic view inherits as ground truth). Enter one of `same_place`, `different_place`, '
                '`unrecognizable` per rater in `ratings.csv`: does the synthetic view (middle) show the same place as the GT reference (right)? '
                'Do not open `KEY.csv` before rating. Score with `python audit/kappa.py`.\n')
    shutil.copy(os.path.join(REPO, 'scripts', 'kappa_template.py'), os.path.join(AUD, 'kappa.py'))
    # stratum counts
    from collections import Counter
    c = Counter((k['dataset'], k['magnitude'], k['consensus_flag']) for k in key)
    print('stratum counts (dataset, magnitude, consensus):')
    for ds in DATASETS:
        print(f'  {ds:12s} ' + '  '.join(f"{m}: {c[(ds, m, 'agree')]} agree / {c[(ds, m, 'disagree')]} disagree" for m in MAGNITUDES))
    print('gt_type:', Counter(k['gt_type'] for k in key))
    print(f'wrote {len(key)} sheets to {AUD}/sheets, KEY.csv, ratings.csv, kappa.py')


if __name__ == '__main__':
    main()
