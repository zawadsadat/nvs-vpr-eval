#!/usr/bin/env python
"""Regenerate the 40 Pitts30k audit sheets (A201-A240) with a heading-aware reference.

The first version (26_pitts_validation.py) took the nearest positive by UTM distance, ignoring heading: each database
position has 24 views with identical coordinates, so it always picked the first view of the nearest position. Here the
reference is the positive (database image within 25 m) most similar to the SOURCE image under SALAD (cosine on the
cached descriptors). The source is used, not the synthetic view, so the choice does not depend on the view being judged.
Ids, sources, views and strata are unchanged; only gt_ref_stem / gt_type of the 40 Pitts30k rows in audit/KEY.csv are
updated. The 200 existing ratings are not touched. Writes results/pitts_audit_reference_check.jpg (3 before / after)."""
import csv, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); os.chdir(REPO)
from nvsvpr import datasets, features
from nvsvpr.datasets import pitts30k
import matplotlib
fnt = lambda s: ImageFont.truetype(os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf', 'DejaVuSans-Bold.ttf'), s)
AUD = os.path.join(REPO, 'audit'); SH = os.path.join(AUD, 'sheets_pitts'); H = 600
key = list(csv.DictReader(open(os.path.join(AUD, 'KEY.csv')))); cols = list(key[0].keys())
pk = [k for k in key if k['dataset'] == 'Pitts30k']; assert len(pk) == 40
sp = datasets.load('Pitts30k'); ref, qry, GT, ur, uq = pitts30k.load_raw()
Fr = features.load_cached('Pitts30k', 'SALAD', 'real_ref'); Fq = features.load_cached('Pitts30k', 'SALAD', 'real_query')
Fr = Fr / np.linalg.norm(Fr, axis=1, keepdims=True)
changed, examples, same_pos = [], [], 0
for k in pk:
    q = sp.query_stem_to_index[k['source_stem']]; pos = np.where(GT[:, q])[0]
    sim = Fr[pos] @ (Fq[q] / np.linalg.norm(Fq[q])); r = int(pos[int(np.argmax(sim))])
    old_stem = k['gt_ref_stem']; new_stem = sp.ref_stems[r]; dist = float(np.sqrt(((ur[r] - uq[q]) ** 2).sum()))
    old_r = sp.ref_stem_to_index[old_stem]; same_pos += int((ur[r] == ur[old_r]).all())
    path = os.path.join(SH, k['id'] + '.jpg'); old_sheet = Image.open(path).convert('RGB').copy()
    ims = [Image.open(p).convert('RGB') for p in (qry[q], os.path.join(REPO, k['path']), ref[r])]
    ims = [im.resize((int(round(im.width * H / im.height)), H), Image.BILINEAR) for im in ims]
    gap, top = 12, 44; sheet = Image.new('RGB', (sum(im.width for im in ims) + 2 * gap, H + top), 'white'); x = 0
    for im in ims:
        sheet.paste(im, (x, top)); x += im.width + gap
    d = ImageDraw.Draw(sheet); d.text((8, 8), k['id'], fill='black', font=fnt(22)); d.text((ims[0].width + gap + 8, 8), 'source | synthetic | GT reference', fill=(90, 90, 90), font=fnt(18))
    if new_stem != old_stem:
        changed.append(k['id'])
        if len(examples) < 3:
            examples.append((k['id'], old_sheet, sheet.copy()))
    sheet.save(path, quality=88)
    k['gt_ref_stem'] = new_stem; k['gt_type'] = f'positive most similar to the source under SALAD ({dist:.1f} m, cos {float(sim.max()):.3f})'
with open(os.path.join(AUD, 'KEY.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(key)
W = max(e[1].width for e in examples); rows = []
for aid, a, b in examples:
    for lab, im in (('before: nearest positive by UTM (heading ignored)', a), ('after: positive most similar to the source under SALAD', b)):
        t = Image.new('RGB', (W, im.height + 30), 'white'); ImageDraw.Draw(t).text((8, 4), f'{aid}  {lab}', fill=(160, 30, 30), font=fnt(18)); t.paste(im, (0, 30)); rows.append(t)
out = Image.new('RGB', (W, sum(t.height for t in rows)), 'white'); y = 0
for t in rows:
    out.paste(t, (0, y)); y += t.height
out.thumbnail((2400, 4200)); out.save(os.path.join(REPO, 'results', 'pitts_audit_reference_check.jpg'), quality=85)
print(f'{len(changed)} of 40 sheets changed their reference; {same_pos} of 40 keep the same database position (different or same view); examples: {[e[0] for e in examples]}')
print('unchanged:', [k['id'] for k in pk if k['id'] not in changed])
