#!/usr/bin/env python
"""Pitts30k audit sheets A201-A240 as two panels (source | synthetic), labelled by id only.

Decision 2026-11-19: the Pitts30k audit asks the SOURCE question, "does the synthetic view show the same place as its
source?", because a 25 m positive set need not contain a database view with overlapping content. The 200-sheet audit of
the five original datasets asked the REFERENCE question (synthetic view vs inherited GT reference). The two audits are
reported separately and never pooled. The earlier three-panel sheets are kept in audit/sheets_pitts_ref/ for the record.
Ids, sources, views and strata are unchanged; in audit/KEY.csv only the gt_type text of the 40 Pitts30k rows is updated."""
import csv, os, shutil, sys
from PIL import Image, ImageDraw, ImageFont
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); os.chdir(REPO)
from nvsvpr import datasets
import matplotlib
fnt = lambda s: ImageFont.truetype(os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf', 'DejaVuSans-Bold.ttf'), s)
AUD = os.path.join(REPO, 'audit'); SH = os.path.join(AUD, 'sheets_pitts'); OLD = os.path.join(AUD, 'sheets_pitts_ref'); H = 600
TAG = 'SOURCE question (sheet = source | synthetic; no reference shown; not pooled with the 200-sheet reference-question audit)'
key = list(csv.DictReader(open(os.path.join(AUD, 'KEY.csv')))); cols = list(key[0].keys())
pk = [k for k in key if k['dataset'] == 'Pitts30k']; assert len(pk) == 40
if not os.path.isdir(OLD):
    os.makedirs(OLD)
    for k in pk:
        shutil.move(os.path.join(SH, k['id'] + '.jpg'), os.path.join(OLD, k['id'] + '.jpg'))
assert len(os.listdir(OLD)) == 40
sp = datasets.load('Pitts30k')
for k in pk:
    q = sp.query_stem_to_index[k['source_stem']]
    ims = [Image.open(p).convert('RGB') for p in (sp.query_paths[q], os.path.join(REPO, k['path']))]
    ims = [im.resize((int(round(im.width * H / im.height)), H), Image.BILINEAR) for im in ims]
    gap, top = 12, 44; sheet = Image.new('RGB', (sum(im.width for im in ims) + gap, H + top), 'white'); x = 0
    for im in ims:
        sheet.paste(im, (x, top)); x += im.width + gap
    d = ImageDraw.Draw(sheet); d.text((8, 8), k['id'], fill='black', font=fnt(22)); d.text((ims[0].width + gap + 8, 8), 'source | synthetic', fill=(90, 90, 90), font=fnt(18))
    sheet.save(os.path.join(SH, k['id'] + '.jpg'), quality=88)
    if not k['gt_type'].startswith('SOURCE question'):
        k['gt_type'] = TAG + '; reference on the kept three-panel sheet: ' + k['gt_type']
with open(os.path.join(AUD, 'KEY.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(key)
print('two-panel sheets:', len(os.listdir(SH)), 'in audit/sheets_pitts; three-panel kept:', len(os.listdir(OLD)), 'in audit/sheets_pitts_ref')
