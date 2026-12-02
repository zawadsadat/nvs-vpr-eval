#!/usr/bin/env python
"""Build results/baseline.csv (dataset x descriptor x {R@1, R@5, R@10, AUC_single, AUC_multi}) from the
latest real_only rows of results/runs.csv, and compare AUC_multi with the old paper's Table I
(flag |delta| > 0.02) and HDC-DELF GardensPoint with the VPR_Tutorial README numbers."""
import csv
import os
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DATASETS, DESCRIPTORS

METRICS = ['R@1', 'R@5', 'R@10', 'AUC_single', 'AUC_multi']
TABLE1 = {  # old paper Table I, AUC (multi)
    'GardensPoint': dict(NetVLAD=0.199, **{'HDC-DELF': 0.742}, PatchNetVLAD=0.802, CosPlace=0.593, EigenPlaces=0.675, AlexNet=0.195, SAD=0.030),
    'SFU':          dict(NetVLAD=0.052, **{'HDC-DELF': 0.522}, PatchNetVLAD=0.766, CosPlace=0.736, EigenPlaces=0.459, AlexNet=0.186, SAD=0.186),
    'StLucia':      dict(NetVLAD=0.022, **{'HDC-DELF': 0.474}, PatchNetVLAD=0.594, CosPlace=0.489, EigenPlaces=0.746, AlexNet=0.320, SAD=0.149),
    'Corridor':     dict(NetVLAD=0.273, **{'HDC-DELF': 0.473}, PatchNetVLAD=0.827, CosPlace=0.261, EigenPlaces=0.338, AlexNet=0.415, SAD=0.293),
    'ESSEX3IN1':    dict(NetVLAD=0.532, **{'HDC-DELF': 0.112}, PatchNetVLAD=0.961, CosPlace=0.861, EigenPlaces=0.875, AlexNet=0.063, SAD=0.033),
}
TUTORIAL_README = {'GardensPoint': {'HDC-DELF': {'AUC_multi': 0.742, 'R@1': 0.420, 'R@5': 0.870, 'R@10': 0.925}}}


def main():
    runs = os.path.join(REPO, 'results', 'runs.csv')
    latest = {}
    with open(runs, newline='') as f:
        for r in csv.DictReader(f):
            if r['subset'] == 'real_only' and r['metric'] in METRICS:
                latest[(r['dataset'], r['descriptor'], r['metric'])] = float(r['value'])  # last row wins
    out = os.path.join(REPO, 'results', 'baseline.csv')
    with open(out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['dataset', 'descriptor'] + METRICS)
        for ds in DATASETS:
            for d in DESCRIPTORS:
                vals = [latest.get((ds, d, m)) for m in METRICS]
                if all(v is None for v in vals):
                    continue
                w.writerow([ds, d] + ['' if v is None else f'{v:.3f}' for v in vals])
    print(f'wrote {out}\n')
    print('| dataset | descriptor | ' + ' | '.join(METRICS) + ' |')
    print('|---|---|' + '---|' * len(METRICS))
    for ds in DATASETS:
        for d in DESCRIPTORS:
            vals = [latest.get((ds, d, m)) for m in METRICS]
            if all(v is None for v in vals):
                continue
            print(f'| {ds} | {d} | ' + ' | '.join('n/a' if v is None else f'{v:.3f}' for v in vals) + ' |')

    print('\nAUC_multi vs old paper Table I (flag |delta| > 0.02)')
    print('| dataset | descriptor | Table I | rebuild | delta | flag |\n|---|---|---|---|---|---|')
    for ds in DATASETS:
        for d in DESCRIPTORS:
            v = latest.get((ds, d, 'AUC_multi')); t = TABLE1[ds].get(d)
            if t is None:      # MixVPR / SALAD were not in the old paper's Table I
                continue
            if v is None:
                print(f'| {ds} | {d} | {t:.3f} | n/a | | |'); continue
            dl = v - t
            print(f'| {ds} | {d} | {t:.3f} | {v:.3f} | {dl:+.3f} | {"FLAG" if abs(dl) > 0.02 else ""} |')
    print('\nHDC-DELF GardensPoint vs VPR_Tutorial README')
    for m, ref in TUTORIAL_README['GardensPoint']['HDC-DELF'].items():
        v = latest.get(('GardensPoint', 'HDC-DELF', m))
        print(f'  {m}: README {ref:.3f}  rebuild {"n/a" if v is None else f"{v:.3f}"}  ' + ('' if v is None else f'delta {v - ref:+.3f}'))


if __name__ == '__main__':
    main()
