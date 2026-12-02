#!/usr/bin/env python
"""results/gt_convention_compare.md: GardensPoint, StLucia, SFU side by side under the three gt_conventions
(hard_ignore_soft = main outputs since 2026-11-23; soft_positive and hard_strict = conv/<convention>/). Reads the regenerated tables and
invariance.md of the three trees; computes nothing new. Written into the main results/ and into both convention trees."""
import csv, os, re
import numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
TREES = [('soft_positive', os.path.join(REPO, 'conv', 'soft_positive')), ('hard_ignore_soft', REPO),   # main = hard_ignore_soft since 2026-11-23
         ('hard_strict', os.path.join(REPO, 'conv', 'hard_strict'))]
DS = ['GardensPoint', 'StLucia', 'SFU']; MAGS = ['low', 'mid', 'high']
f = lambda x: float(re.match(r'[-+]?[\d.]+', x).group())
md = lambda h, r: '| ' + ' | '.join(h) + ' |\n|' + '---|' * len(h) + '\n' + '\n'.join('| ' + ' | '.join(str(c) for c in x) + ' |' for x in r) + '\n'


def tab(root, name):
    return list(csv.DictReader(open(os.path.join(root, 'tables', name + '.csv'))))


def controls_section():
    """2026-11-23 control conditions (query side, n = 100): descriptor-mean paired dR@1 per convention, from each tree's rank files
    (no feature extraction: the trees share the features; only the evaluation is per convention)."""
    import sys; sys.path.insert(0, REPO); from nvsvpr import DESCRIPTORS
    conds = [('resize_only', 'zero'), ('vae_roundtrip', 'zero'), ('genwarp', 'zero')] + [(g, m) for m in MAGS for g in
             ('homography_512', 'homography_512_inpaint', 'homography_512_crop', 'warp_only', 'warp_inpaint', 'genwarp')]
    def cell(root, ds, gen, mag, descs):
        vals = []
        for d in descs:
            for sd in (1, 2, 3):
                p = os.path.join(root, 'results', 'ranks', f'{ds}__{d}__query__synth_only__{gen}__{mag}__s{sd}__n100.csv')
                if not os.path.exists(p):
                    return None
                rk = [r for r in csv.DictReader(open(p)) if r['rank'] != '' and r['source_rank'] != '']
                vals.append(np.mean([(int(r['rank']) == 1) - (int(r['source_rank']) == 1) for r in rk]))
        return float(np.mean(vals))
    out = ['## Control conditions of 2026-11-23: descriptor-mean paired ΔR@1 (all nine descriptors), mean over seeds\n']
    rows = []
    for ds in DS:
        for gen, mag in conds:
            if gen == 'homography_512_crop' and mag != 'high':
                continue
            v = [cell(r, ds, gen, mag, DESCRIPTORS) for _, r in TREES]
            if all(x is None for x in v):
                continue
            rows.append([ds, gen if gen != 'genwarp' or mag != 'zero' else 'genwarp (identity)', mag] + [f'{x:+.3f}' if x is not None else 'n/a' for x in v])
    if not rows:
        return out + ['Not available yet.\n']
    return out + [md(['dataset', 'condition', 'magnitude'] + [c for c, _ in TREES], rows)]


def main():
    T = {c: {n: tab(r, n) for n in ('T1_baseline', 'T2_synthetic_query', 'T3_decomposition_ladder', 'T5_reference_side')} for c, r in TREES}
    INV = {c: open(os.path.join(r, 'results', 'invariance.md')).read() for c, r in TREES}
    S = ['# Ground-truth conventions compared: GardensPoint, StLucia, SFU (2026-11-21)\n',
         'soft_positive: GTsoft is the positive set (conv/soft_positive; the main outputs until 2026-11-22). hard_ignore_soft (main outputs since 2026-11-23): GThard is the positive set and references in GTsoft & ~GThard are removed '
         'from the ranking (neither correct nor wrong). hard_strict: GThard is the positive set and a soft-only reference counts as wrong. Under both hard '
         'conventions the 35 StLucia queries without a hard positive are excluded from every metric (effective StLucia sources per seed, n = 10 / 50 / 100: '
         'query side 9 / 42 / 83, 9 / 42 / 84, 6 / 39 / 82; reference side 9 / 40 / 79, 10 / 40 / 80, 7 / 39 / 74 for seeds 1 / 2 / 3; the same for every '
         'magnitude). Corridor, ESSEX3IN1 and Pitts30k have no soft set distinct from the hard set and are identical under all three. d_gap of the drift '
         'ratio is the distance to the nearest reference outside GTsoft under every convention.\n',
         '## Baseline R@1 (T1)\n']
    for ds in DS:
        rows = []
        for r in T['soft_positive']['T1_baseline']:
            if r['dataset'] == ds:
                v = [next(x['R@1'] for x in T[c]['T1_baseline'] if x['dataset'] == ds and x['descriptor'] == r['descriptor']) for c, _ in TREES]
                rows.append([r['descriptor']] + v)
        S.append(f'### {ds}\n'); S.append(md(['descriptor'] + [c for c, _ in TREES], rows))
    S.append('## Descriptor-mean ladder (T3): paired ΔR@1 and survival, low / mid / high\n')
    for ds in DS:
        rows = []
        for c, _ in TREES:
            t = {r['magnitude']: r for r in T[c]['T3_decomposition_ladder'] if r['dataset'] == ds}
            g = lambda col: ' / '.join(f"{f(t[m][col]):+.3f}" if 'ΔR@1' in col else f"{f(t[m][col]):.3f}" for m in MAGS)
            rows.append([c, f"{f(t['high']['zero ΔR@1']):+.3f}", f"{f(t['high']['zero survival']):.3f}", t['high']['share of high loss: zero'], g('homography ΔR@1'), g('warp_only ΔR@1'),
                         g('genwarp ΔR@1'), g('genwarp survival')])
        S.append(f'### {ds}\n'); S.append(md(['convention', 'zero ΔR@1', 'zero survival', 'zero-pose share of GenWarp-high loss', 'homography ΔR@1', 'depth warp ΔR@1', 'GenWarp ΔR@1', 'GenWarp survival'], rows))
    S.append('## Spearman ρ between the zero-pose drift ratio and the zero-pose paired ΔR@1 (results/invariance.md)\n')
    rows = []
    for n, lab in ((40, 'PatchNetVLAD excluded, five datasets'), (48, 'PatchNetVLAD excluded, six datasets with Pitts30k'), (54, 'all descriptors, six datasets with Pitts30k'), (45, 'all descriptors')):
        row = [f'{n} cells ({lab})']
        for c, _ in TREES:
            m = re.search(r'over (\d+) dataset × descriptor cells \(' + re.escape(lab) + r'\): \*\*ρ = (-?[\d.]+)\*\* \(p = ([^)]*)\)', INV[c])
            row.append(f'{m.group(2)} (p = {m.group(3)})' if m else 'n/a')
        rows.append(row)
    S.append(md(['cell set'] + [c for c, _ in TREES], rows))
    S.append('## Cells with synth_only R@1 below baseline (T2 vs T1; 9 descriptors per dataset), low / mid / high\n')
    rows = []
    for ds in DS + ['all three (27 cells)']:
        row = [ds]
        for c, _ in TREES:
            b = {(r['dataset'], r['descriptor']): f(r['R@1']) for r in T[c]['T1_baseline']}
            sel = [r for r in T[c]['T2_synthetic_query'] if (r['dataset'] == ds or (ds.startswith('all') and r['dataset'] in DS))]
            row.append(' / '.join(str(sum(f(r['R@1 ' + m]) < b[(r['dataset'], r['descriptor'])] for r in sel)) for m in MAGS) + f' of {len(sel)}')
        rows.append(row)
    S.append(md(['dataset'] + [c for c, _ in TREES], rows))
    S.append('## Reference side (T5): range of the descriptor-mean ΔR@1 over n ∈ {10, 50, 100} × magnitude, and of the single cells\n')
    rows = []
    for ds in DS:
        row = [ds]
        for c, _ in TREES:
            t = [r for r in T[c]['T5_reference_side'] if r['dataset'] == ds]
            v = [f(r[f'ΔR@1 n={n}']) for r in t for n in (10, 50, 100)]; mm = [float(x) for r in t for n in (10, 50, 100) for x in re.findall(r'[-+][\d.]+', r[f'min / max cell n={n}'])]
            row.append(f'{min(v):+.3f}…{max(v):+.3f} (cells {min(mm):+.3f}…{max(mm):+.3f})')
        rows.append(row)
    S.append(md(['dataset'] + [c for c, _ in TREES], rows))
    S += controls_section()
    text = '\n'.join(S)
    for _, r in TREES:
        open(os.path.join(r, 'results', 'gt_convention_compare.md'), 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
