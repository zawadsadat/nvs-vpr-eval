#!/usr/bin/env python
"""ViewCrafter vs GenWarp on the SAME 50 sources (query side, seed 1, first 50 of the selection) ->
results/viewcrafter_compare.md, plus a marked "ViewCrafter" section appended to results/summary_ladder.md and
results/invariance.md (replaced on re-runs).

Ladder: per dataset x magnitude (zero / mid / high) x descriptor, paired dR@1 = R@1(synthetic) - R@1(source) and
survival from the n = 50 rank files of both generators (the source ranks are asserted identical, i.e. same sources).
Invariance (zero): d_self / d_gap / ratio / frac per descriptor for both generators on the same 50 sources
(definitions as in 07_invariance.py; genwarp zero set rows 1..50 = the viewcrafter rows by nested selection).
"""
import csv
import importlib.util
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DESCRIPTORS, datasets, features
from nvsvpr.synth import manifest as man

DS = ['GardensPoint', 'Corridor', 'SFU'] + (['Pitts30k'] if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'ranks', 'Pitts30k__SALAD__query__synth_only__viewcrafter__high__s1__n50.csv')) else [])
MAGS = ['zero', 'mid', 'high']
GENS = ['genwarp', 'viewcrafter']
N, SEED = 50, 1
RANKS = os.path.join(REPO, 'results', 'ranks')
OUT = os.path.join(REPO, 'results', 'viewcrafter_compare.md')
MARK0, MARK1 = '<!-- viewcrafter:start -->', '<!-- viewcrafter:end -->'

spec = importlib.util.spec_from_file_location('inv', os.path.join(REPO, 'scripts', '07_invariance.py'))
inv = importlib.util.module_from_spec(spec); spec.loader.exec_module(inv)


def md(header, rows):
    return '| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n' + '\n'.join('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows) + '\n'


def ranks(ds, d, gen, mag):
    p = os.path.join(RANKS, f'{ds}__{d}__query__synth_only__{gen}__{mag}__s{SEED}__n{N}.csv')
    if not os.path.exists(p):
        return None
    rk = [r for r in csv.DictReader(open(p, newline='')) if r['rank'] != '']
    r = np.array([int(x['rank']) if x['rank'] else 10 ** 6 for x in rk]); sr = np.array([int(x['source_rank']) for x in rk])
    return r, sr


def replace_section(path, section):
    s = open(path).read() if os.path.exists(path) else ''
    if MARK0 in s and MARK1 in s:
        s = s[:s.index(MARK0)] + MARK0 + '\n' + section + '\n' + MARK1 + s[s.index(MARK1) + len(MARK1):]
    else:
        s = s.rstrip('\n') + '\n\n' + MARK0 + '\n' + section + '\n' + MARK1 + '\n'
    open(path, 'w').write(s)


def main():
    S = [f'# ViewCrafter vs GenWarp on the same {N} sources (query side, seed {SEED}, first {N} of the selection)\n\n'
         'paired ΔR@1 = R@1 of the synthetic views − R@1 of their sources (same sources for both generators, asserted); '
         'survival = P(synthetic R@1 correct | source correct). ViewCrafter: 50 DDIM steps, fp16, d_theta = −ele, d_r = r / D_zoe, frame 24.\n']
    # apparent motion (results/apparent_motion.csv from 16_apparent_motion.py): median flow / diagonal per cell
    AM = {}
    amp = os.path.join(REPO, 'results', 'apparent_motion.csv')
    if os.path.exists(amp):
        acc = {}
        for r in csv.DictReader(open(amp)):
            acc.setdefault((r['dataset'], r['magnitude'], r['generator']), []).append(float(r['flow_norm']))
        AM = {k: float(np.median(v)) for k, v in acc.items()}
    # ladder, descriptor mean
    rows, per = [], []
    for ds in DS:
        for mag in MAGS:
            cells = []
            for gen in GENS:
                pd_, sv = [], []
                for d in DESCRIPTORS:
                    rk = ranks(ds, d, gen, mag)
                    if rk is None:
                        continue
                    r, sr = rk
                    if gen == 'viewcrafter':
                        rg = ranks(ds, d, 'genwarp', mag)
                        if rg is not None:
                            assert np.array_equal(rg[1], sr), f'source ranks differ: {ds} {d} {mag}'
                    pd_.append((r == 1).mean() - (sr == 1).mean()); ok = sr == 1
                    sv.append((r[ok] == 1).mean() if ok.any() else np.nan)
                    per.append((ds, mag, gen, d, pd_[-1], sv[-1]))
                cells += [f'{np.mean(pd_):+.3f}' if pd_ else 'n/a', f'{np.nanmean(sv):.3f}' if sv else 'n/a']
                cells_num = cells
            # apparent motion columns (mid / high only; zero has no displacement)
            g_fl, v_fl = AM.get((ds, mag, 'genwarp')), AM.get((ds, mag, 'viewcrafter'))
            g0, v0 = AM.get((ds, 'zero', 'genwarp'), 0.0), AM.get((ds, 'zero', 'viewcrafter'), 0.0)
            if g_fl and v_fl and mag != 'zero':
                gn, vn = g_fl - g0, v_fl - v0                      # net of the re-rendering floor
                ratio = vn / gn if gn > 0 else float('nan')
                status = 'matched' if np.isfinite(ratio) and 0.75 <= ratio <= 1.25 else 'not displacement-matched'
                g_d = float(cells[0]); v_d = float(cells[2])
                cells += [f'{100 * gn:.2f} %', f'{100 * vn:.2f} %', f'{ratio:.2f}', status, f'{g_d / (100 * gn):+.3f}', f'{v_d / (100 * vn):+.3f}']
            else:
                cells += ['–'] * 6
            rows.append([ds, mag] + cells)
    S.append('## Ladder, descriptor mean (9 descriptors), with apparent motion NET of re-rendering (16_apparent_motion.py)\n\n'
             'net motion = median Farneback flow / diagonal at the magnitude − the same at zero pose (re-rendering floor: GenWarp 0.22–0.60 %, '
             'ViewCrafter 0.02–0.04 %); "matched" = ViewCrafter net motion within ±25 % of GenWarp\'s; ΔR@1 / motion = paired ΔR@1 per 1 % of diagonal of net motion.\n')
    S.append(md(['dataset', 'magnitude', 'genwarp paired ΔR@1', 'genwarp survival', 'viewcrafter paired ΔR@1', 'viewcrafter survival',
                 'GW net motion', 'VC net motion', 'VC/GW net', 'displacement', 'GW ΔR@1 / motion', 'VC ΔR@1 / motion'], rows))
    S.append('## Ladder per descriptor: paired ΔR@1 (genwarp / viewcrafter)\n')
    rows = []
    for ds in DS:
        for mag in MAGS:
            cells = []
            for d in DESCRIPTORS:
                g = [p for p in per if p[:4] == (ds, mag, 'genwarp', d)]; v = [p for p in per if p[:4] == (ds, mag, 'viewcrafter', d)]
                cells.append(f"{g[0][4]:+.2f} / {v[0][4]:+.2f}" if g and v else 'n/a')
            rows.append([ds, mag] + cells)
    S.append(md(['dataset', 'magnitude'] + DESCRIPTORS, rows))
    S.append('## Ladder per descriptor: survival (genwarp / viewcrafter)\n')
    rows = []
    for ds in DS:
        for mag in MAGS:
            cells = []
            for d in DESCRIPTORS:
                g = [p for p in per if p[:4] == (ds, mag, 'genwarp', d)]; v = [p for p in per if p[:4] == (ds, mag, 'viewcrafter', d)]
                cells.append(f"{g[0][5]:.2f} / {v[0][5]:.2f}" if g and v else 'n/a')
            rows.append([ds, mag] + cells)
    S.append(md(['dataset', 'magnitude'] + DESCRIPTORS, rows))

    # invariance at zero on the 50 sources
    S.append('## Re-rendering invariance at zero pose on the same 50 sources: ratio = mean d_self / mean d_gap (frac = P(d_self > d_gap))\n')
    rows = []
    for ds in DS:
        sp = datasets.load(ds); qidx = {s: i for i, s in enumerate(sp.query_stems)}; GT = np.asarray(sp.GTsoft_file)
        vrows = man.load_rows(ds, 'query', 'zero', SEED, N, 'viewcrafter'); grows = man.load_rows(ds, 'query', 'zero', SEED, N, 'genwarp')
        assert [r.source_stem for r in vrows] == [r.source_stem for r in grows]
        qi = np.array([qidx[r.source_stem] for r in vrows])
        for d in DESCRIPTORS:
            Fq, Fr = features.load_cached(ds, d, 'real_query'), features.load_cached(ds, d, 'real_ref')
            Fv = features.load_cached(ds, d, features.synth_set_id('viewcrafter', 'query', 'zero', SEED, ds))
            Fg = features.load_cached(ds, d, features.synth_set_id('genwarp', 'query', 'zero', SEED, ds))
            if Fq is None or Fv is None or Fg is None:
                rows.append([ds, d] + ['n/a'] * 6); continue
            gap = np.array([inv.dist_to_set(d, Fq[q], Fr[np.where(GT[:, q] == 0)[0]]).min() for q in qi])
            dg = inv.dist_rows(d, Fq[qi], Fg[:N]); dv = inv.dist_rows(d, Fq[qi], Fv[:N])
            rows.append([ds, d, f'{np.nanmean(dg):.4f}', f'{np.nanmean(dv):.4f}', f'{np.nanmean(gap):.4f}',
                         f'{np.nanmean(dg) / np.nanmean(gap):.2f} ({np.nanmean(dg > gap):.2f})', f'{np.nanmean(dv) / np.nanmean(gap):.2f} ({np.nanmean(dv > gap):.2f})',
                         f'{np.nanmean(dv) / np.nanmean(dg):.2f}'])
    S.append(md(['dataset', 'descriptor', 'd_self genwarp', 'd_self viewcrafter', 'd_gap', 'ratio genwarp (frac)', 'ratio viewcrafter (frac)', 'd_self VC / GW'], rows))
    text = '\n'.join(S)
    open(OUT, 'w').write(text)
    replace_section(os.path.join(REPO, 'results', 'summary_ladder.md'), '## ViewCrafter (second generator) on the same 50 sources — see results/viewcrafter_compare.md\n\n' + ''.join(S[1:3]))
    replace_section(os.path.join(REPO, 'results', 'invariance.md'), '## ViewCrafter (second generator), zero pose on the same 50 sources — see results/viewcrafter_compare.md\n\n' + S[-2] + S[-1])
    print('wrote', OUT, 'and appended marked sections to summary_ladder.md / invariance.md')
    print(text)


if __name__ == '__main__':
    main()
