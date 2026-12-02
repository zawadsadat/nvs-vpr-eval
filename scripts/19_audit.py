#!/usr/bin/env python
"""Score the completed 200-view manual GT audit -> results/audit.md, audit/disagreements.csv.

Inputs: audit/ratings.csv (id, rater1, rater2; merged from the two raters' files, see validate step in STATUS 2026-11-08)
and audit/KEY.csv (dataset, magnitude, consensus_flag = descriptor-consensus agree / disagree with the inherited GT).
Reports: Cohen's kappa (3-class, raw) and raw agreement; disagreements by label pair; per rater and for the two-rater
consensus (views where the raters agree) the label shares per dataset, magnitude, dataset x magnitude and consensus
flag; the label-noise bound = fraction of views rated not-same_place by BOTH raters with a 95 % Wilson interval.
Imported by scripts/17_tables.py for T9.
"""
import csv
import os
from collections import Counter, defaultdict
from math import sqrt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUD = os.path.join(REPO, 'audit')
LABELS = ['same_place', 'different_place', 'unrecognizable']
DATASETS = ['GardensPoint', 'StLucia', 'SFU', 'Corridor', 'ESSEX3IN1']
MAGS = ['low', 'mid', 'high']


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def kappa(a, b, cats=LABELS):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((sum(x == c for x in a) / n) * (sum(y == c for y in b) / n) for c in cats)
    return (po - pe) / (1 - pe), po


def load(write_adjudicated=False):
    """ratings + KEY + adjudication. adj = the agreed label where the raters agree, else the label in audit/adjudications.csv
    (id, adjudicated); '' if a disagreement is not adjudicated yet (then counted as NOT same_place, conservatively)."""
    key = {r['id']: r for r in csv.DictReader(open(os.path.join(AUD, 'KEY.csv')))}
    rat = list(csv.DictReader(open(os.path.join(AUD, 'ratings.csv'))))
    adjp = os.path.join(AUD, 'adjudications.csv')
    adj = {r['id']: r['adjudicated'].strip().lower() for r in csv.DictReader(open(adjp))} if os.path.exists(adjp) else {}
    assert all(v in LABELS or v == '' for v in adj.values()), adj
    import sys
    import numpy as np
    sys.path.insert(0, REPO)
    from nvsvpr import datasets
    splits = {}
    newflag = {a['path']: ('agree' if a['consensus_synth'] == '1' else 'disagree')
               for a in csv.DictReader(open(os.path.join(REPO, 'results', 'gt_agreement.csv'))) if a['side'] == 'query'}
    rows = []
    for r in rat:
        assert r['rater1'] in LABELS and r['rater2'] in LABELS, r
        k = key[r['id']]; agree = r['rater1'] == r['rater2']
        sp = splits.setdefault(k['dataset'], datasets.load(k['dataset']))
        q = sp.query_stem_to_index[k['source_stem']]; ri = sp.ref_stem_to_index[k['gt_ref_stem']]
        hard = np.where(np.asarray(sp.GThard)[:, q])[0]
        shown_hard = bool(np.asarray(sp.GThard)[ri, q]); offset = int(ri - hard[len(hard) // 2]) if hard.size else None
        a = r['rater1'] if agree else adj.get(r['id'], '')
        rows.append(dict(id=r['id'], dataset=k['dataset'], magnitude=k['magnitude'], flag=newflag.get(k['path'], k['consensus_flag']), flag_key=k['consensus_flag'],
                         gt_type=k['gt_type'], ref_index=int(ri), ref_stem=k['gt_ref_stem'], offset=offset, shown_hard=shown_hard,
                         r1=r['rater1'], r2=r['rater2'], agree=agree, adj=a,
                         both_same=r['rater1'] == 'same_place' and r['rater2'] == 'same_place',
                         both_not_same=r['rater1'] != 'same_place' and r['rater2'] != 'same_place',
                         adj_same=a == 'same_place', adj_not_same=a != 'same_place'))
    if write_adjudicated:
        with open(os.path.join(AUD, 'ratings.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['id', 'rater1', 'rater2', 'adjudicated'])
            for r in rows:
                w.writerow([r['id'], r['r1'], r['r2'], r['adj']])
    return rows


def population_wrong_share(side='query'):
    """share of query-side views whose descriptor consensus misses the inherited GT (results/gt_agreement.csv)."""
    q = [r for r in csv.DictReader(open(os.path.join(REPO, 'results', 'gt_agreement.csv'))) if side is None or r['side'] == side]
    return 1 - sum(int(r['consensus_synth']) for r in q) / len(q), len(q)


def reweighted_noise(rows):
    """stratified estimate of the whole-population not-same_place rate (adjudicated labels): the audit drew 94 consensus-wrong
    and 106 consensus-right views, so the two strata's rates are reweighted by their population shares."""
    pw, nq = population_wrong_share()
    w = [r for r in rows if r['flag'] == 'disagree']; c = [r for r in rows if r['flag'] == 'agree']
    rw = sum(r['adj_not_same'] for r in w) / len(w); rc = sum(r['adj_not_same'] for r in c) / len(c)
    return dict(p_wrong=pw, n_pop=nq, rate_wrong=rw, n_wrong=len(w), k_wrong=sum(r['adj_not_same'] for r in w),
                rate_right=rc, n_right=len(c), k_right=sum(r['adj_not_same'] for r in c), est=pw * rw + (1 - pw) * rc)


def md(header, rows):
    return '| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n' + '\n'.join('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows) + '\n'


def shares(vals):
    n = len(vals)
    return [n] + [f'{100 * vals.count(l) / n:.1f} %' if n else 'n/a' for l in LABELS]


def strata(rows, keyf, order):
    g = defaultdict(list)
    for r in rows:
        g[keyf(r)].append(r)
    return [(k, g[k]) for k in order if k in g]


def share_table(rows, keyf, order, name):
    out = []
    for k, sel in strata(rows, keyf, order):
        out.append([k if isinstance(k, str) else ' × '.join(k)] + shares([r['r1'] for r in sel]) + shares([r['r2'] for r in sel])[1:]
                   + [sum(r['agree'] for r in sel)] + shares([r['adj'] for r in sel])[1:] + [sum(r['adj'] == '' for r in sel)])
    return md([name, 'n', 'rater1 same', 'rater1 diff', 'rater1 unrec', 'rater2 same', 'rater2 diff', 'rater2 unrec', 'n agree', 'adj same', 'adj diff', 'adj unrec', 'unadjudicated'], out)


def body(rows):
    """all sections of the report for one set of audit items."""
    a = [r['r1'] for r in rows]; b = [r['r2'] for r in rows]
    k3, po = kappa(a, b)
    kb, _ = kappa([x == 'same_place' for x in a], [x == 'same_place' for x in b], [True, False])
    dis = [r for r in rows if not r['agree']]
    pairs = Counter((r['r1'], r['r2']) for r in dis)
    S = ['## Agreement\n',
         f"- Cohen's κ (3-class, raw): **{k3:.3f}**; binary same_place vs rest: {kb:.3f}\n- raw agreement: **{po:.3f}** ({sum(r['agree'] for r in rows)} / {len(rows)})\n"
         f"- marginals rater1 {dict(Counter(a))}, rater2 {dict(Counter(b))}\n"
         f"- disagreements by label pair (rater1, rater2): {', '.join(f'{p[0]} / {p[1]}: {c}' for p, c in pairs.items()) or 'none'}\n",
         md(['id', 'dataset', 'magnitude', 'consensus_flag', 'rater1', 'rater2'], [[r['id'], r['dataset'], r['magnitude'], r['flag'], r['r1'], r['r2']] for r in dis]),
         '## Label shares per rater and adjudicated\n',
         share_table(rows, lambda r: 'all', ['all'], 'all'),
         share_table(rows, lambda r: r['dataset'], DATASETS, 'dataset'),
         share_table(rows, lambda r: r['magnitude'], MAGS, 'magnitude'),
         share_table(rows, lambda r: (r['dataset'], r['magnitude']), [(d, m) for d in DATASETS for m in MAGS], 'dataset × magnitude'),
         '## Split by the descriptor-consensus flag\n',
         share_table(rows, lambda r: r['flag'], ['agree', 'disagree'], 'consensus flag'),
         share_table(rows, lambda r: (r['magnitude'], r['flag']), [(m, f) for m in MAGS for f in ['agree', 'disagree']], 'magnitude × flag'),
         share_table(rows, lambda r: (r['dataset'], r['flag']), [(d, f) for d in DATASETS for f in ['agree', 'disagree']], 'dataset × flag')]
    wrong = [r for r in rows if r['flag'] == 'disagree']
    wc = [r for r in wrong if r['agree']]
    ks = sum(r['adj_same'] for r in wrong); kn = sum(r['adj_not_same'] for r in wrong); kd = sum(not r['agree'] for r in wrong)
    lo, hi = wilson(ks, len(wrong))
    S.append('### The number that matters: views the descriptor consensus got WRONG (adjudicated labels)\n')
    invalid = ', '.join(f"{r['id']} {r['dataset']} {r['magnitude']} {r['r1']}/{r['r2']}" for r in wrong if r['adj_not_same']) or 'none'
    S.append(f'- n = {len(wrong)} views with consensus_flag = disagree.\n'
             f'- adjudicated same_place (recognition failure, label valid): **{ks} / {len(wrong)} = {100 * ks / len(wrong):.1f} %** (95 % Wilson {100 * lo:.1f}–{100 * hi:.1f} %)\n'
             f'- adjudicated not same_place (label invalid): {kn} / {len(wrong)} = {100 * kn / len(wrong):.1f} % ({invalid})\n'
             f'- raters disagreed on: {kd} / {len(wrong)}\n'
             f'- per rater: rater1 same_place {100 * sum(r["r1"] == "same_place" for r in wrong) / len(wrong):.1f} %, rater2 {100 * sum(r["r2"] == "same_place" for r in wrong) / len(wrong):.1f} %\n')
    out = []
    for m, sel in strata(wrong, lambda r: r['magnitude'], MAGS):
        s = sum(r['adj_same'] for r in sel); lo, hi = wilson(s, len(sel))
        out.append([m, len(sel), s, f'{100 * s / len(sel):.1f} %', f'{100 * lo:.1f}–{100 * hi:.1f} %', sum(r['adj_not_same'] for r in sel), sum(not r['agree'] for r in sel)])
    S.append(md(['magnitude (consensus wrong)', 'n', 'adj same_place', '%', '95 % Wilson', 'adj not same', 'raters disagreed'], out))
    S.append('## Label-noise bound: fraction of views whose adjudicated label is not same_place (raw column: not same_place by BOTH raters)\n')
    out = []
    for name, sel in [(f'all {len(rows)}', rows)] + [(f'{m}', [r for r in rows if r['magnitude'] == m]) for m in MAGS] + [('consensus wrong (disagree)', wrong), ('consensus right (agree)', [r for r in rows if r['flag'] == 'agree'])]:
        kk = sum(r['adj_not_same'] for r in sel); lo, hi = wilson(kk, len(sel))
        kb = sum(r['both_not_same'] for r in sel); lob, hib = wilson(kb, len(sel))
        k1 = sum(r['r1'] != 'same_place' or r['r2'] != 'same_place' for r in sel); lo1, hi1 = wilson(k1, len(sel))
        out.append([name, len(sel), kk, f'{100 * kk / len(sel):.1f} %', f'{100 * lo:.1f}–{100 * hi:.1f} %', kb, f'{100 * kb / len(sel):.1f} %', f'{100 * lob:.1f}–{100 * hib:.1f} %',
                    k1, f'{100 * k1 / len(sel):.1f} %', f'{100 * lo1:.1f}–{100 * hi1:.1f} %'])
    S.append(md(['stratum', 'n', 'adj not same', '%', '95 % Wilson', 'both raters not same', '%', '95 % Wilson', 'either rater not same', '%', '95 % Wilson'], out))
    S.append('Adjudicated not-same views (and unadjudicated disagreements), with the descriptor-consensus flag:\n')
    S.append(md(['id', 'dataset', 'magnitude', 'consensus_flag', 'gt_type', 'rater1', 'rater2', 'adjudicated'],
                [[r['id'], r['dataset'], r['magnitude'], r['flag'], r['gt_type'], r['r1'], r['r2'], r['adj'] or '(unadjudicated)'] for r in rows if r['adj_not_same']]))
    rw = reweighted_noise(rows)
    S.append('## Reweighted whole-population label-noise ESTIMATE (not a measured bound)\n')
    S.append(f"The audit sampled {rw['n_wrong']} consensus-wrong and {rw['n_right']} consensus-right views, whereas consensus-wrong views are "
             f"{100 * rw['p_wrong']:.1f} % of the {rw['n_pop']:,} query-side views in results/gt_agreement.csv (the audited population; "
             f"both sides together give {100 * population_wrong_share(None)[0]:.1f} %). Reweighting the two strata's adjudicated not-same_place rates by the population shares: "
             f"{100 * rw['p_wrong']:.1f} % × {100 * rw['rate_wrong']:.1f} % ({rw['k_wrong']} / {rw['n_wrong']}) + {100 * (1 - rw['p_wrong']):.1f} % × "
             f"{100 * rw['rate_right']:.1f} % ({rw['k_right']} / {rw['n_right']}) = **{100 * rw['est']:.2f} %**. This is a model-based estimate "
             f"(assumes the audited views are representative within each stratum, 13–14 per cell; the consensus-right stratum has {rw['k_right']} "
             f"not-same view(s) in {rw['n_right']}), not a measured bound; the measured bound stays the raw {100 * sum(r['both_not_same'] for r in rows) / len(rows):.1f} % "
             f"(both raters not same_place) with its Wilson interval above.\n")
    return S


def main():
    rows = load(write_adjudicated=True)
    dis = [r for r in rows if not r['agree']]
    with open(os.path.join(AUD, 'disagreements.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['id', 'dataset', 'magnitude', 'consensus_flag', 'rater1', 'rater2'])
        for r in dis:
            w.writerow([r['id'], r['dataset'], r['magnitude'], r['flag'], r['r1'], r['r2']])
    S = ['# Manual GT audit: 200 query-side GenWarp views, two raters (2026-11-08)\n',
         '**Two audits, two questions, never pooled.** This file scores the 200-sheet audit of the five original datasets, which asked the '
         'REFERENCE question: does the synthetic view show the same place as the inherited GT reference? The Pitts30k audit (40 sheets, '
         'A201–A240, audit/sheets_pitts/, source | synthetic only) asks the SOURCE question: does the synthetic view show the same place as its '
         'source? (A 25 m positive set need not contain a database view with overlapping content, so a reference panel would test view overlap, '
         'not label inheritance.) The two are reported separately; none of the numbers below includes a Pitts30k sheet.\n',
         'Sheets: source query | synthetic view | inherited GT reference. Question: does the synthetic view show the same place as the '
         'inherited reference? rater1 = Zawad, rater2 = Samiha (audit/ratings--*.csv as received; merged into audit/ratings.csv). '
         '"adj" = adjudicated label: the agreed label where the raters agree, the adjudicated label from audit/adjudications.csv where they '
         'do not (an unadjudicated disagreement counts as NOT same_place; the "unadjudicated" column counts them). κ and raw agreement are '
         'always computed on the raw ratings. consensus_flag = whether the descriptor consensus '
         '(≥ 2 of PatchNetVLAD, EigenPlaces, SALAD) retrieved the inherited GT for the synthetic view (agree) or not (disagree).\n']
    S.append('consensus_flag in this file is recomputed from the current results/gt_agreement.csv (ESSEX3IN1 uses its one-to-one GT since 2026-11-19 and Corridor its hard GT since 2026-11-21); '
             f"{sum(r['flag'] != r['flag_key'] for r in rows)} of {len(rows)} items changed flag relative to audit/KEY.csv "
             f"({', '.join(sorted(r['id'] + ' ' + r['dataset'] for r in rows if r['flag'] != r['flag_key'])) or 'none'}). KEY.csv and the ratings are unchanged; nothing was re-rated.\n")
    S.append('## Reference shown on the sheet: ESSEX3IN1 and Corridor items\n')
    S.append('offset = shown reference index − (centre) hard positive index of the source query; hard = the shown reference is a hard positive.\n')
    for ds in ('ESSEX3IN1', 'Corridor'):
        S.append(f'### {ds}\n')
        S.append(md(['id', 'magnitude', 'shown reference index', 'offset from hard positive', 'hard', 'rater1', 'rater2'],
                    [[r['id'], r['magnitude'], r['ref_index'], f"{r['offset']:+d}" if r['offset'] is not None else 'no hard positive', 'yes' if r['shown_hard'] else 'no', r['r1'], r['r2']]
                     for r in rows if r['dataset'] == ds]))
    nb = [r for r in rows if not r['shown_hard']]
    S.append(f"Items whose shown reference is not a hard positive: {len(nb)} of {len(rows)} ({dict(Counter(r['dataset'] for r in nb))}).\n")
    S.append(f'# (a) All {len(rows)} items as rated\n'); S += body(rows)
    rb = [r for r in rows if r['shown_hard']]
    S.append(f'# (b) Excluding the {len(rows) - len(rb)} items whose shown reference is not a hard positive ({len(rb)} items)\n'); S += body(rb)
    text = '\n'.join(S)
    open(os.path.join(REPO, 'results', 'audit.md'), 'w').write(text)
    print(text); print('wrote results/audit.md, audit/disagreements.csv')


if __name__ == '__main__':
    main()
