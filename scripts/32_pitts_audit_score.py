#!/usr/bin/env python
"""Validate, merge and score the Pitts30k audit (40 sheets A201-A240, SOURCE question: does the synthetic view show the
same place as its source?) -> audit/ratings_pitts.csv, results/audit_pitts.md. Reported separately from the 200-sheet
audit of the five original datasets (REFERENCE question); the two are never pooled. Imported by 17_tables.py for T9."""
import csv, os, sys
from collections import Counter
from math import sqrt
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUD = os.path.join(REPO, 'audit'); LABELS = ['same_place', 'different_place', 'unrecognizable']; MAGS = ['low', 'mid', 'high']
RAW = [('ratings_pitts_Zawad.csv', 'rater1'), ('ratings_pitts_Samiha.csv', 'rater2')]


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def kappa(a, b):
    """(kappa or None, raw agreement). None = not computable: expected agreement is 1 (no variance in the labels)."""
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in LABELS)
    return (None if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)), po


def key_rows():
    return [k for k in csv.DictReader(open(os.path.join(AUD, 'KEY.csv'))) if k['dataset'] == 'Pitts30k']


def validate_and_merge():
    key = key_rows(); ids = [k['id'] for k in key]; assert ids == [f'A{i}' for i in range(201, 241)]
    vals, problems, normalised = {}, [], []
    for fn, col in RAW:
        raw = list(csv.reader(open(os.path.join(AUD, fn), newline=''))); hdr, rows = raw[0], raw[1:]
        ci = hdr.index(col); got = [r[0] for r in rows]
        if len(rows) != 40: problems.append(f'{fn}: {len(rows)} rows')
        if set(got) != set(ids): problems.append(f'{fn}: id set differs (missing {sorted(set(ids) - set(got))}, extra {sorted(set(got) - set(ids))})')
        if len(set(got)) != len(got): problems.append(f'{fn}: duplicate ids')
        extra = [(r[0], j, r[j]) for r in rows for j in range(len(r)) if j not in (0, ci) and r[j].strip()]
        if extra: problems.append(f'{fn}: non-empty cells outside id / {col}: {extra}')
        for r in rows:
            v = r[ci]; n = v.strip().lower()
            if n == '': problems.append(f'{fn}: {r[0]} blank')
            elif n not in LABELS: problems.append(f'{fn}: {r[0]} unrecognised label {v!r}')
            else:
                if n != v: normalised.append((fn, r[0], v, n))
                vals.setdefault(r[0], {})[col] = n
    if problems:
        print('STOP: validation failed'); [print('  ', p) for p in problems]; sys.exit(1)
    with open(os.path.join(AUD, 'ratings_pitts.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['id', 'rater1', 'rater2']); w.writerows([[i, vals[i]['rater1'], vals[i]['rater2']] for i in ids])
    return normalised


def load():
    key = {k['id']: k for k in key_rows()}
    return [dict(id=r['id'], magnitude=key[r['id']]['magnitude'], flag=key[r['id']]['consensus_flag'], r1=r['rater1'], r2=r['rater2'],
                 both_same=r['rater1'] == r['rater2'] == 'same_place', both_not_same=r['rater1'] != 'same_place' and r['rater2'] != 'same_place')
            for r in csv.DictReader(open(os.path.join(AUD, 'ratings_pitts.csv')))]


def kappa_text(rows):
    k, po = kappa([r['r1'] for r in rows], [r['r2'] for r in rows])
    return ('not computable (no variance)' if k is None else f'{k:.3f}'), po


def md(header, rows):
    return '| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n' + '\n'.join('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows) + '\n'


def main():
    norm = validate_and_merge(); rows = load(); n = len(rows)
    print('validation: both files have 40 rows, ids A201–A240 = KEY.csv, canonical labels, no blanks, no duplicates; normalisations:', norm or 'none')
    kt, po = kappa_text(rows); dis = [r for r in rows if r['r1'] != r['r2']]

    def line(name, sel):
        m = len(sel); bn = sum(r['both_not_same'] for r in sel); lo, hi = wilson(bn, m)
        return [name, m, f"{100 * sum(r['r1'] == 'same_place' for r in sel) / m:.1f} %", f"{100 * sum(r['r2'] == 'same_place' for r in sel) / m:.1f} %",
                f"{100 * sum(r['both_same'] for r in sel) / m:.1f} %", f'{bn} / {m}', f'{100 * lo:.1f}–{100 * hi:.1f} %']
    T = [line('all 40', rows)] + [line(m, [r for r in rows if r['magnitude'] == m]) for m in MAGS] + \
        [line('consensus ' + f, [r for r in rows if r['flag'] == f]) for f in ('agree', 'disagree')]
    S = ['# Pitts30k audit: 40 query-side GenWarp views, two raters (2026-11-19)\n',
         '**Separate audit, different question, never pooled with results/audit.md.** Sheets (audit/sheets_pitts/, A201–A240) show source | synthetic only. '
         'Question: does the synthetic view show the same place as its SOURCE? (The 200-sheet audit of the five original datasets asked whether the view '
         'shows the same place as the inherited GT REFERENCE.) rater1 = Zawad, rater2 = Samiha (audit/ratings_pitts_*.csv as received; merged into '
         'audit/ratings_pitts.csv). Strata: 13 / 13 / 14 views at low / mid / high, balanced over descriptor-consensus agree / disagree.\n',
         '## Agreement\n',
         f"- raw agreement: **{po:.3f}** ({n - len(dis)} / {n}); disagreements: {len(dis)}\n- Cohen's κ: **{kt}**" +
         (' — both raters used a single label for all sheets, so the expected agreement is 1 and κ is undefined.' if kt.startswith('not') else '') + '\n'
         f"- marginals rater1 {dict(Counter(r['r1'] for r in rows))}, rater2 {dict(Counter(r['r2'] for r in rows))}\n",
         '## % same_place and the share not same_place by both raters (95 % Wilson interval)\n',
         md(['stratum', 'n', 'rater1 same_place', 'rater2 same_place', 'both same_place', 'both not same_place', '95 % Wilson'], T)]
    bn = sum(r['both_not_same'] for r in rows); lo, hi = wilson(bn, n)
    S.append(f'Both raters rated {bn} of {n} views not same_place; the 95 % Wilson interval is {100 * lo:.1f}–{100 * hi:.1f} %, i.e. with 40 sheets a label-noise rate '
             f'of up to {100 * hi:.1f} % cannot be excluded. This is not evidence of zero label noise. The interval is for the audited sample, which '
             f"oversamples consensus failures ({sum(r['flag'] == 'disagree' for r in rows)} of {n} against 11.1 % of the 9,000 Pitts30k views).\n")
    open(os.path.join(REPO, 'results', 'audit_pitts.md'), 'w').write('\n'.join(S)); print('\n'.join(S))


if __name__ == '__main__':
    main()
