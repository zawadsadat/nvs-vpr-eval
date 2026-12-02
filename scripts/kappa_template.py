#!/usr/bin/env python
"""Score the manual GT audit: python audit/kappa.py  (reads audit/ratings.csv + audit/KEY.csv).

Prints the % same_place per stratum (dataset, magnitude, consensus flag) for each rater and overall, the rating
distribution, and Cohen's kappa between rater1 and rater2 (three categories, and binary same_place vs rest).
Allowed ratings: same_place, different_place, unrecognizable. Rows with an empty rating are skipped (and counted).
"""
import csv
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ALLOWED = {'same_place', 'different_place', 'unrecognizable'}


def kappa(a, b, cats):
    n = len(a)
    if n == 0:
        return float('nan')
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((sum(x == c for x in a) / n) * (sum(y == c for y in b) / n) for c in cats)
    return float('nan') if pe == 1 else (po - pe) / (1 - pe)


def main():
    key = {r['id']: r for r in csv.DictReader(open(os.path.join(HERE, 'KEY.csv')))}
    ratings = list(csv.DictReader(open(os.path.join(HERE, 'ratings.csv'))))
    bad = [(r['id'], c, r[c]) for r in ratings for c in ('rater1', 'rater2') if r[c] and r[c] not in ALLOWED]
    if bad:
        print('invalid ratings:', bad)
    for rater in ('rater1', 'rater2'):
        done = [r for r in ratings if r[rater] in ALLOWED]
        print(f'\n{rater}: {len(done)} of {len(ratings)} rated; distribution {dict(Counter(r[rater] for r in done))}')
        strata = defaultdict(list)
        for r in done:
            k = key[r['id']]
            strata[('all', '', '')].append(r[rater]); strata[(k['dataset'], '', '')].append(r[rater])
            strata[(k['dataset'], k['magnitude'], '')].append(r[rater]); strata[(k['dataset'], '', k['consensus_flag'])].append(r[rater])
            strata[('all', k['magnitude'], '')].append(r[rater]); strata[('all', '', k['consensus_flag'])].append(r[rater])
        print(f'  {"stratum":40s} n   %same_place  %different  %unrecognizable')
        for k in sorted(strata, key=lambda t: (t[0] != 'all', t)):
            v = strata[k]; n = len(v)
            print(f'  {"/".join(x for x in k if x):40s} {n:3d}   {100 * v.count("same_place") / n:5.1f}        {100 * v.count("different_place") / n:5.1f}       {100 * v.count("unrecognizable") / n:5.1f}')
    both = [r for r in ratings if r['rater1'] in ALLOWED and r['rater2'] in ALLOWED]
    a = [r['rater1'] for r in both]; b = [r['rater2'] for r in both]
    print(f"\nCohen's kappa over {len(both)} doubly rated views: 3-category {kappa(a, b, sorted(ALLOWED)):.3f}; "
          f"binary same_place vs rest {kappa([x == 'same_place' for x in a], [x == 'same_place' for x in b], [True, False]):.3f}")


if __name__ == '__main__':
    main()
