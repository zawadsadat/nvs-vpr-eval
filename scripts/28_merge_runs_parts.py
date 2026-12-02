#!/usr/bin/env python
"""Append results/runs_parts/*.csv (written by the parallel Pitts30k evaluation jobs) to results/runs.csv, once.
A part is skipped if its first data row is already present in runs.csv (idempotent)."""
import csv, os, sys
from glob import glob
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
main = os.path.join(REPO, 'results', 'runs.csv')
have = set(open(main).read().split('\n'))
PARTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, 'results', 'runs_parts')   # optional: another parts directory
for p in sorted(glob(os.path.join(PARTS, '*.csv'))):
    lines = [l for l in open(p).read().split('\n') if l]
    hdr, body = lines[0], lines[1:]
    assert hdr == open(main).readline().strip(), p
    new = [l for l in body if l not in have]
    with open(main, 'a') as f:
        f.write(''.join(l + '\n' for l in new))
    have.update(new); print(os.path.basename(p), len(body), 'rows,', len(new), 'appended')
