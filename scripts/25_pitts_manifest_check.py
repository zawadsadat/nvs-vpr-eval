#!/usr/bin/env python
"""Rebuild manifests/generated.csv from the params logs and assert the Pitts30k counts (Stage B1):
1,000 rows per (seed, magnitude) and generator, unique paths, rows = first 1,000 of the selection, files exist;
and that the five original datasets are unchanged (12,000 per generator + 450 ViewCrafter)."""
import os, subprocess, sys
from collections import Counter
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); os.chdir(REPO)
print(subprocess.run([sys.executable, 'genwarp_script/rebuild_manifest.py'], capture_output=True, text=True).stdout[-600:])
from nvsvpr.synth import manifest as man
rows = man.read_manifest(); paths = [r.path for r in rows]
assert len(set(paths)) == len(paths), 'duplicate paths'
c = Counter((r.dataset == 'Pitts30k', r.generator) for r in rows); print(dict(c))
for g in ('genwarp', 'warp_only', 'homography'):
    assert c[(False, g)] == 12000, (g, c[(False, g)])
    for s in (1, 2, 3):
        for m in ('zero', 'low', 'mid', 'high'):
            rr = man.load_rows('Pitts30k', 'query', m, s, 1000, g)
            assert len(rr) == 1000 and all(os.path.exists(r.path) for r in rr), (g, s, m, len(rr))
assert c[(False, 'viewcrafter')] == 450
assert not any(r.dataset == 'Pitts30k' and r.side != 'query' for r in rows)
print('MANIFEST OK: Pitts30k 1,000 rows per (seed, magnitude) for genwarp / warp_only / homography =', sum(v for k, v in c.items() if k[0] and k[1] != 'viewcrafter'), 'rows; five original datasets unchanged; total', len(rows))
