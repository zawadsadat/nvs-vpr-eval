#!/usr/bin/env python
"""Merge the per-task ViewCrafter params logs (viewcrafter_params_log.part<start>.csv, written by the split array tasks)
into viewcrafter_params_log.csv for the Pitts30k folders, assert 50 rows per magnitude in selection order, then rebuild
the manifest and re-run the count assertions."""
import csv, os, subprocess, sys
from glob import glob
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); os.chdir(REPO)
from nvsvpr.synth import manifest as man
order = man.selection_order('Pitts30k', 'query', 1)[:50]
for mag in ['zero', 'mid', 'high']:
    d = os.path.join(REPO, 'Generatedviews_viewcrafter', 'seed1', f'Pitts30k_query_50_{mag}')
    rows = []
    for p in sorted(glob(os.path.join(d, 'viewcrafter_params_log.part*.csv'))):
        rows += list(csv.DictReader(open(p)))
    rows.sort(key=lambda r: int(r['idx']))
    assert [r['source_stem'] for r in rows] == order, (mag, len(rows))
    assert all(os.path.exists(os.path.join(d, r['out_file'])) for r in rows)
    with open(os.path.join(d, 'viewcrafter_params_log.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(mag, len(rows), 'rows; seconds per view median', sorted(float(r['seconds_per_view']) for r in rows)[25], 'peak VRAM max', max(float(r['peak_vram_gb']) for r in rows))
print(subprocess.run([sys.executable, 'scripts/25_pitts_manifest_check.py'], capture_output=True, text=True).stdout[-700:])
for mag in ['zero', 'mid', 'high']:
    assert len(man.load_rows('Pitts30k', 'query', mag, 1, 50, 'viewcrafter')) == 50
print('VIEWCRAFTER PITTS OK: 150 rows')
