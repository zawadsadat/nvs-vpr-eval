#!/usr/bin/env python
"""DIAGNOSTIC ONLY (not used in any result): Pitts30k real-query baseline with NetVLAD pittsburgh_WPCA512 instead of the
project's mapillary_WPCA512, to check the NetVLAD pipeline against the published Pitts30k number.
Features go to features/Pitts30k/NetVLAD_pittsburghWPCA512_diag/. Prints R@1 / R@5 / R@10."""
import os, sys
import numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); os.chdir(REPO)
from nvsvpr import datasets, features
from nvsvpr.eval.metrics import recall_at_k
from feature_extraction.feature_extractor_patchnetvlad import PatchNetVLADFeatureExtractor
NPCS = sys.argv[1] if len(sys.argv) > 1 else '512'     # 2026-11-23: also 4096 (HF pitts_WPCA4096.pth.tar saved as pittsburgh_WPCA4096.pth.tar)
cfg = features._pnv_config('netvlad'); cfg['global_params']['resumePath'] = './pretrained_models/pittsburgh_WPCA'   # in memory only
cfg['global_params']['num_pcs'] = NPCS
fe = PatchNetVLADFeatureExtractor(cfg); sp = datasets.load('Pitts30k'); out = {}
for sid, paths in (('real_ref', sp.ref_paths), ('real_query', sp.query_paths)):
    p = os.path.join(REPO, 'features', 'Pitts30k', f'NetVLAD_pittsburghWPCA{NPCS}_diag', sid + '.npy')
    if not os.path.exists(p):
        D = np.concatenate([np.asarray(fe.compute_features(features.read_images(paths[i:i + 64]))) for i in range(0, len(paths), 64)], 0)
        features._save(p, D.astype(np.float32))
    out[sid] = np.load(p)
db = out['real_ref'] / np.linalg.norm(out['real_ref'], axis=1, keepdims=True); q = out['real_query'] / np.linalg.norm(out['real_query'], axis=1, keepdims=True)
S = (db @ q.T).astype(np.float32)
rec = {f'R@{k}': recall_at_k(S, sp.GTsoft, k) for k in (1, 5, 10)}
print(f'NetVLAD pittsburgh_WPCA{NPCS} on Pitts30k test (6,816 queries): ' + ' '.join(f'{k}={v:.4f}' for k, v in rec.items()))
import json; json.dump(dict(num_pcs=int(NPCS), dim=int(db.shape[1]), **rec), open(os.path.join(REPO, 'results', f'netvlad_pitts_pittsburgh{NPCS}.json'), 'w'))
