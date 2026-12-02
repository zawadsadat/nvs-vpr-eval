#!/usr/bin/env python
"""PatchNetVLAD on Pitts30k with its published protocol: NetVLAD (global) retrieval, then local-match re-ranking of
the top 100 database images. Exhaustive local matching against 10,000 references is not feasible, so this replaces the
exhaustive S blocks used on the five small datasets, ON THIS DATASET ONLY.

  python scripts/21_pitts_pnv.py --ref                      # database global + patch descriptors (memmap, ~19 GB scratch)
  python scripts/21_pitts_pnv.py --sources 1 --n 100        # first n sources of the seed-1 selection (real queries)
  python scripts/21_pitts_pnv.py --set genwarp_query_mid_s1_n1000   # a synthetic query set from the manifest (Stage B)

Output per query set: features/Pitts30k/PatchNetVLAD/<set_id>.npy (global) and S_<set_id>__real_ref.npy, a full
(10000 x n) similarity block that nvsvpr.eval.compose reads like any other PatchNetVLAD S block:
  top-100 candidates: local-match score (higher = better), shifted so every candidate ranks above every non-candidate
  other database images: the global (NetVLAD-WPCA512) cosine similarity, i.e. their retrieval order is kept.
Query patch descriptors are held in memory only; the database patches are the only large scratch file.
"""
import argparse
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); os.chdir(REPO)
from nvsvpr import datasets, features
from nvsvpr.synth import manifest as man

DS, TOPK, BATCH = 'Pitts30k', 100, 32


def ref_files():
    return features.feature_path(DS, 'PatchNetVLAD', 'real_ref'), features.patches_path(DS, 'real_ref')


def ensure_ref(desc, sp):
    gp, pp = ref_files(); done = pp + '.done'
    if os.path.exists(done) and os.path.exists(gp):
        return
    os.makedirs(os.path.dirname(pp), exist_ok=True)
    G = None; P = None; t0 = time.time()
    for i in range(0, sp.n_ref, BATCH):
        g, p = desc.extract_both(sp.ref_paths[i:i + BATCH])
        if P is None:
            G = np.zeros((sp.n_ref, g.shape[1]), np.float32)
            P = np.lib.format.open_memmap(pp, mode='w+', dtype=np.float32, shape=(sp.n_ref,) + p.shape[1:])
        G[i:i + len(g)] = g; P[i:i + len(p)] = p
        if (i // BATCH) % 50 == 0:
            print(f'  ref {i + len(g)}/{sp.n_ref} ({time.time() - t0:.0f}s)', flush=True)
    P.flush(); del P
    features._save(gp, G); open(done, 'w').write('ok\n')
    print(f'ref patches written: {pp} ({os.path.getsize(pp) / 2 ** 30:.1f} GiB, {time.time() - t0:.0f}s)', flush=True)


def load_db():
    gp, pp = ref_files(); Gdb = np.load(gp)
    t0 = time.time(); Pdb = np.load(pp)          # ~18 GiB in RAM: per-pair reads from the NFS memmap cost ~50 ms each
    print(f'database patches loaded into RAM ({time.time() - t0:.0f}s)', flush=True)
    return Gdb, Pdb


def rerank(desc, set_id, paths, db=None):
    from patchnetvlad.models.local_matcher import normalise_func, calc_keypoint_centers_from_patches
    from patchnetvlad.tools.patch_matcher import PatchMatcher
    import torch
    Gdb, Pdb = db if db is not None else load_db()
    fe = desc._make(); cfg = fe.config
    patch_sizes = [int(s) for s in cfg['global_params']['patch_sizes'].split(',')]; strides = [int(s) for s in cfg['global_params']['strides'].split(',')]
    weights = np.array(cfg['feature_match']['patchWeights2Use'].split(',')).astype(float)
    kp, ind = calc_keypoint_centers_from_patches(cfg['feature_match'], patch_sizes[0], patch_sizes[0], strides[0], strides[0])
    matcher = PatchMatcher(cfg['feature_match']['matcher'], patch_sizes, strides, [kp], [ind])
    dbn = Gdb / np.linalg.norm(Gdb, axis=1, keepdims=True)
    S = np.empty((Gdb.shape[0], len(paths)), np.float32); Gq = np.zeros((len(paths), Gdb.shape[1]), np.float32)
    t_ext = t_match = 0.0
    for i in range(0, len(paths), BATCH):
        t0 = time.time(); g, p = desc.extract_both(paths[i:i + BATCH]); t_ext += time.time() - t0
        Gq[i:i + len(g)] = g
        t0 = time.time()
        for k in range(len(g)):
            sg = dbn @ (g[k] / np.linalg.norm(g[k]))                       # global cosine similarity, (n_db,)
            cand = np.argsort(-sg, kind='stable')[:TOPK]
            qfeat = [torch.transpose(torch.tensor(p[k], device=fe.device), 0, 1)]
            diffs = np.zeros((TOPK, 1))
            for c, dbi in enumerate(cand):
                diffs[c, :], _, _ = matcher.match(qfeat, [torch.tensor(np.asarray(Pdb[dbi]), device=fe.device)])
            score = -normalise_func(diffs, 1, weights)                      # higher = better, normalised over the 100 candidates
            col = sg.astype(np.float32)                                     # non-candidates keep the retrieval order ([-1, 1])
            col[cand] = (score - score.min() + 2.0).astype(np.float32)      # every candidate above every non-candidate
            S[:, i + k] = col
        t_match += time.time() - t0
        if (i // BATCH) % 8 == 0:
            print(f'  {set_id}: {i + len(g)}/{len(paths)} extract {t_ext:.0f}s match {t_match:.0f}s', flush=True)
    features._save(features.feature_path(DS, 'PatchNetVLAD', set_id), Gq)
    features._save(features.s_block_path(DS, set_id, 'real_ref'), S)
    return S, Gq, dbn, t_ext, t_match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', action='store_true'); ap.add_argument('--sources', type=int, default=None, help='seed of the selection')
    ap.add_argument('--n', type=int, default=1000); ap.add_argument('--set', default=None)
    ap.add_argument('--seed', type=int, default=None, help='Stage B: the 1,000 sources of this seed + its 12 synthetic sets (params logs, one patch load)')
    ap.add_argument('--vc', action='store_true', help='ViewCrafter sets (seed 1, n = 50, zero / mid / high) from the manifest')
    a = ap.parse_args()
    sp = datasets.load(DS); desc = features.get('PatchNetVLAD', DS)
    ensure_ref(desc, sp)
    if a.sources is not None:
        order = man.selection_order(DS, 'query', a.sources)[:a.n]
        qi = np.array([sp.query_stem_to_index[s] for s in order]); paths = [sp.query_paths[j] for j in qi]
        set_id = f'source_query_s{a.sources}_n{a.n}'
        S, Gq, dbn, te, tm = rerank(desc, set_id, paths)
        GT = sp.GTsoft[:, qi]; top = np.argsort(-S, axis=0, kind='stable')[:10]
        Sg = dbn @ (Gq / np.linalg.norm(Gq, axis=1, keepdims=True)).T; topg = np.argsort(-Sg, axis=0, kind='stable')[:10]
        for name, t in (('PatchNetVLAD (NetVLAD top-100 + local re-rank)', top), ('its global descriptor alone', topg)):
            print(f'{name}: ' + ' '.join(f'R@{k}={GT[t[:k], np.arange(len(qi))[None, :]].any(0).mean():.3f}' for k in (1, 5, 10)))
        print(f'{len(qi)} queries: extraction {te:.0f}s, local matching {tm:.0f}s = {tm / (len(qi) * TOPK) * 1000:.2f} ms per pair')
    if a.seed is not None:
        import importlib.util
        spec = importlib.util.spec_from_file_location('px', os.path.join(REPO, 'scripts', '23_pitts_extract.py')); px = importlib.util.module_from_spec(spec); spec.loader.exec_module(px)
        db = load_db()
        order = man.selection_order(DS, 'query', a.seed)[:1000]
        sid = f'source_query_s{a.seed}_n1000'
        if not os.path.exists(features.s_block_path(DS, sid, 'real_ref')):
            rerank(desc, sid, [sp.query_paths[sp.query_stem_to_index[s]] for s in order], db)
        for mag in ['zero', 'low', 'mid', 'high']:
            for gen in ['genwarp', 'warp_only', 'homography']:
                sid = features.synth_set_id(gen, 'query', mag, a.seed, DS)
                if os.path.exists(features.s_block_path(DS, sid, 'real_ref')):
                    print('have', sid); continue
                rerank(desc, sid, px.set_paths(a.seed, mag, gen), db)
    if a.vc:
        db = load_db()
        for mag in ['zero', 'mid', 'high']:
            rows = man.load_rows(DS, 'query', mag, 1, 50, 'viewcrafter')
            rerank(desc, features.synth_set_id('viewcrafter', 'query', mag, 1, DS), [r.path for r in rows], db)
    if a.set:
        gen, side, mag, sseed, nn = a.set.split('_')
        rows = man.load_rows(DS, side, mag, int(sseed[1:]), int(nn[1:]), gen)
        rerank(desc, a.set, [r.path for r in rows])


if __name__ == '__main__':
    main()
