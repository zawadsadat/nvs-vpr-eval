#!/usr/bin/env python
"""NetVLAD diagnosis (Task 4, 2026-11-07). Does NOT change any config permanently.

(b) print the config NetVLAD loads, resize/normalisation, descriptor dimensionality, L2 norm check
(c) S statistics on StLucia for NetVLAD and CosPlace (min/max/mean/std, GT-positive vs negative mean)
(d) GardensPoint NetVLAD with pittsburgh_WPCA512 instead of mapillary_WPCA512 (GPU; features cached
    under features/GardensPoint/NetVLAD_pitts/, a separate name so the standard cache is untouched)
Run in ENV_VPR on a GPU:  python scripts/diag_netvlad.py [--skip-pitts]
"""
import argparse
import configparser
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

from nvsvpr import datasets, features
from nvsvpr.eval import similarity, recall_at_k, auc_multi, auc_single, per_query_rank


def s_stats(name, S, GThard, GTsoft):
    pos = S[GThard]
    neg = S[~GTsoft]
    print(f'  {name:10s} S: min {S.min():.4f} max {S.max():.4f} mean {S.mean():.4f} std {S.std():.4f} | '
          f'GT-positive pairs mean {pos.mean():.4f} (n={pos.size}) | negatives mean {neg.mean():.4f} (n={neg.size}) | '
          f'pos-neg gap {pos.mean() - neg.mean():.4f} = {(pos.mean() - neg.mean()) / S.std():.2f} std')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-pitts', action='store_true')
    a = ap.parse_args()

    # ---------------- (b) config
    from patchnetvlad.tools import PATCHNETVLAD_ROOT_DIR
    print('(b) NetVLAD configuration')
    for ini in ('configs/netvlad_extract.ini', 'configs/speed.ini'):
        cfg = configparser.ConfigParser(); cfg.read(os.path.join(PATCHNETVLAD_ROOT_DIR, ini))
        print(f'  {ini}: pooling={cfg["global_params"]["pooling"]} resumePath={cfg["global_params"]["resumePath"]} '
              f'num_pcs={cfg["global_params"]["num_pcs"]} resize=({cfg["feature_extract"]["imageresizeW"]}x'
              f'{cfg["feature_extract"]["imageresizeH"]}) cacheBatchSize={cfg["feature_extract"]["cacheBatchSize"]}')
    print('  nvsvpr NetVLAD wrapper loads configs/netvlad_extract.ini (pooling=netvlad); PatchNetVLAD loads speed.ini')
    print('  input transform (feature_extractor_patchnetvlad.ImageDataset.input_transform): ToPILImage -> Resize((480, 640)) '
          '-> ToTensor -> Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]); backbone VGG16 conv5, NetVLAD pooling, '
          'WPCA to num_pcs')
    for ds_name in ('StLucia', 'SFU', 'GardensPoint'):
        D = features.load_cached(ds_name, 'NetVLAD', 'real_ref')
        if D is None:
            print(f'  {ds_name}: NetVLAD real_ref not cached yet'); continue
        norms = np.linalg.norm(D, axis=1)
        print(f'  {ds_name}: cached NetVLAD real_ref {D.shape} dtype {D.dtype}; raw row L2 norms min/max {norms.min():.4f}/{norms.max():.4f} '
              f'(nvsvpr.eval.similarity L2-normalises both sides before the dot product)')

    # ---------------- (c) S statistics on StLucia
    print('\n(c) S statistics on StLucia (real_ref x real_query)')
    ds = datasets.load('StLucia')
    for desc in ('NetVLAD', 'CosPlace', 'EigenPlaces'):
        Dr, Dq = features.load_cached('StLucia', desc, 'real_ref'), features.load_cached('StLucia', desc, 'real_query')
        if Dr is None or Dq is None:
            print(f'  {desc}: not cached'); continue
        S = similarity(desc, Dr, Dq)
        s_stats(desc, S, ds.GThard, ds.GTsoft)
        print(f'  {desc:10s} R@1 {recall_at_k(S, ds.GTsoft, 1):.3f} R@5 {recall_at_k(S, ds.GTsoft, 5):.3f} '
              f'AUC_single {auc_single(S, ds.GTsoft):.3f} AUC_multi {auc_multi(S, ds.GThard, ds.GTsoft):.3f} '
              f'median rank {np.nanmedian(per_query_rank(S, ds.GTsoft)):.0f}')
    # also SFU for NetVLAD
    ds2 = datasets.load('SFU')
    Dr, Dq = features.load_cached('SFU', 'NetVLAD', 'real_ref'), features.load_cached('SFU', 'NetVLAD', 'real_query')
    if Dr is not None and Dq is not None:
        S = similarity('NetVLAD', Dr, Dq)
        print('  SFU:'); s_stats('NetVLAD', S, ds2.GThard, ds2.GTsoft)

    # ---------------- (d) pittsburgh vs mapillary on GardensPoint
    if a.skip_pitts:
        return
    print('\n(d) GardensPoint NetVLAD: pittsburgh_WPCA512 vs mapillary_WPCA512')
    gp = datasets.load('GardensPoint')
    from feature_extraction.feature_extractor_patchnetvlad import PatchNetVLADFeatureExtractor
    cfg = configparser.ConfigParser(); cfg.read(os.path.join(PATCHNETVLAD_ROOT_DIR, 'configs/netvlad_extract.ini'))
    cfg['global_params']['resumePath'] = './pretrained_models/pittsburgh_WPCA'   # in-memory only
    out = {}
    for tag, c in (('mapillary', None), ('pittsburgh', cfg)):
        if c is None:
            Dr, Dq = features.load_cached('GardensPoint', 'NetVLAD', 'real_ref'), features.load_cached('GardensPoint', 'NetVLAD', 'real_query')
            if Dr is None:
                print('  mapillary features not cached; skipping'); continue
        else:
            pr, pq = (features.feature_path('GardensPoint', 'NetVLAD_pitts', s) for s in ('real_ref', 'real_query'))
            if os.path.exists(pr) and os.path.exists(pq):
                Dr, Dq = np.load(pr), np.load(pq)
            else:
                fe = PatchNetVLADFeatureExtractor(c)
                Dr = np.concatenate([fe.compute_features(features.read_images(gp.ref_paths[i:i + 50])) for i in range(0, gp.n_ref, 50)])
                Dq = np.concatenate([fe.compute_features(features.read_images(gp.query_paths[i:i + 50])) for i in range(0, gp.n_query, 50)])
                os.makedirs(os.path.dirname(pr), exist_ok=True); np.save(pr, Dr); np.save(pq, Dq)
        S = similarity('NetVLAD', Dr, Dq)
        out[tag] = dict(R1=recall_at_k(S, gp.GTsoft, 1), R5=recall_at_k(S, gp.GTsoft, 5), AUCs=auc_single(S, gp.GTsoft),
                        AUCm=auc_multi(S, gp.GThard, gp.GTsoft))
        print(f'  {tag:10s} dim {Dr.shape[1]}  R@1 {out[tag]["R1"]:.3f} R@5 {out[tag]["R5"]:.3f} AUC_single {out[tag]["AUCs"]:.3f} AUC_multi {out[tag]["AUCm"]:.3f}')
        s_stats(tag, S, gp.GThard, gp.GTsoft)


if __name__ == '__main__':
    main()
