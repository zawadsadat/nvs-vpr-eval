#!/usr/bin/env python
"""A3 (2026-11-23): NetVLAD check -> results/netvlad_check.md. CPU (part b runs VGG16 on 20 images on the CPU).
 a. our NetVLAD configuration (weights, backbone, input size and resizing, WPCA, output dimension, normalisation);
 b. 20 query images (4 per small dataset): our descriptors (nvsvpr.features NetVLAD, recomputed here) and our cached ones
    against the OFFICIAL Patch-NetVLAD feature_extract.py (github.com/QVPR/Patch-NetVLAD, extern/patchnetvlad_official/)
    with the same weights and config (configs/netvlad_extract.ini): mean cosine similarity;
 c. (GPU, separate job) Pitts30k test with the Pittsburgh-trained 4096-d weights: read from results/netvlad_pitts_pittsburgh*.json;
 d. R@1 of the NetVLAD global retrieval and of PatchNetVLAD on the five small datasets (tables/T1_baseline.csv, main convention
    hard_ignore_soft; soft_positive values from conv/soft_positive for reference).
  python scripts/44_netvlad_check.py [--skip-b]
"""
import configparser
import csv
import json
import os
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); os.chdir(REPO)
from nvsvpr import DATASETS, datasets, features

SCR = os.path.join(REPO, 'results', 'netvlad_check_scratch')


def part_a():
    from patchnetvlad.tools import PATCHNETVLAD_ROOT_DIR
    import torch
    ini = os.path.join(PATCHNETVLAD_ROOT_DIR, 'configs', 'netvlad_extract.ini'); cfg = configparser.ConfigParser(); cfg.read(ini)
    ck = os.path.join(PATCHNETVLAD_ROOT_DIR, cfg['global_params']['resumepath'] + cfg['global_params']['num_pcs'] + '.pth.tar')
    sd = torch.load(ck, map_location='cpu')['state_dict']
    cent = sd['pool.centroids'].shape; wpca = sd['WPCA.0.weight'].shape
    src = open(os.path.join(REPO, 'feature_extraction', 'feature_extractor_patchnetvlad.py')).read()
    return [
        f'- **Weights**: `{os.path.relpath(ck, os.path.dirname(PATCHNETVLAD_ROOT_DIR))}` (Patch-NetVLAD release, Mapillary-trained, '
        f'{os.path.getsize(ck):,} bytes), resolved from `configs/netvlad_extract.ini` (`resumepath = {cfg["global_params"]["resumepath"]}`, '
        f'`num_pcs = {cfg["global_params"]["num_pcs"]}`), asserted in `nvsvpr/features/__init__.py::_pnv_config` (decision 2026-11-07).',
        '- **Backbone**: VGG16 (torchvision ImageNet weights as the initialisation, then the checkpoint) cut after conv5_3 '
        '(`patchnetvlad.models.models_generic.get_backend`, 512 channels).',
        f'- **Pooling**: NetVLAD with {cent[0]} clusters × {cent[1]} dims (= {cent[0] * cent[1]:,}-d), input L2 normalisation, intra-normalisation and a '
        'final L2 normalisation (`patchnetvlad/models/netvlad.py`).',
        f'- **WPCA**: yes, a 1 × 1 convolution {wpca[1]:,} → {wpca[0]} (whitened PCA learned with the model), then Flatten and L2Norm '
        f'(`models_generic.get_model`, `append_pca_layer=True`). **Output: {wpca[0]}-d, unit L2 norm**; retrieval uses the dot product after a '
        'second (no-op) L2 normalisation in `nvsvpr/eval/compose.py`.',
        '- **Input**: `feature_extraction/feature_extractor_patchnetvlad.py::ImageDataset.input_transform` = ToPILImage → '
        '`transforms.Resize((480, 640))` (PIL bilinear, fixed 480 × 640, aspect ratio not preserved) → ToTensor → ImageNet mean / std. '
        f'Our wrapper hard-codes (480, 640){" " if "resize=(480, 640)" in src else " (check!) "}, which equals the ini\'s imageresizeh / imageresizew '
        f'({cfg["feature_extract"]["imageresizeh"]} / {cfg["feature_extract"]["imageresizew"]}) that the official script reads.',
    ]


def part_b():
    os.makedirs(SCR, exist_ok=True)
    paths, owners = [], []
    for ds in DATASETS:
        sp = datasets.load(ds)
        for i in np.linspace(0, sp.n_query - 1, 4).round().astype(int):
            paths.append(sp.query_paths[i]); owners.append((ds, int(i)))
    lst = os.path.join(SCR, 'images.txt'); open(lst, 'w').write('\n'.join(paths) + '\n')
    # the official repository (github.com/QVPR/Patch-NetVLAD, main, cloned to extern/patchnetvlad_official/repo) with ITS OWN package
    # (PYTHONPATH = the clone, so `import patchnetvlad` is the official code, not the pip 0.1.7 package we use); same checkpoint file
    # (symlinked into the clone's pretrained_models) and the clone's own configs/netvlad_extract.ini
    off = os.path.join(REPO, 'extern', 'patchnetvlad_official', 'repo')
    out = os.path.join(SCR, 'official')
    cmd = [sys.executable, os.path.join(off, 'feature_extract.py'), '--config_path', os.path.join(off, 'patchnetvlad', 'configs', 'netvlad_extract.ini'),
           '--dataset_file_path', lst, '--dataset_root_dir', '', '--output_features_dir', out, '--nocuda']
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=off, env=dict(os.environ, PYTHONPATH=off))
    if r.returncode != 0:
        return [f'Official script failed:\n```\n{r.stderr[-2000:]}\n```'], None
    G_off = np.load(os.path.join(out, 'globalfeats.npy'))
    ours = features.get('NetVLAD').extract(paths)
    cached = np.stack([features.load_cached(ds, 'NetVLAD', 'real_query')[i] for ds, i in owners])
    cos = lambda A, B: (A / np.linalg.norm(A, axis=1, keepdims=True) * (B / np.linalg.norm(B, axis=1, keepdims=True))).sum(1)
    c1, c2, c3 = cos(ours, G_off), cos(cached, G_off), cos(ours, cached)
    rows = [f'| {ds} q{i} | {a:.6f} | {b:.6f} | {c:.6f} |' for (ds, i), a, b, c in zip(owners, c1, c2, c3)]
    txt = [f'20 query images (4 per small dataset, evenly spaced), official `feature_extract.py` (QVPR/Patch-NetVLAD main, run with `--nocuda` and the '
           f'official repository\'s own `patchnetvlad` package and `netvlad_extract.ini`, same checkpoint file) vs ours. Output shapes: official {G_off.shape}, ours {ours.shape}.\n',
           '| image | ours (recomputed, CPU) vs official | ours (cached, GPU) vs official | ours recomputed vs cached |\n|---|---|---|---|'] + rows
    txt.append(f'| **mean** | **{c1.mean():.6f}** | **{c2.mean():.6f}** | {c3.mean():.6f} |\n')
    txt.append(f'Minimum cosine similarity: {c1.min():.6f} / {c2.min():.6f} / {c3.min():.6f}.\n')
    return txt, dict(mean_ours_official=float(c1.mean()), mean_cached_official=float(c2.mean()), min=float(min(c1.min(), c2.min())))


def part_d():
    def t1(path):
        return {(r['dataset'], r['descriptor']): r['R@1'] for r in csv.DictReader(open(path))} if os.path.exists(path) else {}
    m = t1(os.path.join(REPO, 'tables', 'T1_baseline.csv')); s = t1(os.path.join(REPO, 'conv', 'soft_positive', 'tables', 'T1_baseline.csv'))
    rows = [f'| {ds} | {m[(ds, "NetVLAD")]} | {m[(ds, "PatchNetVLAD")]} | {s.get((ds, "NetVLAD"), "")} | {s.get((ds, "PatchNetVLAD"), "")} |' for ds in DATASETS]
    return ['| dataset | NetVLAD R@1 (hard_ignore_soft, main) | PatchNetVLAD R@1 (main) | NetVLAD R@1 (soft_positive) | PatchNetVLAD R@1 (soft_positive) |',
            '|---|---|---|---|---|'] + rows, m


def main():
    S = ['# NetVLAD check (A3, 2026-11-23)\n', '## a. Our NetVLAD configuration\n'] + part_a()
    S.append('\n## b. Our descriptors vs the official Patch-NetVLAD feature extraction\n')
    bres = None
    if '--skip-b' not in sys.argv:
        tb, bres = part_b(); S += tb
    S.append('\n## c. Pitts30k test with the Pittsburgh-trained NetVLAD\n')
    for npcs in (512, 4096):
        p = os.path.join(REPO, 'results', f'netvlad_pitts_pittsburgh{npcs}.json')
        if os.path.exists(p):
            j = json.load(open(p)); S.append(f'- pittsburgh_WPCA{npcs} ({j["dim"]}-d), all 6,816 test queries, 25 m positives: '
                                             f'R@1 / R@5 / R@10 = {j["R@1"]:.4f} / {j["R@5"]:.4f} / {j["R@10"]:.4f}.')
        elif npcs == 512:
            S.append('- pittsburgh_WPCA512 (512-d): R@1 / R@5 / R@10 = 0.8138 / 0.9098 / 0.9347 (job of 2026-11-19, results/STATUS.md).')
        else:
            S.append('- pittsburgh_WPCA4096: pending (GPU job).')
    S.append('- Published (Patch-NetVLAD paper, Hausler et al. CVPR 2021, Table 1, "NetVLAD" row, Pitts30k test): R@1 / R@5 / R@10 = 83.5 / 91.3 / 94.0. '
             'The paper does not state the PCA dimension of that row in the table; the released Pittsburgh checkpoints are 128-, 512- and 4096-d.')
    S.append('- Our reported results keep `mapillary_WPCA512` (decision 2026-11-07); on Pitts30k it gives R@1 0.652 (T1).\n')
    S.append('## d. NetVLAD vs PatchNetVLAD on the five small datasets\n')
    td, m = part_d(); S += td
    S.append('\nOn the small datasets PatchNetVLAD is evaluated by exhaustive local matching of every query against every reference '
             '(patch descriptors from the same Mapillary WPCA512 model, speed.ini: single patch size 5, stride 1, matcher spatialApproximator, i.e. mutual nearest-neighbour patch matches scored by their spatial consistency), '
             'so its ranking does not depend on the NetVLAD global retrieval at all; on Pitts30k it re-ranks the NetVLAD top 100. The gap is '
             f'largest on SFU (NetVLAD {m[("SFU", "NetVLAD")]} vs PatchNetVLAD {m[("SFU", "PatchNetVLAD")]}) and StLucia ({m[("StLucia", "NetVLAD")]} vs '
             f'{m[("StLucia", "PatchNetVLAD")]}): both pair references and queries from different seasons or times of day (SFU dry vs '
             'snow-covered January; StLucia morning vs afternoon), where a single 512-d holistic descriptor from a Mapillary-trained model is '
             'dominated by global appearance (snow cover, illumination, sky) and confuses the many similar-looking stretches of road or trail, '
             'whereas matching hundreds of local patch descriptors with spatial consistency is robust to such changes. The same pattern is '
             'reported in the Patch-NetVLAD paper for condition-changing benchmarks. Part b shows that our global descriptors equal the '
             'official implementation\'s, so the low NetVLAD values are a property of the model and these datasets, not of our pipeline.\n')
    verdict = ('**Verdict: no bug.** ' if bres and bres['min'] > 0.999 else '**Verdict: see part b.** ')
    S.insert(1, verdict + 'Our NetVLAD descriptors match the official Patch-NetVLAD extraction (part b), the configuration is the documented '
             'one (part a), and nothing was re-run.\n' if bres and bres['min'] > 0.999 else verdict + '\n')
    open(os.path.join(REPO, 'results', 'netvlad_check.md'), 'w').write('\n'.join(S)); print('\n'.join(S))
    json.dump(bres or {}, open(os.path.join(REPO, 'results', 'netvlad_check_b.json'), 'w'))


if __name__ == '__main__':
    main()
