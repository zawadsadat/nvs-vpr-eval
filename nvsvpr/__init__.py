"""nvsvpr — rebuilt evaluation pipeline for synthetic novel-view VPR experiments.

Layout:
  nvsvpr.datasets   original-image loaders (paths + GT + stem->index maps)
  nvsvpr.synth      manifest loading, selection order, GT inheritance
  nvsvpr.features   descriptor wrappers + on-disk feature cache
  nvsvpr.eval       composition of (S, GT) for a spec, metrics
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ['GardensPoint', 'StLucia', 'SFU', 'Corridor', 'ESSEX3IN1']
# Pitts30k (2026-11-19): sixth dataset, QUERY SIDE ONLY, outside the repo (configs/datasets.yaml). Kept out of DATASETS so
# the five-dataset scripts are unchanged; scripts that include it use DATASETS_ALL.
QUERY_ONLY_DATASETS = ['Pitts30k']
DATASETS_ALL = DATASETS + QUERY_ONLY_DATASETS
DESCRIPTORS = ['HDC-DELF', 'AlexNet', 'NetVLAD', 'PatchNetVLAD', 'CosPlace', 'EigenPlaces', 'SAD', 'MixVPR', 'SALAD']
MAGNITUDES_ALL = ['zero', 'low', 'mid', 'high']
MAGNITUDES = ['low', 'mid', 'high']
SIDES = ['query', 'ref']
# generated set size per generator (rows per (dataset, side, magnitude, seed)); smaller n are prefixes
GEN_N = {'viewcrafter': 50}


PITTS_N = 1000   # Pitts30k: 1,000 sources per seed (set ids end in _n1000); ViewCrafter subset stays 50


def gen_n(generator, dataset=None):
    if dataset == 'Pitts30k' and generator not in GEN_N:
        return PITTS_N
    return GEN_N.get(generator, 100)
