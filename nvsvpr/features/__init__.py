"""Descriptor wrappers and the on-disk feature cache.

Descriptor -> env:  HDC-DELF -> ENV_TF (vpr_tf);  AlexNet, NetVLAD, PatchNetVLAD, CosPlace,
EigenPlaces, SAD -> ENV_VPR (vpr).  Every wrapper exposes extract(paths) -> np.ndarray (n, d).

Cache layout (never committed):
  features/<dataset>/<descriptor>/<set_id>.npy                  global descriptors, rows in set order
  features/<dataset>/PatchNetVLAD/S_<query_set_id>__<db_set_id>.npy   local-match S block (n_db x n_q)
  features/<dataset>/PatchNetVLAD/patches/<set_id>.npy          patch descriptors (deletable scratch)
set_id ∈ {real_ref, real_query} or f"{generator}_{side}_{magnitude}_s{seed}_n100" (always the full
n=100 set, rows in selection order; smaller n are row prefixes).
SAD caches the vectorised (patch-normalised, downsampled) image.
"""
import os
import sys
from typing import List, Optional

import numpy as np

from .. import REPO, DESCRIPTORS, gen_n

if REPO not in sys.path:
    sys.path.insert(0, REPO)

FEATURES_ROOT = os.path.join(REPO, 'features')
ENV_OF = {'HDC-DELF': 'vpr_tf', 'AlexNet': 'vpr', 'NetVLAD': 'vpr', 'PatchNetVLAD': 'vpr',
          'CosPlace': 'vpr', 'EigenPlaces': 'vpr', 'SAD': 'vpr'}


# ----------------------------------------------------------------------------- set ids / paths

def real_set_id(side: str) -> str:
    assert side in ('query', 'ref')
    return f'real_{side}'


def synth_set_id(generator: str, side: str, magnitude: str, seed: int, dataset: Optional[str] = None) -> str:
    return f'{generator}_{side}_{magnitude}_s{seed}_n{gen_n(generator, dataset)}'


def feature_path(dataset: str, descriptor: str, set_id: str) -> str:
    return os.path.join(FEATURES_ROOT, dataset, descriptor, f'{set_id}.npy')


def s_block_path(dataset: str, query_set_id: str, db_set_id: str) -> str:
    return os.path.join(FEATURES_ROOT, dataset, 'PatchNetVLAD', f'S_{query_set_id}__{db_set_id}.npy')


def patches_path(dataset: str, set_id: str) -> str:
    return os.path.join(FEATURES_ROOT, dataset, 'PatchNetVLAD', 'patches', f'{set_id}.npy')


def load_cached(dataset: str, descriptor: str, set_id: str) -> Optional[np.ndarray]:
    p = feature_path(dataset, descriptor, set_id)
    return np.load(p) if os.path.exists(p) else None


def _save(path: str, arr: np.ndarray):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp.npy'
    np.save(tmp, arr)
    os.replace(tmp, path)


def read_images(paths: List[str]) -> List[np.ndarray]:
    from PIL import Image
    return [np.array(Image.open(p).convert('RGB')) for p in paths]


# ----------------------------------------------------------------------------- wrappers

class Descriptor:
    name: str = ''

    def extract(self, paths: List[str]) -> np.ndarray:
        raise NotImplementedError

    def extract_cached(self, dataset: str, set_id: str, paths: List[str], force: bool = False) -> np.ndarray:
        p = feature_path(dataset, self.name, set_id)
        if os.path.exists(p) and not force:
            D = np.load(p)
            assert D.shape[0] == len(paths), f'{p}: cached {D.shape[0]} rows, expected {len(paths)}'
            return D
        D = self.extract(paths)
        assert D.shape[0] == len(paths)
        _save(p, D.astype(np.float32))
        return D


class _LegacyHolistic(Descriptor):
    """Wraps a tutorial FeatureExtractor (compute_features(list of HxWx3 uint8) -> (n, d))."""
    batch = 64

    def __init__(self):
        self._fe = None

    def _make(self):
        raise NotImplementedError

    def extract(self, paths):
        if self._fe is None:
            self._fe = self._make()
        out = []
        for i in range(0, len(paths), self.batch):
            out.append(np.asarray(self._fe.compute_features(read_images(paths[i:i + self.batch]))))
        return np.concatenate(out, 0) if out else np.zeros((0, 0), np.float32)


class AlexNet(_LegacyHolistic):
    name = 'AlexNet'

    def _make(self):
        from feature_extraction.feature_extractor_holistic import AlexNetConv3Extractor
        return AlexNetConv3Extractor()


class CosPlace(_LegacyHolistic):
    name = 'CosPlace'

    def _make(self):
        from feature_extraction.feature_extractor_cosplace import CosPlaceFeatureExtractor
        return CosPlaceFeatureExtractor()


class EigenPlaces(_LegacyHolistic):
    name = 'EigenPlaces'

    def _make(self):
        from feature_extraction.feature_extractor_eigenplaces import EigenPlacesFeatureExtractor
        return EigenPlacesFeatureExtractor()


class HDCDELF(_LegacyHolistic):
    name = 'HDC-DELF'
    batch = 32

    def _make(self):
        from feature_extraction.feature_extractor_holistic import HDCDELF as _H
        return _H()


class SAD(_LegacyHolistic):
    """Sum-of-absolute-differences descriptor: caches the vectorised patch-normalised image.

    The tutorial fixes the downsampled shape from the first image it sees; we fix it from the
    dataset's first *reference* image so every set of a dataset is vectorised to the same shape."""
    name = 'SAD'
    batch = 256

    def __init__(self, dataset: Optional[str] = None):
        super().__init__()
        self.dataset = dataset

    def _make(self):
        from feature_extraction.feature_extractor_holistic import SAD as _SAD
        fe = _SAD()
        if self.dataset is not None:
            from .. import datasets
            ds = datasets.load(self.dataset)
            fe.compute_features(read_images(ds.ref_paths[:1]))  # sets imshapeDownsampled
        return fe


def _pnv_config(pooling: str):
    import configparser
    from patchnetvlad.tools import PATCHNETVLAD_ROOT_DIR
    ini = 'configs/speed.ini' if pooling == 'patchnetvlad' else 'configs/netvlad_extract.ini'
    cfg = configparser.ConfigParser()
    cfg.read(os.path.join(PATCHNETVLAD_ROOT_DIR, ini))
    # decision 2026-11-07: mapillary_WPCA512 for both NetVLAD and PatchNetVLAD (what speed.ini and the
    # old runs used); pittsburgh_WPCA512 stays on disk for a later diagnosis only.
    assert 'mapillary_WPCA' in cfg['global_params']['resumePath'], cfg['global_params']['resumePath']
    return cfg


class NetVLAD(_LegacyHolistic):
    name = 'NetVLAD'

    def _make(self):
        from feature_extraction.feature_extractor_patchnetvlad import PatchNetVLADFeatureExtractor
        return PatchNetVLADFeatureExtractor(_pnv_config('netvlad'))


class PatchNetVLAD(Descriptor):
    """Global descriptors cached like the others; patch descriptors to a scratch file; the local
    match S block cached per (query_set_id, db_set_id)."""
    name = 'PatchNetVLAD'
    batch = 32

    def __init__(self):
        self._fe = None

    def _make(self):
        if self._fe is None:
            from feature_extraction.feature_extractor_patchnetvlad import PatchNetVLADFeatureExtractor
            self._fe = PatchNetVLADFeatureExtractor(_pnv_config('patchnetvlad'))
        return self._fe

    def extract(self, paths):
        return self.extract_both(paths)[0]

    def extract_both(self, paths):
        fe = self._make()
        G, P = [], []
        for i in range(0, len(paths), self.batch):
            g, p = fe.compute_features(read_images(paths[i:i + self.batch]))
            G.append(g); P.append(p)
        return np.concatenate(G, 0), np.concatenate(P, 0)

    def extract_cached(self, dataset, set_id, paths, force=False):
        gp = feature_path(dataset, self.name, set_id)
        if os.path.exists(gp) and not force:        # patches are scratch (deleted once the S blocks exist)
            return np.load(gp)
        return self.ensure_patches(dataset, set_id, paths, force=True)

    def ensure_patches(self, dataset, set_id, paths, force=False):
        """(Re)create the patch scratch file for a set (needed only to compute a new S block)."""
        gp, pp = feature_path(dataset, self.name, set_id), patches_path(dataset, set_id)
        if os.path.exists(pp) and os.path.exists(gp) and not force:
            return np.load(gp)
        G, P = self.extract_both(paths)
        assert G.shape[0] == len(paths)
        _save(gp, G.astype(np.float32))
        _save(pp, P.astype(np.float32))
        return G

    def s_block_cached(self, dataset: str, query_set_id: str, db_set_id: str, force: bool = False) -> np.ndarray:
        sp = s_block_path(dataset, query_set_id, db_set_id)
        if os.path.exists(sp) and not force:
            return np.load(sp)
        qp, dp = patches_path(dataset, query_set_id), patches_path(dataset, db_set_id)
        for p in (qp, dp):
            if not os.path.exists(p):
                raise FileNotFoundError(f'patch cache missing: {p} (run extraction for that set first)')
        fe = self._make()
        S = fe.local_matcher_from_numpy_single_scale(np.load(qp), np.load(dp))   # (n_db, n_q)
        _save(sp, S.astype(np.float32))
        return S


def get(descriptor: str, dataset: Optional[str] = None) -> Descriptor:
    if descriptor not in DESCRIPTORS:
        raise KeyError(f'unknown descriptor {descriptor!r}; expected one of {DESCRIPTORS}')
    if descriptor == 'MixVPR':
        from .mixvpr import MixVPR
        return MixVPR()
    if descriptor == 'SALAD':
        from .salad import SALAD
        return SALAD()
    return {'AlexNet': AlexNet, 'CosPlace': CosPlace, 'EigenPlaces': EigenPlaces, 'HDC-DELF': HDCDELF,
            'NetVLAD': NetVLAD, 'PatchNetVLAD': PatchNetVLAD,
            'SAD': lambda: SAD(dataset)}[descriptor]()
