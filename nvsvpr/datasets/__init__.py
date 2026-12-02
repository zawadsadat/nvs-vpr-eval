"""Original-image dataset loaders.

Each loader wraps the cleaned legacy loader in datasets/load_dataset.py (paths-only entry point
`load_paths()`), returns original images only, asserts the expected counts and GT shapes, and
exposes stem -> index maps for both splits. No GT is ever written to disk.
"""
import functools
import os
import sys
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .. import REPO

if REPO not in sys.path:
    sys.path.insert(0, REPO)

HARD_ONLY = {'ESSEX3IN1', 'Corridor'}   # positive set = GThard (see load())

# gt_convention (2026-11-21), set per process with NVSVPR_GT_CONVENTION; applies to the datasets that have a soft set
# distinct from the hard set (GardensPoint, StLucia, SFU). Corridor, ESSEX3IN1, Pitts30k are identical under all three.
#   soft_positive     GTsoft is the positive set (the main convention until 2026-11-22; outputs kept in conv/soft_positive/).
#   hard_strict       GThard is the positive set; a soft-only reference counts as wrong.
#   hard_ignore_soft  (default since 2026-11-23) GThard is the positive set; pairs in GTsoft & ~GThard are removed from the ranking (as createPR does),
#                     so they are neither correct nor wrong.
# Under both hard conventions queries without a hard positive are excluded from every metric (their rank is empty).
# DatasetSplit.GTsoft always holds the POSITIVE SET of the convention; GTsoft_file keeps the dataset's soft set (used for
# d_gap, which stays 'nearest reference outside GTsoft'); GTignore marks the pairs to remove from the ranking.
GT_CONVENTIONS = ('soft_positive', 'hard_strict', 'hard_ignore_soft')
GT_CONVENTION = os.environ.get('NVSVPR_GT_CONVENTION', 'hard_ignore_soft')   # main convention since 2026-11-23
assert GT_CONVENTION in GT_CONVENTIONS, GT_CONVENTION
# diagnostic runs only (tables_corridor_hard/): NVSVPR_HARD_ONLY=Corridor adds datasets for one process; never set for main results
HARD_ONLY |= {d for d in os.environ.get('NVSVPR_HARD_ONLY', '').split(',') if d}

EXPECTED = {  # (n_ref, n_query)
    'GardensPoint': (200, 200),
    'SFU': (385, 385),
    'StLucia': (200, 200),
    'Corridor': (111, 111),
    'ESSEX3IN1': (210, 210),
}


def stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def _numeric_sorted(paths: List[str]) -> List[str]:
    """Sort numerically when every stem is an integer, otherwise lexicographically."""
    stems = [stem(p) for p in paths]
    if all(s.isdigit() for s in stems):
        return sorted(paths, key=lambda p: int(stem(p)))
    return sorted(paths)


@dataclass
class DatasetSplit:
    name: str
    ref_paths: List[str]
    query_paths: List[str]
    GThard: np.ndarray   # (n_ref, n_query) bool
    GTsoft: np.ndarray   # (n_ref, n_query) bool: the positive set under the active gt_convention
    ref_stem_to_index: Dict[str, int]
    query_stem_to_index: Dict[str, int]
    GTsoft_file: np.ndarray = None   # the dataset's own soft set (== GTsoft under soft_positive; == GThard for HARD_ONLY / Pitts30k)
    GTignore: np.ndarray = None      # pairs removed from the ranking under hard_ignore_soft; shape (1, 1) False when empty

    @property
    def n_ref(self):
        return len(self.ref_paths)

    @property
    def n_query(self):
        return len(self.query_paths)

    @property
    def ref_stems(self):
        return [stem(p) for p in self.ref_paths]

    @property
    def query_stems(self):
        return [stem(p) for p in self.query_paths]


def _legacy_class(name: str):
    from datasets.load_dataset import (GardensPointDataset, StLuciaDataset, SFUDataset,
                                       CorridorDataset, ESSEX3IN1Dataset)
    return {'GardensPoint': GardensPointDataset, 'StLucia': StLuciaDataset, 'SFU': SFUDataset,
            'Corridor': CorridorDataset, 'ESSEX3IN1': ESSEX3IN1Dataset}[name]


@functools.lru_cache(maxsize=1)
def _load_pitts30k() -> DatasetSplit:
    from . import pitts30k
    ref, qry, GT, _, _ = pitts30k.load_raw()
    ref_map = {stem(p): i for i, p in enumerate(ref)}; query_map = {stem(p): i for i, p in enumerate(qry)}
    assert len(ref_map) == len(ref) and len(query_map) == len(qry), 'Pitts30k: duplicate stems'
    return DatasetSplit('Pitts30k', ref, qry, GT, GT, ref_map, query_map, GT, np.zeros((1, 1), bool))   # GThard = GTsoft (25 m UTM), no dilation


def load(name: str, quiet: bool = True) -> DatasetSplit:
    if name == 'Pitts30k':        # sixth dataset, query side only; lives outside the repo (configs/datasets.yaml)
        return _load_pitts30k()
    if name not in EXPECTED:
        raise KeyError(f'unknown dataset {name!r}; expected one of {list(EXPECTED)}')
    cwd = os.getcwd()
    os.chdir(REPO)  # legacy loaders use repo-relative 'images/<dataset>/' paths
    try:
        if quiet:
            import io, contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                ref_paths, query_paths, GThard, GTsoft = _legacy_class(name)().load_paths()
        else:
            ref_paths, query_paths, GThard, GTsoft = _legacy_class(name)().load_paths()
    finally:
        os.chdir(cwd)
    ref_paths = [os.path.abspath(os.path.join(REPO, p)) for p in ref_paths]
    query_paths = [os.path.abspath(os.path.join(REPO, p)) for p in query_paths]
    # The legacy loaders already sort (numerically for numeric stems); enforce the same here so
    # the GT columns/rows stay aligned with the path lists.
    assert ref_paths == _numeric_sorted(ref_paths), f'{name}: ref paths not in canonical order'
    assert query_paths == _numeric_sorted(query_paths), f'{name}: query paths not in canonical order'

    n_ref, n_query = EXPECTED[name]
    assert len(ref_paths) == n_ref, f'{name}: expected {n_ref} ref images, found {len(ref_paths)}'
    assert len(query_paths) == n_query, f'{name}: expected {n_query} query images, found {len(query_paths)}'
    GThard = np.asarray(GThard, dtype=bool)
    GTsoft = np.asarray(GTsoft, dtype=bool)
    if name in HARD_ONLY:
        # Decision 2026-11-19: ESSEX3IN1 is not a frame sequence (frame-to-frame correspondence only, per its README);
        # the GTsoft band of +-8 indices stored in GT.npz (meta: 'Pseudo ground truth generated; verify before reporting.',
        # window 8) marks unrelated places as positives (results/essex_gt_check.md). The positive set is therefore the
        # one-to-one GThard, exactly as Pitts30k uses GThard = GTsoft. GT.npz itself is not modified.
        # Decision 2026-11-21: Corridor likewise uses its dataset GThard (3-5 references per query); the +-8 dilation was
        # added by this repository's loader, and references 10 frames away often no longer show the query's place
        # (results/corridor_gt_check.jpg). ground_truth_111.npy is not modified.
        GTsoft = GThard.copy()
    assert GThard.shape == (n_ref, n_query), f'{name}: GThard shape {GThard.shape} != {(n_ref, n_query)}'
    assert GTsoft.shape == (n_ref, n_query), f'{name}: GTsoft shape {GTsoft.shape} != {(n_ref, n_query)}'
    assert not (GThard & ~GTsoft).any(), f'{name}: GThard must be a subset of GTsoft'

    ref_map = {stem(p): i for i, p in enumerate(ref_paths)}
    query_map = {stem(p): i for i, p in enumerate(query_paths)}
    assert len(ref_map) == n_ref and len(query_map) == n_query, f'{name}: duplicate stems'
    GTsoft_file = GTsoft.copy(); GTignore = np.zeros((1, 1), bool)      # (1, 1) False = nothing to ignore
    if GT_CONVENTION != 'soft_positive' and name not in HARD_ONLY:
        if GT_CONVENTION == 'hard_ignore_soft':
            GTignore = GTsoft_file & ~GThard
        GTsoft = GThard.copy()
    return DatasetSplit(name, ref_paths, query_paths, GThard, GTsoft, ref_map, query_map, GTsoft_file, GTignore)


def load_gardenspoint(): return load('GardensPoint')
def load_stlucia(): return load('StLucia')
def load_sfu(): return load('SFU')
def load_corridor(): return load('Corridor')
def load_essex3in1(): return load('ESSEX3IN1')
