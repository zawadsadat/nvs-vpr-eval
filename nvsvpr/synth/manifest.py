"""Manifest access and GT inheritance for synthetic views.

`manifests/generated.csv` is derived from the per-folder params logs (see README.md, "Conventions").
Selection order comes from `manifests/selections/<dataset>_<side>_seed<seed>.txt`; `n` means the
first n stems of that order, so n=10 ⊂ n=50 ⊂ n=100 by construction.

GT inheritance (never written to disk):
  query side : appended GT column for a synthetic query = GT[:, idx(source_stem)]
  ref side   : appended GT row    for a synthetic ref   = GT[idx(source_stem), :]
GTsoft is inherited identically and never re-dilated.
"""
import csv
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import REPO

MANIFEST_PATH = os.path.join(REPO, 'manifests', 'generated.csv')
SELECTIONS_DIR = os.path.join(REPO, 'manifests', 'selections')
MANIFEST_COLS = ['dataset', 'side', 'N', 'magnitude', 'generator', 'synth_seed', 'sel_seed', 'path',
                 'source_stem', 'ele_deg', 'azi_deg', 'radius', 'mask_fraction', 'warped_path']


@dataclass(frozen=True)
class SynthRow:
    dataset: str
    side: str            # 'query' | 'ref'
    N: int
    magnitude: str       # 'low' | 'mid' | 'high'
    generator: str
    synth_seed: int
    sel_seed: int
    path: str            # absolute path to the synthesized image
    source_stem: str
    ele_deg: float
    azi_deg: float
    radius: float
    mask_fraction: Optional[float]
    warped_path: Optional[str]


def _stem(p: str) -> str:
    return os.path.splitext(os.path.basename(p))[0]


def read_manifest(path: str = MANIFEST_PATH) -> List[SynthRow]:
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            rows.append(SynthRow(
                dataset=r['dataset'], side=r['side'], N=int(r['N']), magnitude=r['magnitude'],
                generator=r['generator'], synth_seed=int(r['synth_seed']), sel_seed=int(r['sel_seed']),
                path=os.path.join(REPO, r['path']), source_stem=r['source_stem'],
                ele_deg=float(r['ele_deg']), azi_deg=float(r['azi_deg']), radius=float(r['radius']),
                mask_fraction=float(r['mask_fraction']) if r.get('mask_fraction') else None,
                warped_path=os.path.join(REPO, r['warped_path']) if r.get('warped_path') else None))
    return rows


def selection_order(dataset: str, side: str, seed: int) -> List[str]:
    """Full shuffled order of source stems for (dataset, side, seed), as written by the runner."""
    p = os.path.join(SELECTIONS_DIR, f'{dataset}_{side}_seed{seed}.txt')
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    with open(p) as f:
        return [_stem(line.strip()) for line in f if line.strip()]


def load_rows(dataset: str, side: str, magnitude: str, synth_seed: int, n: int = 100,
              generator: str = 'genwarp', manifest_path: str = MANIFEST_PATH,
              require_complete: bool = True) -> List[SynthRow]:
    """Rows for one (dataset, side, generator, magnitude, seed), ordered by selection order, first n.

    Raises if the selection file is missing or (require_complete) if any of the first n selected
    stems has no generated row.
    """
    order = selection_order(dataset, side, synth_seed)
    wanted = order[:n]
    cand = {}
    for r in read_manifest(manifest_path):
        if (r.dataset, r.side, r.magnitude, r.synth_seed, r.generator) == (dataset, side, magnitude, synth_seed, generator):
            if r.source_stem in cand:
                raise ValueError(f'duplicate manifest row for {dataset} {side} {magnitude} seed{synth_seed} stem {r.source_stem}')
            cand[r.source_stem] = r
    missing = [s for s in wanted if s not in cand]
    if missing and require_complete:
        raise ValueError(f'{dataset} {side} {magnitude} seed{synth_seed}: {len(missing)} of the first {n} '
                         f'selected stems have no generated row (e.g. {missing[:5]})')
    return [cand[s] for s in wanted if s in cand]


def inherit_gt(GThard: np.ndarray, GTsoft: np.ndarray, rows: Sequence[SynthRow], side: str,
               stem_to_index: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (GThard_ext, GTsoft_ext, source_index) with the synthetic images appended.

    query side: columns appended, column j (j >= n_query) = GT[:, idx(rows[j - n_query].source_stem)]
    ref side  : rows appended,   row i (i >= n_ref)      = GT[idx(rows[i - n_ref].source_stem), :]
    source_index[k] is the original-split index the k-th synthetic image inherits from.
    Fails loudly on an unknown source_stem. Nothing is written to disk.
    """
    GThard = np.asarray(GThard, dtype=bool)
    GTsoft = np.asarray(GTsoft, dtype=bool)
    assert GThard.shape == GTsoft.shape and GThard.ndim == 2
    if side not in ('query', 'ref'):
        raise ValueError(f"side must be 'query' or 'ref', got {side!r}")
    src = []
    for r in rows:
        if r.source_stem not in stem_to_index:
            raise KeyError(f'source_stem {r.source_stem!r} of {r.path} is not a stem of the {side} split')
        src.append(stem_to_index[r.source_stem])
    src = np.asarray(src, dtype=int)
    if side == 'query':
        H = np.concatenate([GThard, GThard[:, src]], axis=1) if len(src) else GThard.copy()
        S = np.concatenate([GTsoft, GTsoft[:, src]], axis=1) if len(src) else GTsoft.copy()
    else:
        H = np.concatenate([GThard, GThard[src, :]], axis=0) if len(src) else GThard.copy()
        S = np.concatenate([GTsoft, GTsoft[src, :]], axis=0) if len(src) else GTsoft.copy()
    return H, S, src


def synth_gt_only(GThard: np.ndarray, GTsoft: np.ndarray, rows: Sequence[SynthRow], side: str,
                  stem_to_index: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GT restricted to the synthetic images only (query side: columns; ref side: rows)."""
    H, S, src = inherit_gt(GThard, GTsoft, rows, side, stem_to_index)
    if side == 'query':
        n = GThard.shape[1]
        return H[:, n:], S[:, n:], src
    n = GThard.shape[0]
    return H[n:, :], S[n:, :], src
