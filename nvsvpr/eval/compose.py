"""Compose (S, GThard, GTsoft, query_labels, db_labels) for an evaluation spec from cached features.

Spec fields: dataset, descriptor, subset ∈ {real_only, synth_only, mixed}, side ∈ {query, ref},
generator, magnitude, synth_seed, n.

  real_only              S(real_ref, real_query)                     GT = original
  query/synth_only       S(real_ref, synth_queries[:n])              GT = inherited columns only
  query/mixed            [S(real_ref, real_query) | S(real_ref, synth_queries[:n])]   GT = original + inherited columns
  ref  (subset=mixed)    [S(real_ref, real_query) ; S(synth_refs[:n], real_query)]    GT = original + inherited rows

Row/column order matches nvsvpr.synth.manifest.inherit_gt (synthetic images appended in selection
order). Similarity: non-PatchNetVLAD descriptors -> L2-normalised dot product; SAD -> tutorial's
negative mean absolute difference (NaN-aware); PatchNetVLAD -> cached local-match S blocks.
Labels: query_labels / db_labels are lists of (is_synthetic, source_stem).
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .. import datasets, features
from ..synth import manifest as man


@dataclass
class Spec:
    dataset: str
    descriptor: str
    subset: str = 'real_only'          # real_only | synth_only | mixed
    side: str = 'query'                # query | ref
    generator: str = 'genwarp'
    magnitude: Optional[str] = None
    synth_seed: Optional[int] = None
    n: Optional[int] = None

    @property
    def is_real_only(self):
        return self.subset == 'real_only'

    @property
    def spec_id(self) -> str:
        if self.is_real_only:
            return f'{self.dataset}__{self.descriptor}__real_only'
        return (f'{self.dataset}__{self.descriptor}__{self.side}__{self.subset}__{self.generator}'
                f'__{self.magnitude}__s{self.synth_seed}__n{self.n}')


@dataclass
class Composed:
    spec: Spec
    S: np.ndarray
    GThard: np.ndarray
    GTsoft: np.ndarray
    query_labels: List[Tuple[bool, str]]
    db_labels: List[Tuple[bool, str]]
    source_index: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # synthetic -> original index
    n_real_query: int = 0
    n_real_db: int = 0


# ----------------------------------------------------------------------------- similarity

def similarity(descriptor: str, D_db: np.ndarray, D_q: np.ndarray) -> np.ndarray:
    """(n_db, n_q) similarity from cached descriptors (not for PatchNetVLAD)."""
    if descriptor == 'SAD':
        return sad_similarity(D_db, D_q)
    db = D_db / np.linalg.norm(D_db, axis=1, keepdims=True)
    q = D_q / np.linalg.norm(D_q, axis=1, keepdims=True)
    return (db @ q.T).astype(np.float32)


def sad_similarity(D_db: np.ndarray, D_q: np.ndarray) -> np.ndarray:
    """Tutorial SAD: S[i, j] = -sum(|db_i - q_j|) / (#non-NaN dims), vectorised in chunks."""
    assert D_db.shape[1] == D_q.shape[1]
    S = np.empty((D_db.shape[0], D_q.shape[0]), np.float32)
    db_nan = np.isnan(D_db)
    for j in range(D_q.shape[0]):
        diff = D_db - D_q[j][None, :]
        nan = np.isnan(diff)
        dim = D_db.shape[1] - nan.sum(1)
        diff[nan] = 0
        S[:, j] = -np.abs(diff).sum(1) / dim
    return S


# ----------------------------------------------------------------------------- blocks

def _require(dataset, descriptor, set_id):
    D = features.load_cached(dataset, descriptor, set_id)
    if D is None:
        raise FileNotFoundError(f'missing cached features: {features.feature_path(dataset, descriptor, set_id)}')
    return D


def _s_block(spec: Spec, query_set_id: str, db_set_id: str, n_q: Optional[int] = None,
             n_db: Optional[int] = None) -> np.ndarray:
    """S block (db x query) for two cached sets; synthetic sets are cut to their first n rows."""
    if spec.descriptor == 'PatchNetVLAD':
        p = features.s_block_path(spec.dataset, query_set_id, db_set_id)
        try:
            S = np.load(p)
        except FileNotFoundError:
            raise FileNotFoundError(f'missing cached PatchNetVLAD S block: {p}')
    else:
        D_q = _require(spec.dataset, spec.descriptor, query_set_id)
        D_db = _require(spec.dataset, spec.descriptor, db_set_id)
        S = similarity(spec.descriptor, D_db, D_q)
    if n_db is not None:
        S = S[:n_db, :]
    if n_q is not None:
        S = S[:, :n_q]
    return S


def _ignore(S: np.ndarray, ign: np.ndarray) -> np.ndarray:
    """hard_ignore_soft: pairs in GTsoft & ~GThard get a similarity below every other value, so they are never retrieved
    and never count as correct or wrong (createPR does the same with S.min()). No-op when nothing is ignored."""
    if ign is None or ign.shape != S.shape or not ign.any():
        return S
    S = S.copy(); S[ign] = S.min() - 1.0
    return S


def compose(spec: Spec) -> Composed:
    c = _compose(spec)
    ds = datasets.load(spec.dataset)
    if ds.GTignore is not None and ds.GTignore.shape == ds.GThard.shape and ds.GTignore.any():
        if spec.is_real_only:
            ign = ds.GTignore
        else:
            rows = man.load_rows(spec.dataset, spec.side, spec.magnitude, spec.synth_seed, spec.n, spec.generator)
            idx = ds.query_stem_to_index if spec.side == 'query' else ds.ref_stem_to_index
            ign = man.inherit_gt(ds.GTignore, ds.GTignore, rows, spec.side, idx)[0]      # a synthetic image inherits its source's status
            if spec.side == 'query' and spec.subset == 'synth_only':
                ign = ign[:, ds.n_query:]
        c.S = _ignore(c.S, ign)
    return c


def _compose(spec: Spec) -> Composed:
    ds = datasets.load(spec.dataset)
    real_q, real_db = features.real_set_id('query'), features.real_set_id('ref')
    q_labels = [(False, s) for s in ds.query_stems]
    db_labels = [(False, s) for s in ds.ref_stems]

    if spec.is_real_only:
        S = _s_block(spec, real_q, real_db)
        assert S.shape == ds.GThard.shape, (S.shape, ds.GThard.shape)
        return Composed(spec, S, ds.GThard, ds.GTsoft, q_labels, db_labels, np.zeros(0, int), ds.n_query, ds.n_ref)

    assert spec.magnitude and spec.synth_seed is not None and spec.n, 'synthetic spec needs magnitude, synth_seed, n'
    rows = man.load_rows(spec.dataset, spec.side, spec.magnitude, spec.synth_seed, spec.n, spec.generator)
    assert len(rows) == spec.n
    synth_id = features.synth_set_id(spec.generator, spec.side, spec.magnitude, spec.synth_seed, spec.dataset)
    synth_labels = [(True, r.source_stem) for r in rows]

    if spec.side == 'query':
        S_rs = _s_block(spec, synth_id, real_db, n_q=spec.n)                 # (n_ref, n)
        Hx, Sx, src = man.inherit_gt(ds.GThard, ds.GTsoft, rows, 'query', ds.query_stem_to_index)
        if spec.subset == 'synth_only':
            H, G = Hx[:, ds.n_query:], Sx[:, ds.n_query:]
            assert S_rs.shape == H.shape, (S_rs.shape, H.shape)
            return Composed(spec, S_rs, H, G, synth_labels, db_labels, src, 0, ds.n_ref)
        if spec.subset == 'mixed':
            S_rr = _s_block(spec, real_q, real_db)
            S = np.concatenate([S_rr, S_rs], axis=1)
            assert S.shape == Hx.shape, (S.shape, Hx.shape)
            return Composed(spec, S, Hx, Sx, q_labels + synth_labels, db_labels, src, ds.n_query, ds.n_ref)
        raise ValueError(f'query side: subset must be synth_only or mixed, got {spec.subset!r}')

    if spec.side == 'ref':
        if spec.subset != 'mixed':
            raise ValueError("ref side is evaluated as real queries vs real_db + synthetic refs (subset='mixed')")
        S_rr = _s_block(spec, real_q, real_db)                              # (n_ref, n_query)
        S_sr = _s_block(spec, real_q, synth_id, n_db=spec.n)                # (n, n_query)
        S = np.concatenate([S_rr, S_sr], axis=0)
        Hx, Sx, src = man.inherit_gt(ds.GThard, ds.GTsoft, rows, 'ref', ds.ref_stem_to_index)
        assert S.shape == Hx.shape, (S.shape, Hx.shape)
        return Composed(spec, S, Hx, Sx, q_labels, db_labels + synth_labels, src, ds.n_query, ds.n_ref)
    raise ValueError(f'unknown side {spec.side!r}')
