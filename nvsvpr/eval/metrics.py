"""VPR metrics on a similarity matrix S (n_db x n_query; higher = more similar).

recall_at_k(S, GTsoft, k)      GTsoft is the positive set; queries without a positive are discarded
auc_single(S, GTsoft)          tutorial createPR(matching='single') on the dilated (soft) GT, no GTsoft arg
auc_multi(S, GThard, GTsoft)   legacy tutorial createPR(matching='multi') with GThard + GTsoft
per_query_rank(S, GTsoft)      1-based rank of the best-ranked positive per query (nan if none)
paired(ranks_real, ranks_synth, source_map)  -> [(source_rank, synth_rank)] per synthetic query
"""
import sys
from typing import Sequence, Tuple

import numpy as np

from .. import REPO

if REPO not in sys.path:
    sys.path.insert(0, REPO)
from evaluation.metrics import createPR  # tutorial implementation, unchanged

_trapz = getattr(np, 'trapezoid', None) or np.trapz


def _check(S, GT):
    S = np.asarray(S)
    GT = np.asarray(GT, dtype=bool)
    assert S.ndim == 2 and S.shape == GT.shape, f'S {S.shape} vs GT {GT.shape}'
    return S, GT


def recall_at_k(S: np.ndarray, GTsoft: np.ndarray, k: int) -> float:
    """Fraction of queries (with >= 1 positive) whose top-k database matches contain a positive."""
    S, GT = _check(S, GTsoft)
    assert k >= 1
    has = GT.sum(0) > 0
    if not has.any():
        return float('nan')
    S, GT = S[:, has], GT[:, has]
    k = min(k, S.shape[0])
    top = np.argsort(-S, axis=0, kind='stable')[:k, :]           # k best db indices per query
    hit = GT[top, np.arange(S.shape[1])[None, :]].any(0)
    return float(hit.mean())


def auc_single(S: np.ndarray, GTsoft: np.ndarray, n_thresh: int = 100) -> float:
    """Single-best-match PR-AUC: tutorial createPR with matching='single' on the dilated GT."""
    S, GT = _check(S, GTsoft)
    P, R = createPR(S, GT, None, matching='single', n_thresh=n_thresh)
    return float(_trapz(P, R))


def auc_multi(S: np.ndarray, GThard: np.ndarray, GTsoft: np.ndarray, n_thresh: int = 100) -> float:
    """Legacy multi-match PR-AUC (for reconciliation with the old tables only)."""
    S, GT = _check(S, GThard)
    P, R = createPR(S, GT, np.asarray(GTsoft, dtype=bool), matching='multi', n_thresh=n_thresh)
    return float(_trapz(P, R))


def per_query_rank(S: np.ndarray, GTsoft: np.ndarray) -> np.ndarray:
    """1-based rank (over the database, descending similarity) of the best-ranked positive per query.

    nan for queries without a positive. Ties are broken by database index (stable sort)."""
    S, GT = _check(S, GTsoft)
    order = np.argsort(-S, axis=0, kind='stable')                 # (n_db, n_q) db indices, best first
    ranked_gt = GT[order, np.arange(S.shape[1])[None, :]]        # positives in ranked order
    out = np.full(S.shape[1], np.nan)
    has = ranked_gt.any(0)
    out[has] = ranked_gt[:, has].argmax(0) + 1
    return out


def paired(ranks_real: np.ndarray, ranks_synth: np.ndarray,
           source_map: Sequence[int]) -> np.ndarray:
    """Pair each synthetic query's rank with its real source query's rank.

    ranks_real[i]: rank of real query i; ranks_synth[j]: rank of synthetic query j;
    source_map[j]: index i of synthetic query j's source. Returns an (n_synth, 2) array of
    (source_rank, synth_rank)."""
    ranks_real = np.asarray(ranks_real, dtype=float)
    ranks_synth = np.asarray(ranks_synth, dtype=float)
    source_map = np.asarray(source_map, dtype=int)
    assert len(source_map) == len(ranks_synth)
    return np.stack([ranks_real[source_map], ranks_synth], axis=1)


def all_metrics(S: np.ndarray, GThard: np.ndarray, GTsoft: np.ndarray) -> dict:
    ranks_full = per_query_rank(S, GTsoft)
    has = np.asarray(GTsoft, bool).any(0)          # queries without a positive are excluded from EVERY metric
    if not has.all():
        S, GThard, GTsoft = np.asarray(S)[:, has], np.asarray(GThard)[:, has], np.asarray(GTsoft)[:, has]
    ranks = per_query_rank(S, GTsoft)
    return {
        'R@1': recall_at_k(S, GTsoft, 1),
        'R@5': recall_at_k(S, GTsoft, 5),
        'R@10': recall_at_k(S, GTsoft, 10),
        'AUC_single': auc_single(S, GTsoft),
        'AUC_multi': auc_multi(S, GThard, GTsoft),
        'rank_median': float(np.nanmedian(ranks)) if np.isfinite(ranks).any() else float('nan'),
        'rank_mean': float(np.nanmean(ranks)) if np.isfinite(ranks).any() else float('nan'),
    }, ranks_full
