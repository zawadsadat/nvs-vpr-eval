"""Unit tests on toy matrices (run with `python tests/test_metrics.py` or pytest)."""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from nvsvpr.eval.metrics import recall_at_k, auc_single, auc_multi, per_query_rank, paired
from nvsvpr.eval.compose import similarity, sad_similarity
from nvsvpr.synth.manifest import inherit_gt, synth_gt_only, SynthRow


def _row(stem, side='query'):
    return SynthRow('toy', side, 100, 'mid', 'genwarp', 1, 1, f'/x/{stem}.jpg', stem, 5, 0, 0.2, 0.1, None)


def test_identity_S():
    n = 6
    S = np.eye(n, dtype=np.float32)
    GT = np.eye(n, dtype=bool)
    assert recall_at_k(S, GT, 1) == 1.0
    assert recall_at_k(S, GT, 5) == 1.0
    assert abs(auc_single(S, GT) - 1.0) < 1e-9
    assert abs(auc_multi(S, GT, GT) - 1.0) < 1e-9
    assert np.array_equal(per_query_rank(S, GT), np.ones(n))
    print('identity S: R@1=1, R@5=1, AUC_single=1, AUC_multi=1, ranks all 1  OK')


def test_reversed_S():
    n = 6
    S = np.eye(n, dtype=np.float32)[::-1]        # best match of query j is db n-1-j
    GT = np.eye(n, dtype=bool)
    assert recall_at_k(S, GT, 1) == 0.0
    ranks = per_query_rank(S, GT)
    assert (ranks > 1).all()
    assert auc_single(S, GT) < 0.5
    print(f'reversed S: R@1=0, ranks={ranks.astype(int).tolist()}, AUC_single={auc_single(S, GT):.3f}  OK')


def test_recall_ignores_queries_without_positive():
    S = np.eye(4, dtype=np.float32)
    GT = np.eye(4, dtype=bool); GT[:, 3] = False     # query 3 has no positive -> discarded
    assert recall_at_k(S, GT, 1) == 1.0
    r = per_query_rank(S, GT)
    assert np.isnan(r[3]) and (r[:3] == 1).all()
    print('queries without positives are discarded from R@K and get rank nan  OK')


def test_inherit_gt_toy():
    GTh = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=bool)   # 4 db x 3 queries
    GTs = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1], [0, 0, 1]], dtype=bool)
    stem_to_index = {'q0': 0, 'q1': 1, 'q2': 2}
    H, S, src = inherit_gt(GTh, GTs, [_row('q0')], 'query', stem_to_index)
    assert H.shape == (4, 4) and S.shape == (4, 4) and src.tolist() == [0]
    assert np.array_equal(H[:, 3], GTh[:, 0]) and np.array_equal(S[:, 3], GTs[:, 0])
    assert np.array_equal(H[:, :3], GTh) and np.array_equal(S[:, :3], GTs)
    Ho, So, _ = synth_gt_only(GTh, GTs, [_row('q0')], 'query', stem_to_index)
    assert Ho.shape == (4, 1) and np.array_equal(Ho[:, 0], GTh[:, 0]) and np.array_equal(So[:, 0], GTs[:, 0])
    # ref side: inherit a row
    r_map = {'r0': 0, 'r1': 1, 'r2': 2, 'r3': 3}
    H2, S2, src2 = inherit_gt(GTh, GTs, [_row('r2', 'ref'), _row('r0', 'ref')], 'ref', r_map)
    assert H2.shape == (6, 3) and src2.tolist() == [2, 0]
    assert np.array_equal(H2[4], GTh[2]) and np.array_equal(S2[5], GTs[0])
    # soft GT is copied, never re-dilated
    assert S2[4].sum() == GTs[2].sum()
    try:
        inherit_gt(GTh, GTs, [_row('nope')], 'query', stem_to_index)
        raise AssertionError('unknown stem did not raise')
    except KeyError:
        pass
    print('3-query toy: synthetic column inheriting column 0 is identical (hard+soft); ref-side rows; unknown stem raises  OK')


def test_paired():
    rr = np.array([1, 5, 2.])
    rs = np.array([3, 1.])
    p = paired(rr, rs, [1, 0])
    assert p.tolist() == [[5, 3], [1, 1]]
    print('paired ranks  OK')


def test_similarity():
    D = np.array([[1, 0], [0, 1], [3, 3.]], np.float32)
    S = similarity('CosPlace', D, D)
    assert np.allclose(np.diag(S), 1) and abs(S[0, 1]) < 1e-6 and abs(S[0, 2] - np.sqrt(0.5)) < 1e-6
    A = np.array([[1, 2, np.nan], [0, 0, 0]], np.float32)
    Q = np.array([[1, 1, 1.]], np.float32)
    S2 = sad_similarity(A, Q)
    assert abs(S2[0, 0] - (-(0 + 1) / 2)) < 1e-6 and abs(S2[1, 0] - (-3 / 3)) < 1e-6
    print('cosine similarity and NaN-aware SAD  OK')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
    print('ALL UNIT TESTS PASS')
