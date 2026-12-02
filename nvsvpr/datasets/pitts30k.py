"""Pitts30k TEST split (query side only in this project; no reference-side experiment).

Layout (pre-split, the VPR-datasets-downloader format): <root>/database/*.jpg (10,000) and <root>/queries/*.jpg
(6,816), 640x480, file name '@UTM_east@UTM_north@zone@band@lat@lon@pano_id@tile@...@.jpg'. <root> comes from
configs/datasets.yaml and lies OUTSIDE the repo (read-only; nothing is ever written there).

Ground truth: database image i is a positive for query j iff their UTM distance is <= pos_dist_m (25 m, the standard
Pitts30k criterion). GThard = GTsoft = that matrix; no frame-window dilation. Computed in memory, never saved.
Only numpy + yaml are needed, so the GenWarp runner (ENV_GENWARP) can import this module for the selection.
"""
import functools
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPECTED = (10000, 6816)


def config():
    path = os.path.join(REPO, 'configs', 'datasets.yaml')
    try:
        import yaml
        cfg = yaml.safe_load(open(path))['Pitts30k']
    except ImportError:            # ENV_TF has no pyyaml: the entry is flat 'key: value   # comment' lines
        cfg, inside = {}, False
        for ln in open(path):
            if not ln.strip() or ln.lstrip().startswith('#'):
                continue
            if not ln.startswith(' '):
                inside = ln.strip().rstrip(':') == 'Pitts30k'; continue
            if inside:
                k, v = ln.split('#')[0].split(':', 1); cfg[k.strip()] = v.strip()
    cfg['root'] = os.path.expanduser(os.environ.get('PITTS30K_ROOT', cfg['root']))   # '~' allowed; PITTS30K_ROOT overrides the yaml
    assert os.path.isdir(cfg['root']), cfg['root']
    return cfg


def utm_of(path):
    f = os.path.basename(path).split('@')
    return float(f[1]), float(f[2])


def _list(d):
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith('.jpg')]


@functools.lru_cache(maxsize=1)
def load_raw():
    """(ref_paths, query_paths, GT (n_ref, n_query) bool, utm_ref (n_ref, 2), utm_query (n_query, 2))."""
    cfg = config()
    ref = _list(os.path.join(cfg['root'], cfg['database'])); qry = _list(os.path.join(cfg['root'], cfg['queries']))
    assert (len(ref), len(qry)) == EXPECTED, f'Pitts30k test: expected {EXPECTED}, found {(len(ref), len(qry))}'
    ur = np.array([utm_of(p) for p in ref], np.float64); uq = np.array([utm_of(p) for p in qry], np.float64)
    thr2 = float(cfg['pos_dist_m']) ** 2
    GT = np.zeros((len(ref), len(qry)), bool)
    for j0 in range(0, len(qry), 512):
        d2 = ((ur[:, None, :] - uq[None, j0:j0 + 512, :]) ** 2).sum(-1)
        GT[:, j0:j0 + 512] = d2 <= thr2
    return ref, qry, GT, ur, uq


def queries_with_positive():
    """Sorted query paths that have at least one positive (the pool the synthetic sources are selected from)."""
    _, qry, GT, _, _ = load_raw()
    has = GT.any(0)
    return [p for p, h in zip(qry, has) if h]
