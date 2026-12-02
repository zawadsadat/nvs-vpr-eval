# =====================================================================
# Visual Place Recognition: A Tutorial - dataset loaders (rebuild: originals only)
# Synthetic-view GT is derived at evaluation time from manifests; no GT file is ever written here.
# =====================================================================

import os
import urllib.request
import zipfile
from glob import glob
from PIL import Image
import numpy as np
from scipy.signal import convolve2d
from abc import ABC, abstractmethod


class Dataset(ABC):
    @abstractmethod
    def load(self):
        raise NotImplementedError

    @abstractmethod
    def download(self, destination: str):
        raise NotImplementedError


class GardensPointDataset(Dataset):
    def __init__(self, destination: str = 'images/GardensPoint/'):
        self.destination = destination

    def load_paths(self):
        """Return (ref_paths, query_paths, GThard, GTsoft) without reading any image."""
        print('===== Load dataset GardensPoint day_right--night_right')
        if not os.path.exists(self.destination):
            self.download(self.destination)

        fns_db = sorted(glob(os.path.join(self.destination, 'day_right', '*.jpg')))
        fns_q = sorted(glob(os.path.join(self.destination, 'night_right', '*.jpg')))

        imgs_db, imgs_q = fns_db, fns_q  # paths only

        nref = len(imgs_db)
        nqry = len(imgs_q)

        # Base GT: identity mapping for the original queries (Image000..Image199)
        GThard = np.zeros((nref, nqry), dtype=bool)
        for i in range(min(nref, nqry)):
            GThard[i, i] = True

        # rebuild: hand-coded GT dictionary for injected queries removed.

        GTsoft = convolve2d(GThard.astype(int), np.ones((17, 1), int), mode='same').astype(bool)
        return imgs_db, imgs_q, GThard, GTsoft

    def load(self):
        fns_db, fns_q, GThard, GTsoft = self.load_paths()
        imgs_db = [np.array(Image.open(fn).convert("RGB")) for fn in fns_db]
        imgs_q  = [np.array(Image.open(fn).convert("RGB")) for fn in fns_q]
        return imgs_db, imgs_q, GThard, GTsoft

    def download(self, destination):
        fn = 'GardensPoint_Walking.zip'
        url = 'https://www.tu-chemnitz.de/etit/proaut/datasets/' + fn
        os.makedirs(destination, exist_ok=True)
        urllib.request.urlretrieve(url, os.path.join(destination, fn))
        with zipfile.ZipFile(os.path.join(destination, fn), 'r') as z:
            z.extractall(destination)
        os.remove(os.path.join(destination, fn))


class StLuciaDataset(Dataset):
    def __init__(self, destination: str = 'images/StLucia_small/'):
        self.destination = destination

    def load_paths(self):
        """Return (ref_paths, query_paths, GThard, GTsoft) without reading any image."""
        print('===== Load dataset StLucia 100909_0845--180809_1545 (small version)')
        if not os.path.exists(self.destination):
            self.download(self.destination)

        fns_db = sorted(glob(os.path.join(self.destination, '100909_0845', '*.jpg')))
        fns_q  = sorted(glob(os.path.join(self.destination, '180809_1545', '*.jpg')))

        imgs_db, imgs_q = fns_db, fns_q  # paths only

        gt = np.load(os.path.join(self.destination, 'GT.npz'), allow_pickle=True)
        nqry = len(imgs_q)
        GThard = gt['GThard'].astype(bool)[:, :nqry]
        GTsoft = gt['GTsoft'].astype(bool)[:, :nqry]
        return imgs_db, imgs_q, GThard, GTsoft

    def load(self):
        fns_db, fns_q, GThard, GTsoft = self.load_paths()
        imgs_db = [np.array(Image.open(fn).convert("RGB")) for fn in fns_db]
        imgs_q  = [np.array(Image.open(fn).convert("RGB")) for fn in fns_q]
        return imgs_db, imgs_q, GThard, GTsoft

    def download(self, destination):
        fn = 'StLucia_small.zip'
        url = 'https://www.tu-chemnitz.de/etit/proaut/datasets/' + fn
        os.makedirs(destination, exist_ok=True)
        urllib.request.urlretrieve(url, os.path.join(destination, fn))
        with zipfile.ZipFile(os.path.join(destination, fn), 'r') as z:
            z.extractall(destination)
        os.remove(os.path.join(destination, fn))


class SFUDataset(Dataset):
    def __init__(self, destination: str = 'images/SFU/'):
        self.destination = destination

    def load_paths(self):
        """Return (ref_paths, query_paths, GThard, GTsoft) without reading any image."""
        print('===== Load dataset SFU dry--jan')
        if not os.path.exists(self.destination):
            self.download(self.destination)

        # dry = reference, jan = query (as used by tutorial)
        fns_db = sorted(glob(os.path.join(self.destination, 'dry', '*.jpg')))
        fns_q  = sorted(glob(os.path.join(self.destination, 'jan', '*.jpg')))

        imgs_db, imgs_q = fns_db, fns_q  # paths only

        gt_path = os.path.join(self.destination, 'GT.npz')
        if not os.path.isfile(gt_path):
            raise FileNotFoundError(gt_path)

        gt_data = np.load(gt_path, allow_pickle=True)
        GThard0 = gt_data['GThard'].astype(bool)
        GTsoft0 = gt_data['GTsoft'].astype(bool)

        nref = len(imgs_db)
        nqry = len(imgs_q)

        if GThard0.shape[0] != nref:
            raise ValueError(f"SFU GT rows {GThard0.shape[0]} != #ref images {nref}. Wrong GT.npz?")

        if GThard0.shape[1] != nqry:
            raise ValueError(f"SFU GT cols {GThard0.shape[1]} != #query images {nqry}. Wrong GT.npz?")
        GThard, GTsoft = GThard0, GTsoft0
        # rebuild: synthetic-query GT dictionary and on-disk GT rewriting removed; GT files are never written.

        return imgs_db, imgs_q, GThard, GTsoft
    def load(self):
        fns_db, fns_q, GThard, GTsoft = self.load_paths()
        imgs_db = [np.array(Image.open(fn).convert("RGB")) for fn in fns_db]
        imgs_q  = [np.array(Image.open(fn).convert("RGB")) for fn in fns_q]
        return imgs_db, imgs_q, GThard, GTsoft

    def download(self, destination):
        fn = 'SFU.zip'

        url = 'https://www.tu-chemnitz.de/etit/proaut/datasets/' + fn
        os.makedirs(destination, exist_ok=True)
        urllib.request.urlretrieve(url, os.path.join(destination, fn))
        with zipfile.ZipFile(os.path.join(destination, fn), 'r') as z:
            z.extractall(destination)
        os.remove(os.path.join(destination, fn))


class CorridorDataset(Dataset):
    def __init__(self, destination: str = 'images/Corridor/'):
        self.destination = destination

    def load_paths(self):
        """Return (ref_paths, query_paths, GThard, GTsoft) without reading any image."""
        print('===== Load dataset Corridor ref--query')

        ref_dir = os.path.join(self.destination, 'ref')
        qry_dir = os.path.join(self.destination, 'query')
        gt_path = os.path.join(self.destination, 'ground_truth_111.npy')  # rebuild: original 111 queries only

        if not os.path.isdir(ref_dir):
            raise FileNotFoundError(ref_dir)
        if not os.path.isdir(qry_dir):
            raise FileNotFoundError(qry_dir)
        if not os.path.isfile(gt_path):
            raise FileNotFoundError(gt_path)

        def _stem_int(p):
            return int(os.path.splitext(os.path.basename(p))[0])

        fns_db = sorted(glob(os.path.join(ref_dir, '*.jpg')), key=_stem_int)
        fns_q  = sorted(glob(os.path.join(qry_dir, '*.jpg')), key=_stem_int)

        imgs_db, imgs_q = fns_db, fns_q  # paths only

        nref = len(imgs_db)
        nqry = len(imgs_q)

        gt = np.load(gt_path, allow_pickle=True)

        # Build GThard: the stored window lists are the hard GT positives
        GThard = np.zeros((nref, nqry), dtype=bool)
        if isinstance(gt, np.ndarray) and gt.ndim == 2 and gt.shape[1] == 2 and gt.dtype != object:
            # Format A: Nx2 int pairs [ref_idx, q_idx]
            for ref_idx, q_idx in gt.astype(int):
                if 0 <= ref_idx < nref and 0 <= q_idx < nqry:
                    GThard[ref_idx, q_idx] = True
        else:
            # Format B: object rows [q_idx, refs_list]
            for row in gt:
                q_idx = int(row[0])
                if q_idx >= nqry:
                    continue
                refs = row[1]
                ref_list = [int(refs)] if isinstance(refs, (int, np.integer)) else [int(r) for r in list(refs)]
                for ref_idx in ref_list:
                    if 0 <= ref_idx < nref:
                        GThard[ref_idx, q_idx] = True

        # GTsoft: blur GThard with a ±8 (17-row) window
        GTsoft = convolve2d(GThard.astype(int), np.ones((17, 1), int), mode='same').astype(bool)

        return imgs_db, imgs_q, GThard, GTsoft

    def load(self):
        fns_db, fns_q, GThard, GTsoft = self.load_paths()
        imgs_db = [np.array(Image.open(fn).convert("RGB")) for fn in fns_db]
        imgs_q  = [np.array(Image.open(fn).convert("RGB")) for fn in fns_q]
        return imgs_db, imgs_q, GThard, GTsoft

    def download(self, destination):
        raise NotImplementedError('Corridor dataset must be provided manually.')


class ESSEX3IN1Dataset(Dataset):
    def __init__(self, destination: str = 'images/ESSEX3IN1/'):
        self.destination = destination

    def load_paths(self):
        """Return (ref_paths, query_paths, GThard, GTsoft) without reading any image."""
        print('===== Load dataset ESSEX3IN1 ref--query')

        ref_dir = os.path.join(self.destination, 'ref')
        qry_dir = os.path.join(self.destination, 'query')
        gt_path = os.path.join(self.destination, 'GT.npz')  # original VPR-Bench GT: 210x210 identity, columns indexed by frame stem

        if not os.path.isdir(ref_dir):
            raise FileNotFoundError(ref_dir)
        if not os.path.isdir(qry_dir):
            raise FileNotFoundError(qry_dir)
        if not os.path.isfile(gt_path):
            raise FileNotFoundError(gt_path)

        def _stem_int(p):
            return int(os.path.splitext(os.path.basename(p))[0])

        fns_db = sorted(glob(os.path.join(ref_dir,  '*.jpg')), key=_stem_int)
        fns_q  = sorted(glob(os.path.join(qry_dir, '*.jpg')), key=_stem_int)

        imgs_db, imgs_q = fns_db, fns_q  # paths only

        gt = np.load(gt_path, allow_pickle=True)
        GThard0 = gt['GThard'].astype(bool)
        GTsoft0 = gt['GTsoft'].astype(bool)

        nref = len(imgs_db)
        if GThard0.shape[0] != nref:
            raise ValueError(f"ESSEX3IN1 GT rows {GThard0.shape[0]} != #ref images {nref}. Wrong GT file?")

        # GT rows/columns are indexed by frame stem (0..209); select by stem so the result is
        # correct even if a frame were missing on disk.
        q_stems = [_stem_int(p) for p in fns_q]
        r_stems = [_stem_int(p) for p in fns_db]
        if r_stems != list(range(nref)):
            raise ValueError('ESSEX3IN1 ref stems are not 0..nref-1')
        if GThard0.shape[1] != 210 or len(q_stems) != 210:
            raise ValueError(f'ESSEX3IN1 expects 210 query frames and a 210x210 GT, got {len(q_stems)} / {GThard0.shape}')
        GThard = GThard0[:, q_stems]
        GTsoft = GTsoft0[:, q_stems]
        return imgs_db, imgs_q, GThard, GTsoft

    def load(self):
        fns_db, fns_q, GThard, GTsoft = self.load_paths()
        imgs_db = [np.array(Image.open(fn).convert("RGB")) for fn in fns_db]
        imgs_q  = [np.array(Image.open(fn).convert("RGB")) for fn in fns_q]
        return imgs_db, imgs_q, GThard, GTsoft

    def download(self, destination):
        raise NotImplementedError('ESSEX3IN1 is a local dataset.')
