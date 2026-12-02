"""MixVPR (Ali-bey et al., WACV 2023): ResNet50 cropped after layer3 (1024 x 20 x 20 at 320x320 input)
+ 4 FeatureMixer blocks, 1024 channels x 4 rows -> 4096-d, L2-normalised.

Official code: github.com/amaralibey/MixVPR (cloned to extern/MixVPR; only the plain-torch backbone and
aggregator modules are imported, pytorch_lightning is not needed). Official weights:
weights/resnet50_MixVPR_4096_channels(1024)_rows(4).ckpt (Google Drive id 1vuz3PvnR7vxnDDLQrdHJaOA04SQrtk5L,
linked from the README, 43,747,109 bytes); a flat state dict with `backbone.` / `aggregator.` prefixes.
Preprocessing as in the official evaluation: resize to 320x320 (bilinear), ImageNet mean/std.
"""
import os
import sys
from typing import List

import numpy as np

from . import Descriptor, REPO

WEIGHTS = os.path.join(REPO, 'weights', 'resnet50_MixVPR_4096_channels(1024)_rows(4).ckpt')
AGG_CONFIG = dict(in_channels=1024, in_h=20, in_w=20, out_channels=1024, mix_depth=4, mlp_ratio=1, out_rows=4)
INPUT = 320
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _load_module(path, name):
    """Import a single source file without executing its package __init__ (the two extern repos both ship a
    `models` package, and MixVPR's backbones/__init__ pulls in timm via efficientnet)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_model():
    import torch
    import torch.nn as nn
    root = os.path.join(REPO, 'extern', 'MixVPR', 'models')
    ResNet = _load_module(os.path.join(root, 'backbones', 'resnet.py'), 'mixvpr_resnet').ResNet
    Agg = _load_module(os.path.join(root, 'aggregators', 'mixvpr.py'), 'mixvpr_agg').MixVPR

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = ResNet(model_name='resnet50', pretrained=False, layers_to_freeze=2, layers_to_crop=[4])
            self.aggregator = Agg(**AGG_CONFIG)

        def forward(self, x):
            return self.aggregator(self.backbone(x))

    m = Model()
    sd = torch.load(WEIGHTS, map_location='cpu', weights_only=False)
    if 'state_dict' in sd:
        sd = sd['state_dict']
    m.load_state_dict(sd, strict=True)
    return m.eval()


class MixVPR(Descriptor):
    name = 'MixVPR'
    batch = 64

    def __init__(self):
        self._m = None
        self._dev = None

    def _get(self):
        if self._m is None:
            import torch
            self._dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self._m = build_model().to(self._dev)
        return self._m

    def _prep(self, paths):
        import torch
        from PIL import Image
        import torchvision.transforms as T
        tf = T.Compose([T.Resize((INPUT, INPUT), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(), T.Normalize(MEAN, STD)])
        return torch.stack([tf(Image.open(p).convert('RGB')) for p in paths])

    def extract(self, paths: List[str]) -> np.ndarray:
        import torch
        m = self._get()
        out = []
        with torch.no_grad():
            for i in range(0, len(paths), self.batch):
                x = self._prep(paths[i:i + self.batch]).to(self._dev)
                out.append(m(x).float().cpu().numpy())
        return np.concatenate(out, 0) if out else np.zeros((0, 4096), np.float32)
