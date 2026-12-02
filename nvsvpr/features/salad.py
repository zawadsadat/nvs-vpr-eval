"""SALAD (Izquierdo & Civera, CVPR 2024): DINOv2 ViT-B/14 backbone (last 4 blocks fine-tuned, norm layer,
class token returned) + Sinkhorn-aggregated local descriptors: 64 clusters x 128 dims + 256-d global token
= 8448-d, L2-normalised. Input 322x322 (23 x 23 patches).

Official code: github.com/serizba/salad (cloned to extern/salad; only the plain-torch backbone and aggregator
modules are imported, pytorch_lightning is not needed). The DINOv2 architecture comes from the
facebookresearch/dinov2 torch-hub repo (cached in ~/.cache/torch/hub, loaded with pretrained=False because
the SALAD checkpoint carries the full backbone). Official weights: weights/dino_salad.ckpt
(https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt, 352,040,378 bytes); a flat state
dict with `backbone.` / `aggregator.` prefixes. Preprocessing as in the official eval.py: resize to 322x322
(bilinear), ImageNet mean/std.
"""
import os
import sys
from typing import List

import numpy as np

from . import Descriptor, REPO

WEIGHTS = os.path.join(REPO, 'weights', 'dino_salad.ckpt')
BACKBONE_ARGS = dict(model_name='dinov2_vitb14', num_trainable_blocks=4, return_token=True, norm_layer=True)
AGG_ARGS = dict(num_channels=768, num_clusters=64, cluster_dim=128, token_dim=256)
INPUT = 322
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
    root = os.path.join(REPO, 'extern', 'salad', 'models')
    # extern/salad/models/backbones/dinov2.py calls torch.hub.load('facebookresearch/dinov2', name) with the
    # default pretrained=True (346 MB download the checkpoint overrides anyway); build the same module here
    # with pretrained=False instead.
    dv = _load_module(os.path.join(root, 'backbones', 'dinov2.py'), 'salad_dinov2')
    DINOv2, DINOV2_ARCHS = dv.DINOv2, dv.DINOV2_ARCHS
    Agg = _load_module(os.path.join(root, 'aggregators', 'salad.py'), 'salad_agg').SALAD

    class Backbone(DINOv2):
        def __init__(self, model_name, num_trainable_blocks, norm_layer, return_token):
            nn.Module.__init__(self)
            self.model = torch.hub.load('facebookresearch/dinov2', model_name, pretrained=False)
            self.num_channels = DINOV2_ARCHS[model_name]
            self.num_trainable_blocks = num_trainable_blocks
            self.norm_layer = norm_layer
            self.return_token = return_token

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = Backbone(**BACKBONE_ARGS)
            self.aggregator = Agg(**AGG_ARGS)

        def forward(self, x):
            return self.aggregator(self.backbone(x))

    m = Model()
    sd = torch.load(WEIGHTS, map_location='cpu', weights_only=False)
    if 'state_dict' in sd:
        sd = sd['state_dict']
    m.load_state_dict(sd, strict=True)
    return m.eval()


class SALAD(Descriptor):
    name = 'SALAD'
    batch = 32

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
        return np.concatenate(out, 0) if out else np.zeros((0, 8448), np.float32)
