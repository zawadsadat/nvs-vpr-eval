#!/usr/bin/env python
"""ZoeDepth mean depth of the first n Pitts30k sources of a seed, computed exactly as genwarp_runner.py does
(ZoeD_N infer on the image tensor, half precision, mean) -> manifests/pitts_zoe_depth_seed<seed>.csv. Lets the ViewCrafter
runner (d_r = r / D_zoe) start without waiting for the GenWarp params logs. ENV_GENWARP, GPU."""
import csv, os, sys
from os.path import join, basename, splitext
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, join(REPO, 'genwarp_script'))
from genwarp_runner import select, GENWARP_ROOT
import numpy as np, torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
seed, n = int(sys.argv[1]), int(sys.argv[2])
selected, _ = select('Pitts30k', 'query', seed, 1000)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False; torch.backends.cuda.matmul.allow_tf32 = True
zoe = torch.hub.load(join(GENWARP_ROOT, 'extern/ZoeDepth'), 'ZoeD_N', source='local', pretrained=True, trust_repo=True).to('cuda')
rows = []
for src in selected[:n]:
    pil = Image.open(src).convert('RGB'); assert pil.size[0] % 8 == 0 and pil.size[1] % 8 == 0
    x = to_tensor(pil)[None].to('cuda')
    with torch.no_grad():
        d = zoe.infer(x)
    d = (torch.from_numpy(d) if isinstance(d, np.ndarray) else d).to('cuda').half()
    rows.append(dict(source_stem=splitext(basename(src))[0], mean_depth=f'{float(d.mean(dim=(2, 3)).squeeze(1).item()):.4f}'))
    print(rows[-1], flush=True)
with open(join(REPO, 'manifests', f'pitts_zoe_depth_seed{seed}.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['source_stem', 'mean_depth']); w.writeheader(); w.writerows(rows)
