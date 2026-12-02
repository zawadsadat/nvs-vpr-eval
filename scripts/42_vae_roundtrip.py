#!/usr/bin/env python
"""A2 (2026-11-23): vae_roundtrip (identity pose). ENV_GENWARP, GPU.
source -> GenWarp's 512 path (nvsvpr/synth/path512.py: pad to 8, to_tensor, half, F.interpolate nearest 512^2) ->
GenWarp.encode_images (vae_image_processor.preprocess, vae.encode(.).latent_dist.mean * 0.18215: the latent MEAN, no
noise) -> GenWarp.decode_latents (1 / 0.18215, vae.decode, (x / 2 + 0.5).clamp) -> the runner's output path (to_pil,
unpad, BICUBIC to the source size) -> JPEG q95. No denoising. The VAE is GenWarp's own sd-vae-ft-mse, float16 as in
generation (half_precision_weights=True); GenWarp's own encode_images / decode_latents / preprocess_image are called.

  python scripts/42_vae_roundtrip.py --datasets GardensPoint StLucia SFU Corridor ESSEX3IN1 [--fp32-check 20] [--device cuda]

Output <base>_vae.jpg in Generatedviews/seed<s>/<ds>_query_<n>_zero/, log vae_params_log.csv in the same folder.
--fp32-check K: for the first K sources (spread over the datasets given) also run the VAE in float32 and write the mean
absolute pixel difference (0-255) between the float16 and float32 outputs to results/vae_precision.md.
"""
import argparse
import csv
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENWARP_ROOT = os.environ.get('GENWARP_ROOT', os.path.expanduser('~/genwarp'))   # clone of github.com/sony/genwarp
sys.path.insert(0, REPO); sys.path.insert(0, GENWARP_ROOT)
from nvsvpr.synth import path512 as P

COLS = ['idx', 'source_stem', 'file', 'seconds', 'dtype']


def vae_ns(dtype, device):
    from diffusers import AutoencoderKL
    from diffusers.image_processor import VaeImageProcessor
    vae = AutoencoderKL.from_pretrained(os.path.join(GENWARP_ROOT, 'checkpoints', 'sd-vae-ft-mse')).to(device, dtype=dtype)
    vae.requires_grad_(False)
    sf = 2 ** (len(vae.config.block_out_channels) - 1)
    return SimpleNamespace(vae=vae, vae_image_processor=VaeImageProcessor(vae_scale_factor=sf, do_convert_rgb=True),
                           cfg=SimpleNamespace(height=512, width=512), dtype=dtype, device=device)


@torch.no_grad()
def roundtrip(ns, pil):
    from genwarp.GenWarp import GenWarp
    proc, pad = P.pad_to_multiple(pil)
    from torchvision.transforms.functional import to_tensor
    x = to_tensor(proc)[None].to(ns.device).to(ns.dtype)          # the runner passes src_image.half() (float32 here for fp32)
    x = GenWarp.preprocess_image(ns, x)                            # F.interpolate(image, (512, 512)), mode 'nearest'
    lat = GenWarp.encode_images(ns, x)
    rgb = GenWarp.decode_latents(ns, lat)                          # (1, 3, 512, 512) in [0, 1]
    arr = P.tensor_to_uint8(rgb)
    return arr, P.back(arr, pad, pil.size), P.tensor_to_uint8(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', required=True); ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    ap.add_argument('--fp32-check', type=int, default=0); ap.add_argument('--device', default='cuda'); ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    from nvsvpr import gen_n
    from nvsvpr.datasets import load as load_ds   # numpy-only path for Pitts30k; legacy loaders for the small datasets
    dev = a.device
    ns16 = vae_ns(torch.float16 if dev == 'cuda' else torch.float32, dev)
    ns32 = vae_ns(torch.float32, dev) if a.fp32_check else None
    check, t_all, n_done = [], time.time(), 0
    per_ds_check = int(np.ceil(a.fp32_check / max(1, len(a.datasets)))) if a.fp32_check else 0
    for ds in a.datasets:
        sp = load_ds(ds); src_of = dict(zip(sp.query_stems, sp.query_paths)); n = gen_n('genwarp', ds); k_ds = 0
        for s in a.seeds:
            folder = os.path.join(REPO, 'Generatedviews', f'seed{s}', f'{ds}_query_{n}_zero')
            prm = sorted(csv.DictReader(open(os.path.join(folder, 'genwarp_params_log.csv'))), key=lambda r: int(r['idx']))[:a.limit]
            logp = os.path.join(folder, 'vae_params_log.csv')
            log = {r['file']: r for r in csv.DictReader(open(logp))} if os.path.exists(logp) else {}
            for r in prm:
                fn = r['out_file'][:-4] + '_vae.jpg'; out = os.path.join(folder, fn)
                pil = None
                if not (fn in log and os.path.exists(out)):
                    t0 = time.time(); pil = Image.open(src_of[r['source_stem']]).convert('RGB')
                    arr16, img, _ = roundtrip(ns16, pil); P.save_jpeg(img, out); n_done += 1
                    log[fn] = dict(idx=r['idx'], source_stem=r['source_stem'], file=fn, seconds=f'{time.time() - t0:.3f}', dtype=str(ns16.dtype))
                if ns32 is not None and k_ds < per_ds_check and len(check) < a.fp32_check:
                    pil = pil or Image.open(src_of[r['source_stem']]).convert('RGB')
                    arr16, img16, _ = roundtrip(ns16, pil); arr32, img32, in32 = roundtrip(ns32, pil)
                    d512 = np.abs(arr16.astype(float) - arr32.astype(float)).mean()
                    dorig = np.abs(np.asarray(img16, float) - np.asarray(img32, float)).mean()
                    src512 = np.abs(arr32.astype(float) - in32.astype(float)).mean()
                    check.append((ds, s, r['source_stem'], d512, dorig, src512)); k_ds += 1
            tmp = f'{logp}.tmp{os.getpid()}'
            with open(tmp, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(sorted(log.values(), key=lambda x: int(x['idx'])))
            os.replace(tmp, logp)
            print(f'[{ds} s{s}] {len(log)} vae views ({time.time() - t_all:.0f}s)', flush=True)
    if check:
        c = np.array([x[3:] for x in check], float)
        txt = ['# VAE round-trip: float16 (as in generation) vs float32\n',
               f'{len(check)} sources ({", ".join(sorted(set(x[0] for x in check)))}), GenWarp sd-vae-ft-mse, latent mean, no noise. '
               'Mean absolute pixel difference on the 0–255 scale, averaged over pixels and channels.\n',
               '| image | fp16 vs fp32, 512 frame | fp16 vs fp32, source size (after BICUBIC back) | fp32 round-trip vs its own 512 input |\n|---|---|---|---|']
        txt += [f'| {x[0]} s{x[1]} {x[2]} | {x[3]:.3f} | {x[4]:.3f} | {x[5]:.3f} |' for x in check]
        txt.append(f'| **mean** | **{c[:, 0].mean():.3f}** | **{c[:, 1].mean():.3f}** | {c[:, 2].mean():.3f} |\n')
        txt.append(f'Maximum over the {len(check)} images: {c[:, 0].max():.3f} (512 frame), {c[:, 1].max():.3f} (source size). The last column puts the '
                   'precision difference in scale: it is the VAE round-trip error itself (float32).\n')
        open(os.path.join(REPO, 'results', 'vae_precision.md'), 'w').write('\n'.join(txt)); print('\n'.join(txt))
    print(f'DONE {n_done} new vae views in {time.time() - t_all:.0f}s, {(time.time() - t_all) / max(1, n_done):.3f} s per image', flush=True)


if __name__ == '__main__':
    main()
