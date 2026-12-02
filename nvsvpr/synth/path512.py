"""GenWarp's 512 x 512 image path, reproduced exactly for the control conditions (2026-11-23, see results/resize_path.md).

genwarp_script/genwarp_runner.py + genwarp/GenWarp.py:
  in : PIL RGB -> pad_to_multiple(8) (black, centred) -> to_tensor -> .half() -> GenWarp.preprocess_image =
       F.interpolate(image, (512, 512)) with the default mode 'nearest'  (a squash: no crop, no pad beyond the
       multiple-of-8 letterbox, aspect ratio NOT preserved)
  out: synthesized (512^2 float) -> .float().clamp(0, 1) -> to_pil_image (x * 255 truncated to uint8) ->
       unpad(pil, pad) (applied to the 512 image with the original-pixel offsets, as the runner does) ->
       resize((orig_w, orig_h), Image.BICUBIC) -> JPEG quality 95
Everything here is CPU-only and needs torch, torchvision, PIL, numpy (ENV_VPR or ENV_GENWARP).
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor, to_pil_image

SIZE = 512


def pad_to_multiple(pil, mult=8):
    w, h = pil.size
    nw, nh = int(np.ceil(w / mult) * mult), int(np.ceil(h / mult) * mult)
    if (nw, nh) == (w, h):
        return pil, (0, 0, 0, 0)
    canvas = Image.new('RGB', (nw, nh), (0, 0, 0))
    l, t = (nw - w) // 2, (nh - h) // 2
    canvas.paste(pil, (l, t))
    return canvas, (l, t, nw - w - l, nh - h - t)


def unpad(pil, pad):
    l, t, r, b = pad
    if (l, t, r, b) == (0, 0, 0, 0):
        return pil
    w, h = pil.size
    return pil.crop((l, t, w - r, h - b))


def to512_tensor(pil):
    """source PIL -> (1, 3, 512, 512) half tensor exactly as GenWarp receives it; also the pad and padded size."""
    proc, pad = pad_to_multiple(pil)
    x = to_tensor(proc)[None].half()
    return F.interpolate(x, (SIZE, SIZE)), pad, proc.size


def tensor_to_uint8(t512):
    """(1, 3, 512, 512) float/half in [0, 1] -> (512, 512, 3) uint8, as torchvision's to_pil_image does (truncation)."""
    return np.asarray(to_pil_image(t512[0].float().clamp(0, 1).cpu()))


def back(arr512_uint8, pad, orig_size):
    """512^2 uint8 RGB -> original size, exactly the runner's output path for the synthesized image."""
    pil = unpad(Image.fromarray(arr512_uint8), pad)
    if pil.size != tuple(orig_size):
        pil = pil.resize(tuple(orig_size), Image.BICUBIC)
    return pil


def save_jpeg(pil, path):
    pil.save(path, quality=95)
