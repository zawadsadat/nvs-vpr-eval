#!/usr/bin/env python
"""A0 (2026-11-23): how GenWarp's pipeline turns a source into 512 x 512 and back -> results/resize_path.md and
results/resize_path_panel.jpg (3 sources per dataset: source | identity-pose GenWarp view, seed 1). Read-only, CPU."""
import csv
import os
import re
import sys

from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nvsvpr import DATASETS_ALL, gen_n
GW = os.environ.get('GENWARP_ROOT', os.path.expanduser('~/genwarp'))


def quote(path, patterns, ctx=0):
    L = open(path).read().split('\n'); out = []
    for i, l in enumerate(L):
        if any(re.search(p, l) for p in patterns):
            out.append(f'{os.path.relpath(path, REPO) if path.startswith(REPO) else path}:{i + 1}: {l.rstrip()}')
    return '\n'.join(out)


def main():
    runner = os.path.join(REPO, 'genwarp_script', 'genwarp_runner.py'); gwp = os.path.join(GW, 'genwarp', 'GenWarp.py')
    sizes, padded = {}, {}
    for ds in DATASETS_ALL:
        n = gen_n('genwarp', ds)
        for s in (1, 2, 3):
            for r in csv.DictReader(open(os.path.join(REPO, 'Generatedviews', f'seed{s}', f'{ds}_query_{n}_zero', 'genwarp_params_log.csv'))):
                wh = (int(r['orig_w']), int(r['orig_h'])); sizes.setdefault(ds, {}).setdefault(wh, 0); sizes[ds][wh] += 1
                if wh[0] % 8 or wh[1] % 8:
                    padded.setdefault(ds, set()).add(r['source_stem'])
    S = ['# GenWarp\'s 512 x 512 path (A0, 2026-11-23)\n',
         '**Answer: it is a SQUASH (non-uniform resize to 512 × 512), not a centre crop and not a pad.** Every source is resized to '
         '512 × 512 regardless of its aspect ratio, with nearest-neighbour interpolation on the way in; the generated view is resized back to '
         'the source size with PIL bicubic and saved as JPEG quality 95. The only padding is a black letterbox to a multiple of 8 pixels before '
         'the squash, which is a no-op for every source whose sides are multiples of 8 (all except the ESSEX3IN1 frames listed below). No image '
         'was regenerated; the new control conditions (scripts/41_controls.py, 42_vae_roundtrip.py, nvsvpr/synth/path512.py) use exactly this path.\n',
         '## The code\n', 'Input side, `genwarp_script/genwarp_runner.py` (pad to a multiple of 8, tensor, half precision) and `GenWarp.preprocess_image`:\n',
         '```\n' + quote(runner, [r'def pad_to_multiple', r'nw, nh = int\(np.ceil', r'canvas = Image.new', r'pil_proc, pad = pad_to_multiple',
                                  r'src_image = to_tensor\(pil_proc\)', r'src_image, src_depth = src_image.half']) + '\n'
         + quote(gwp, [r'src_image = self.preprocess_image', r'image = F.interpolate\(', r'image, \(self.cfg.height, self.cfg.width\)']) + '\n```\n',
         '`F.interpolate(image, size)` without a `mode` argument uses `mode=\'nearest\'` (PyTorch default): nearest-neighbour, no antialiasing, '
         'applied to the half-precision tensor. Height and width are both 512 (GenWarp config), so the aspect ratio is not preserved '
         '(640 × 360 GardensPoint is stretched vertically by 1.42, 640 × 480 StLucia / Pitts30k by 1.07, 752 × 480 SFU by 1.10 (and squeezed '
         'horizontally), 160 × 120 Corridor is upsampled, 2160 × 2160 ESSEX3IN1 is downsampled 4.2× by nearest neighbour).\n',
         'Output side (`genwarp_runner.py`):\n',
         '```\n' + quote(runner, [r'synth = to_pil_image', r'synth = unpad\(synth, pad\)', r'synth = synth.resize', r'synth.save\(out_jpg',
                                  r'warped = warped.resize', r'mask_pil = mask_pil.resize']) + '\n```\n',
         '- synthesized view: `to_pil_image` (×255, truncated to uint8) → `unpad` → **PIL BICUBIC** to the source size → **JPEG quality 95**.\n'
         '- depth-warped image (`_warped.png`): **PIL BILINEAR** to the padded source size, then unpad, saved as PNG (lossless).\n'
         '- mask (`_mask.png`): **PIL NEAREST**, PNG.\n',
         '## Padded sources (sides not multiples of 8)\n']
    if padded:
        for ds, st in padded.items():
            S.append(f'- {ds}: {len(st)} distinct source(s) ({", ".join(sorted(st)[:10])}); sizes ' + ', '.join(f'{w}×{h} ({c})' for (w, h), c in sizes[ds].items() if w % 8 or h % 8) + '.')
        S.append('\nFor these the runner pads with black to a multiple of 8 before the squash and, on the way back, applies `unpad` with the '
                 'ORIGINAL-pixel offsets to the 512 × 512 output before resizing, i.e. it trims a few pixels of the 512 image instead of the pad '
                 '(a sub-1 % geometric mismatch on these few frames only). The control conditions reproduce the same path, including this.\n')
    else:
        S.append('None.\n')
    S.append('## Source sizes (zero-pose folders, seeds 1–3)\n')
    S.append('| dataset | sizes (count over seeds 1–3) |\n|---|---|')
    S += [f'| {ds} | ' + ', '.join(f'{w}×{h} ({c})' for (w, h), c in sorted(sizes[ds].items(), key=lambda t: -t[1])) + ' |' for ds in DATASETS_ALL]
    S.append('\nPanel: `results/resize_path_panel.jpg`, three seed-1 sources per dataset, source | GenWarp view at the identity pose (ele 0, r 0).\n')
    open(os.path.join(REPO, 'results', 'resize_path.md'), 'w').write('\n'.join(S)); print('\n'.join(S))
    # panel
    import matplotlib
    fnt = ImageFont.truetype(os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf', 'DejaVuSerif.ttf'), 18)
    from nvsvpr import datasets
    H, rows = 200, []
    for ds in DATASETS_ALL:
        sp = datasets.load(ds); src = dict(zip(sp.query_stems, sp.query_paths)); n = gen_n('genwarp', ds)
        folder = os.path.join(REPO, 'Generatedviews', 'seed1', f'{ds}_query_{n}_zero')
        for r in sorted(csv.DictReader(open(os.path.join(folder, 'genwarp_params_log.csv'))), key=lambda r: int(r['idx']))[:3]:
            ims = [Image.open(p).convert('RGB') for p in (src[r['source_stem']], os.path.join(folder, r['out_file']))]
            ims = [im.resize((int(round(im.width * H / im.height)), H), Image.LANCZOS) for im in ims]
            t = Image.new('RGB', (ims[0].width + ims[1].width + 6, H + 26), 'white'); ImageDraw.Draw(t).text((2, 2), f'{ds}: source | identity-pose GenWarp', fill='black', font=fnt)
            t.paste(ims[0], (0, 26)); t.paste(ims[1], (ims[0].width + 6, 26)); rows.append(t)
    W = max(t.width for t in rows); cols = 3; nr = (len(rows) + cols - 1) // cols
    cw = max(t.width for t in rows); ch = max(t.height for t in rows)
    img = Image.new('RGB', (cols * cw + (cols - 1) * 12, nr * ch + (nr - 1) * 10), 'white')
    for i, t in enumerate(rows):
        r_, c_ = divmod(i, cols); img.paste(t, (c_ * (cw + 12), r_ * (ch + 10)))
    img.save(os.path.join(REPO, 'results', 'resize_path_panel.jpg'), quality=88); print('panel', img.size)


if __name__ == '__main__':
    main()
