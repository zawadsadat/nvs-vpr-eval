#!/usr/bin/env python
"""
genwarp_runner.py — seeded, nested, resume-safe GenWarp novel-view generation for the rebuild.

Usage (genwarp environment, GPU):
  python genwarp_runner.py --dataset GardensPoint --side query --n 100 --magnitude mid --seed 1 \
         --out Generatedviews [--limit 3]
  python genwarp_runner.py --dataset Pitts30k --side query --n 1000 --magnitude mid --seed 1   (query side only;
         sources = seeded shuffle of the queries with >= 1 positive within 25 m; images read from configs/datasets.yaml)

Selection (nested by construction, identical for all magnitudes of a seed):
  rng = random.Random(f"{seed}-{dataset}-{side}"); shuffle the sorted ORIGINAL split file list;
  take the first n. The full shuffled order is written to
  manifests/selections/<dataset>_<side>_seed<seed>.txt before generating.

Pose (independent of n and of folder position):
  rng_pose = random.Random(f"{seed}-{dataset}-{side}-{magnitude}-{source_stem}")
  ele = rng_pose.choice(ELE[magnitude]); r = rng_pose.choice(R[magnitude]); azimuth = 0.
  r is in metres, added to the ZoeDepth mean depth: eye = sph2cart(azi, ele, mean_depth + r).

Diffusion noise: torch.manual_seed(sha256(f"{seed}-{dataset}-{side}-{magnitude}-{source_stem}") mod 2^31)
  immediately before the GenWarp call (GenWarp draws its latents with torch.randn, generator=None).

GenWarp settings: checkpoint multi1, fp16 weights, 20 steps, guidance 3.5, ZoeD_N depth,
  focal 19 mm (fovy from a 24 mm sensor height), 512x512 internal, output resized back to the
  original size, JPEG q95.

Outputs per image in <out>/seed<seed>/<dataset>_<side>_<n>_<magnitude>/:
  <idx:03d>_<stem>_ele<deg>_r<r>.jpg         synthesized view (original size)
  <idx:03d>_<stem>_ele<deg>_r<r>_warped.png  depth-warp only (GenWarp 'warped', resized to original size)
  <idx:03d>_<stem>_ele<deg>_r<r>_mask.png    warp validity mask (255 = pixel has a source correspondence)
  genwarp_params_log.csv                     idx, source_stem, ele_deg, azi_deg, radius, mean_depth,
                                             mask_fraction, seconds_per_view, ...
mask_fraction = fraction of target pixels (at the 512x512 working resolution) with NO source
  correspondence, i.e. mean(1 - mask) where GenWarp's returned 'mask' is 1 where the forward
  splat deposited at least one source pixel and 0 where it left a hole (see genwarp/ops.py:
  mask_hole = (warped == 0).all(channels); GenWarp returns 1 - mask_hole).

Manifest: rows for this folder are (re)written into manifests/generated.csv (deduplicated by path).
"""
import os
import sys
import csv
import time
import json
import hashlib
import argparse
import random
import traceback
from glob import glob
from os.path import join, basename, splitext

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENWARP_ROOT = os.environ.get('GENWARP_ROOT', os.path.expanduser('~/genwarp'))   # clone of github.com/sony/genwarp
sys.path.insert(0, GENWARP_ROOT)

ELE = {'zero': [0], 'low': [1, 2, 3, 4, 5], 'mid': [6, 7, 8, 9, 10], 'high': [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]}
R = {'zero': [0.0],   # zero-pose control: identical camera, GenWarp still runs depth + warp + diffusion
     'low': [0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20],
     'mid': [0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.30],
     'high': [0.31, 0.32, 0.33, 0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.40]}
AZI_DEG = 0.0
FOCAL_MM = 19.0
NEAR, FAR = 0.01, 100.0

# dataset id -> (ref split dir, query split dir), relative to images/
SPLITS = {
    'GardensPoint': ('GardensPoint/day_right', 'GardensPoint/night_right'),
    'StLucia':      ('StLucia_small/100909_0845', 'StLucia_small/180809_1545'),
    'SFU':          ('SFU/dry', 'SFU/jan'),
    'Corridor':     ('Corridor/ref', 'Corridor/query'),
    'ESSEX3IN1':    ('ESSEX3IN1/ref', 'ESSEX3IN1/query'),
}
MANIFEST_COLS = ['dataset', 'side', 'N', 'magnitude', 'generator', 'synth_seed', 'sel_seed', 'path',
                 'source_stem', 'ele_deg', 'azi_deg', 'radius', 'mask_fraction', 'warped_path']
PARAMS_COLS = ['idx', 'source_stem', 'ele_deg', 'azi_deg', 'radius', 'mean_depth', 'mask_fraction',
               'seconds_per_view', 'orig_w', 'orig_h', 'torch_seed', 'out_file', 'warped_file', 'mask_file']


def sorted_split_files(dataset, side):
    if dataset == 'Pitts30k':
        # sixth dataset, query side only (decision 2026-11-19); images live outside the repo (configs/datasets.yaml).
        # Pool = queries THAT HAVE AT LEAST ONE POSITIVE (database image within 25 m UTM), sorted by file name.
        if side != 'query':
            raise ValueError('Pitts30k is query side only')
        sys.path.insert(0, REPO)
        from nvsvpr.datasets import pitts30k
        return pitts30k.queries_with_positive()
    d = join(REPO, 'images', SPLITS[dataset][0 if side == 'ref' else 1])
    files = sorted(glob(join(d, '*.jpg')))
    if not files:
        raise FileNotFoundError(d)
    stems = [splitext(basename(f))[0] for f in files]
    if all(s.isdigit() for s in stems):          # Corridor / ESSEX3IN1: numeric stems, sort numerically like the loaders
        files = sorted(files, key=lambda f: int(splitext(basename(f))[0]))
    return files


def select(dataset, side, seed, n):
    files = sorted_split_files(dataset, side)
    rng = random.Random(f"{seed}-{dataset}-{side}")
    order = list(files)
    rng.shuffle(order)
    sel_dir = join(REPO, 'manifests', 'selections')
    os.makedirs(sel_dir, exist_ok=True)
    sel_path = join(sel_dir, f'{dataset}_{side}_seed{seed}.txt')
    content = '\n'.join(os.path.relpath(f, REPO) for f in order) + '\n'
    if os.path.exists(sel_path):
        if open(sel_path).read() != content:
            raise RuntimeError(f'{sel_path} exists but differs from the current shuffle; refusing to overwrite')
    else:
        with open(sel_path, 'w') as f:
            f.write(content)
    return order[:n], sel_path


def pose_for(seed, dataset, side, magnitude, stem):
    rng = random.Random(f"{seed}-{dataset}-{side}-{magnitude}-{stem}")
    return rng.choice(ELE[magnitude]), rng.choice(R[magnitude])


def torch_seed_for(seed, dataset, side, magnitude, stem):
    h = hashlib.sha256(f"{seed}-{dataset}-{side}-{magnitude}-{stem}".encode()).hexdigest()
    return int(h, 16) % (2 ** 31)


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, cols, rows):
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=sorted(SPLITS) + ['Pitts30k'])
    ap.add_argument('--side', required=True, choices=['query', 'ref'])
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--magnitude', required=True, choices=['zero', 'low', 'mid', 'high'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', default='Generatedviews', help='output root (relative to repo root unless absolute)')
    ap.add_argument('--limit', type=int, default=None, help='generate only the first LIMIT selected images (smoke test)')
    args = ap.parse_args()

    out_root = args.out if os.path.isabs(args.out) else join(REPO, args.out)
    out_dir = join(out_root, f'seed{args.seed}', f'{args.dataset}_{args.side}_{args.n}_{args.magnitude}')
    os.makedirs(out_dir, exist_ok=True)
    selected, sel_path = select(args.dataset, args.side, args.seed, args.n)
    todo = selected[:args.limit] if args.limit else selected
    print(f'[runner] {args.dataset} {args.side} n={args.n} {args.magnitude} seed={args.seed} -> {out_dir}')
    print(f'[runner] selection file: {sel_path}; generating {len(todo)} of {len(selected)} selected', flush=True)

    params_path = join(out_dir, 'genwarp_params_log.csv')
    params = {r['out_file']: r for r in read_csv(params_path)}

    # Resume: which images still need work
    plan = []
    for idx, src in enumerate(todo, start=1):
        stem = splitext(basename(src))[0]
        ele, rad = pose_for(args.seed, args.dataset, args.side, args.magnitude, stem)
        base = f'{idx:03d}_{stem}_ele{ele}_r{rad:.2f}'
        names = (base + '.jpg', base + '_warped.png', base + '_mask.png')
        done = all(os.path.exists(join(out_dir, nm)) for nm in names) and names[0] in params
        plan.append((idx, src, stem, ele, rad, names, done))
    n_todo = sum(not p[-1] for p in plan)
    print(f'[runner] {len(plan) - n_todo} already done, {n_todo} to generate', flush=True)

    if n_todo:
        import numpy as np
        import torch
        import torch.nn.functional as F
        from PIL import Image
        from torchvision.transforms.functional import to_tensor, to_pil_image
        from genwarp import GenWarp
        from genwarp.ops import camera_lookat, get_projection_matrix, sph2cart, focal_length_to_fov

        assert torch.cuda.is_available(), 'CUDA required'
        device = 'cuda'
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True

        print('[runner] loading ZoeDepth...', flush=True)
        zoedepth = torch.hub.load(join(GENWARP_ROOT, 'extern/ZoeDepth'), 'ZoeD_N', source='local',
                                  pretrained=True, trust_repo=True).to(device)
        print('[runner] loading GenWarp...', flush=True)
        genwarp_nvs = GenWarp(cfg=dict(pretrained_model_path=join(GENWARP_ROOT, 'checkpoints'),
                                       checkpoint_name='multi1', half_precision_weights=True))
        print(f'[runner] GenWarp cfg: steps={genwarp_nvs.cfg.num_inference_steps} guidance={genwarp_nvs.cfg.guidance_scale} '
              f'internal={genwarp_nvs.cfg.height}x{genwarp_nvs.cfg.width} fp16={genwarp_nvs.cfg.half_precision_weights}', flush=True)

        azi = torch.tensor(np.deg2rad(AZI_DEG), device=device)
        z_up = torch.tensor([[0., 0., 1.]], device=device)
        src_view_mtx = camera_lookat(torch.tensor([[0., 0., 0.]], device=device),
                                     torch.tensor([[-1., 0., 0.]], device=device), z_up)
        fovy = torch.ones(1, device=device) * focal_length_to_fov(FOCAL_MM, 24.0)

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

        printed_keys = False
        for idx, src, stem, ele_deg, rad, names, done in plan:
            if done:
                continue
            out_jpg, out_warp, out_mask = (join(out_dir, nm) for nm in names)
            t0 = time.time()
            try:
                pil = Image.open(src).convert('RGB')
                orig_w, orig_h = pil.size
                pil_proc, pad = pad_to_multiple(pil)
                src_image = to_tensor(pil_proc)[None].to(device)
                with torch.no_grad():
                    src_depth = zoedepth.infer(src_image)
                if isinstance(src_depth, np.ndarray):
                    src_depth = torch.from_numpy(src_depth)
                src_depth = src_depth.to(device)
                aspect = pil_proc.size[0] / pil_proc.size[1]
                proj = get_projection_matrix(fovy=fovy, aspect_wh=aspect, near=NEAR, far=FAR).to(device)
                src_image, src_depth = src_image.half(), src_depth.half()
                mean_depth = src_depth.mean(dim=(2, 3)).squeeze(1)          # (B,) metres
                ele = torch.tensor(np.deg2rad(ele_deg), device=device)
                eye = sph2cart(azi, ele, mean_depth + rad).float()
                at = F.pad(-mean_depth[:, None], (0, 2), mode='constant', value=0)
                tar_view_mtx = camera_lookat(eye + at, at, z_up)
                rel_view_mtx = (tar_view_mtx @ torch.linalg.inv(src_view_mtx.float())).to(src_image)

                tseed = torch_seed_for(args.seed, args.dataset, args.side, args.magnitude, stem)
                torch.manual_seed(tseed)
                torch.cuda.manual_seed_all(tseed)
                with torch.no_grad():
                    renders = genwarp_nvs(src_image=src_image, src_depth=src_depth, rel_view_mtx=rel_view_mtx,
                                          src_proj_mtx=proj.to(src_image), tar_proj_mtx=proj.to(src_image))
                if not printed_keys:
                    print('[runner] GenWarp render dict keys:', list(renders.keys()),
                          {k: tuple(v.shape) for k, v in renders.items() if hasattr(v, 'shape')}, flush=True)
                    printed_keys = True

                synth = to_pil_image(renders['synthesized'][0].float().clamp(0, 1).cpu())
                synth = unpad(synth, pad)
                if synth.size != (orig_w, orig_h):
                    synth = synth.resize((orig_w, orig_h), Image.BICUBIC)
                synth.save(out_jpg, quality=95)

                mask = renders['mask'][0].float()                                   # (1,512,512), 1 = has correspondence
                mask_fraction = float((1.0 - mask).mean().item())                  # fraction of target pixels with no source pixel
                warped = to_pil_image(renders['warped'][0].float().clamp(0, 1).cpu())
                warped = warped.resize(pil_proc.size, Image.BILINEAR)
                warped = unpad(warped, pad)
                warped.save(out_warp)
                mask_pil = to_pil_image((mask.cpu() * 255).to(torch.uint8))
                mask_pil = mask_pil.resize(pil_proc.size, Image.NEAREST)
                mask_pil = unpad(mask_pil, pad)
                mask_pil.save(out_mask)

                dt = time.time() - t0
                params[names[0]] = dict(idx=idx, source_stem=stem, ele_deg=ele_deg, azi_deg=AZI_DEG, radius=f'{rad:.2f}',
                                        mean_depth=f'{float(mean_depth.item()):.4f}', mask_fraction=f'{mask_fraction:.4f}',
                                        seconds_per_view=f'{dt:.2f}', orig_w=orig_w, orig_h=orig_h, torch_seed=tseed,
                                        out_file=names[0], warped_file=names[1], mask_file=names[2])
                write_csv(params_path, PARAMS_COLS, sorted(params.values(), key=lambda r: int(r['idx'])))
                print(f'  [{idx:03d}] {stem} ele={ele_deg} r={rad:.2f} mean_depth={float(mean_depth.item()):.3f} '
                      f'mask_fraction={mask_fraction:.4f} {dt:.2f}s', flush=True)
            except BaseException as e:
                print(f'  [{idx:03d}] FAILED {src}: {e!r}', flush=True)
                traceback.print_exc()
            finally:
                for v in ('pil', 'pil_proc', 'src_image', 'src_depth', 'renders', 'synth', 'warped', 'mask', 'mask_pil'):
                    if v in locals():
                        del locals()[v]
                torch.cuda.empty_cache()

    # Manifest: rewrite this folder's rows (dedup by path) under an exclusive file lock, because
    # several array tasks finish runs concurrently (an unlocked read-modify-write lost rows on
    # 2026-11-07). genwarp_script/rebuild_manifest.py regenerates the manifest from all params logs.
    import fcntl
    rows = read_csv(params_path)
    man_path = join(REPO, 'manifests', 'generated.csv')
    rel_dir = os.path.relpath(out_dir, REPO)
    new = [dict(dataset=args.dataset, side=args.side, N=args.n, magnitude=args.magnitude, generator='genwarp',
                synth_seed=args.seed, sel_seed=args.seed, path=join(rel_dir, r['out_file']), source_stem=r['source_stem'],
                ele_deg=r['ele_deg'], azi_deg=r['azi_deg'], radius=r['radius'], mask_fraction=r['mask_fraction'],
                warped_path=join(rel_dir, r['warped_file'])) for r in rows]
    # Best effort only: the in-place update keeps the genwarp rows of other folders (warp_only / homography rows of
    # this folder are dropped and restored by rebuild_manifest.py); a manifest corrupted by a concurrent writer
    # (rows with a missing path, 2026-11-08) must not fail the generation run.
    n_man = -1
    try:
        with open(man_path + '.lock', 'w') as lockf:
            fcntl.flock(lockf, fcntl.LOCK_EX)
            existing = read_csv(man_path) if os.path.exists(man_path) else []
            keep = [r for r in existing if r.get('path') and not r['path'].startswith(rel_dir + os.sep)]
            write_csv(man_path, MANIFEST_COLS, keep + new)
            fcntl.flock(lockf, fcntl.LOCK_UN)
        n_man = len(keep) + len(new)
    except Exception as e:  # noqa: BLE001
        print(f'[runner] WARNING manifest update failed ({e!r}); run genwarp_script/rebuild_manifest.py', flush=True)
    n_fail = len(todo) - len(rows)
    print(f'[runner] DONE {rel_dir}: {len(rows)} images in params log, {n_fail} missing; manifest rows now {n_man} '
          f'(run rebuild_manifest.py after the batch)', flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
