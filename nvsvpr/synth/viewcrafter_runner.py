#!/usr/bin/env python
"""
viewcrafter_runner.py — ViewCrafter (Yu et al., TPAMI 2025) novel views with the GenWarp protocol
(same CLI, selection order, per-source pose rng, naming and params log as genwarp_script/genwarp_runner.py).

Usage (viewcrafter environment, GPU, run from the repo root):
  python nvsvpr/synth/viewcrafter_runner.py --dataset GardensPoint --side query --n 50 --magnitude mid --seed 1 \
         --out Generatedviews_viewcrafter [--limit 3] [--steps 50] [--precision fp16|fp32] [--force-pose ELE R]

Pose mapping (ViewCrafter 'single_view_target'; its camera orbits the DUSt3R point corresponding to the centre pixel
at radius D_centre = DUSt3R depth of that pixel, see extern/ViewCrafter/docs/render_help.md):
  d_theta = -ele   (ViewCrafter: negative d_theta moves the camera UP; our ele > 0 is up)
  d_phi   = 0      (azimuth 0, as GenWarp)
  d_r     = r / D_zoe      (option 2, decided 2026-11-08: the same RELATIVE radial displacement as GenWarp, whose
                            camera sits at D_zoe + r from the look-at point; D_zoe = ZoeDepth mean depth of the source,
                            read from the GenWarp params log of the same dataset/side/magnitude/seed. DUSt3R's centre
                            depth D_centre is in arbitrary units and is logged next to d_r for reference.)
  --elevation 0 (the input camera is treated as level). zero condition = (0, 0, 0).
ele and r come from the same rng as GenWarp (genwarp_runner.pose_for), so a source gets the same (ele, r) under
both generators; the selection order is manifests/selections/<dataset>_<side>_seed<seed>.txt (first n).

Frame selection: generate_traj_specified builds the camera path with np.linspace(0, target, video_length), so frame 0
is the source pose (ViewCrafter replaces its rendering by the input image) and frame video_length-1 = 24 is EXACTLY
the target pose. We save frame 24. ViewCrafter works at 576x1024 on a 16:9 centre crop of its input, so the SOURCE is
first letterbox-padded to exactly 16:9 with edge replication (no black), ViewCrafter runs on the padded image, and the
output frame is resized to the padded size and the padding cropped away: the saved view has the source's exact size
and no synthetic borders (pad offsets are logged as pad_box = l t r b). The full 25-frame diffusion video (and the
point-cloud render video) are kept in --scratch/seed<seed>/<folder>/<base>_{diffusion,render}.mp4.

Outputs per image in <out>/seed<seed>/<dataset>_<side>_<n>_<magnitude>/:
  <idx:03d>_<stem>_ele<deg>_r<r>.jpg   and  viewcrafter_params_log.csv (idx, source_stem, ele_deg, azi_deg, radius,
  d_theta, d_phi, d_r, D_zoe, D_centre, seconds_per_view, peak_vram_gb, precision, steps, orig_w, orig_h, pad_box,
  frame_index, torch_seed, out_file, video_file). Resume-safe. The manifest is NOT updated in place: run
  genwarp_script/rebuild_manifest.py afterwards (generator = viewcrafter).
"""
import argparse
import contextlib
import csv
import os
import sys
import time
import traceback
from os.path import basename, join, splitext

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, join(REPO, 'genwarp_script'))
from genwarp_runner import ELE, R, AZI_DEG, SPLITS, select, pose_for, torch_seed_for, read_csv, write_csv  # noqa: E402

VC_ROOT = join(REPO, 'extern', 'ViewCrafter')
WEIGHTS = join(REPO, 'weights')
PARAMS_COLS = ['idx', 'source_stem', 'ele_deg', 'azi_deg', 'radius', 'd_theta', 'd_phi', 'd_r', 'D_zoe', 'D_centre', 'seconds_per_view',
               'peak_vram_gb', 'precision', 'steps', 'orig_w', 'orig_h', 'pad_box', 'frame_index', 'torch_seed', 'out_file', 'video_file']


def pad_to_16_9(pil):
    """Letterbox-pad a PIL image to exactly 16:9 by edge replication. Returns (padded PIL, (l, t, r, b))."""
    import numpy as np
    from PIL import Image
    w, h = pil.size
    if h * 16 > w * 9:                 # taller than 16:9: widen
        W2, H2 = int(round(h * 16 / 9)), h
    else:                              # wider than 16:9 (or exact): heighten
        W2, H2 = w, int(round(w * 9 / 16))
    l, t = (W2 - w) // 2, (H2 - h) // 2
    r, b = W2 - w - l, H2 - h - t
    if (l, t, r, b) == (0, 0, 0, 0):
        return pil, (0, 0, 0, 0)
    a = np.pad(np.asarray(pil), ((t, b), (l, r), (0, 0)), mode='edge')
    return Image.fromarray(a), (l, t, r, b)


def zoe_mean_depths(dataset, side, magnitude, seed):
    """source_stem -> ZoeDepth mean depth [m] from the GenWarp params log of the same dataset/side/magnitude/seed (n = 100)."""
    if dataset == 'Pitts30k':   # ZoeDepth mean depth precomputed with the runner's own code (scripts/22_pitts_zoe.py), so
        p = join(REPO, 'manifests', f'pitts_zoe_depth_seed{seed}.csv')   # ViewCrafter does not wait for the GenWarp tasks
        return {r['source_stem']: float(r['mean_depth']) for r in read_csv(p)}
    p = join(REPO, 'Generatedviews', f'seed{seed}', f'{dataset}_{side}_100_{magnitude}', 'genwarp_params_log.csv')
    if not os.path.exists(p):
        raise FileNotFoundError(f'GenWarp params log needed for D_zoe: {p}')
    return {r['source_stem']: float(r['mean_depth']) for r in read_csv(p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=sorted(SPLITS) + ['Pitts30k'])
    ap.add_argument('--start', type=int, default=None, help='with --stop: generate only selection positions start < idx <= stop; params go to a part file (merge afterwards)')
    ap.add_argument('--stop', type=int, default=None)
    ap.add_argument('--side', required=True, choices=['query', 'ref'])
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--magnitude', required=True, choices=['zero', 'low', 'mid', 'high'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', default='Generatedviews_viewcrafter')
    ap.add_argument('--scratch', default=os.path.expanduser('~/viewcrafter_videos'), help='where the 25-frame videos go')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--steps', type=int, default=50, help='DDIM steps (ViewCrafter default 50)')
    ap.add_argument('--precision', default='fp16', choices=['fp16', 'fp32'], help='fp16 = ViewCrafter\'s torch.cuda.amp.autocast; fp32 disables it')
    ap.add_argument('--force-pose', nargs=2, type=float, default=None, metavar=('ELE', 'R'), help='override the rng pose (verification only)')
    args = ap.parse_args()

    out_root = args.out if os.path.isabs(args.out) else join(REPO, args.out)
    folder = f'{args.dataset}_{args.side}_{args.n}_{args.magnitude}'
    out_dir = join(out_root, f'seed{args.seed}', folder); os.makedirs(out_dir, exist_ok=True)
    part = args.start is not None and args.stop is not None
    scratch = join(args.scratch, f'seed{args.seed}', folder + (f'/part{args.start}' if part else '')); os.makedirs(scratch, exist_ok=True)
    selected, sel_path = select(args.dataset, args.side, args.seed, args.n)
    todo = selected[:args.limit] if args.limit else selected
    print(f'[vc-runner] {args.dataset} {args.side} n={args.n} {args.magnitude} seed={args.seed} -> {out_dir} (videos: {scratch})')
    print(f'[vc-runner] selection file: {sel_path}; generating {len(todo)} of {len(selected)} selected; steps={args.steps} precision={args.precision}', flush=True)

    params_path = join(out_dir, f'viewcrafter_params_log.part{args.start}.csv' if part else 'viewcrafter_params_log.csv')
    params = {r['out_file']: r for r in read_csv(params_path)}
    plan = []
    for idx, src in enumerate(todo, start=1):
        stem = splitext(basename(src))[0]
        ele, rad = pose_for(args.seed, args.dataset, args.side, args.magnitude, stem)
        if args.force_pose:
            ele, rad = int(args.force_pose[0]), float(args.force_pose[1])
        name = f'{idx:03d}_{stem}_ele{ele}_r{rad:.2f}.jpg'
        plan.append((idx, src, stem, ele, rad, name, os.path.exists(join(out_dir, name)) and name in params))
    if part:
        plan = [p for p in plan if args.start < p[0] <= args.stop]
    n_todo = sum(not p[-1] for p in plan)
    print(f'[vc-runner] {len(plan) - n_todo} already done, {n_todo} to generate', flush=True)
    if not n_todo:
        return

    import numpy as np
    import torch
    from PIL import Image
    os.chdir(VC_ROOT)                                   # ViewCrafter uses relative paths (./extern/dust3r, configs/)
    sys.path.insert(0, VC_ROOT)
    from configs.infer_config import get_parser         # noqa: E402
    import viewcrafter as vcmod                         # noqa: E402
    from pytorch_lightning import seed_everything       # noqa: E402
    if args.precision == 'fp32':
        vcmod.torch.cuda.amp.autocast = lambda *a, **k: contextlib.nullcontext()
    opts = get_parser().parse_args(['--mode', 'single_view_target', '--elevation', '0', '--center_scale', '1.',
                                    '--ckpt_path', join(WEIGHTS, 'ViewCrafter_25_model.ckpt'),
                                    '--model_path', join(WEIGHTS, 'DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth'),
                                    '--config', join(VC_ROOT, 'configs', 'inference_pvd_1024.yaml'),
                                    '--ddim_steps', str(args.steps), '--video_length', '25', '--height', '576', '--width', '1024',
                                    '--device', 'cuda:0', '--out_dir', scratch])
    opts.save_dir = scratch
    t0 = time.time()
    pvd = vcmod.ViewCrafter(opts, gradio=True)          # loads DUSt3R + the diffusion model only
    print(f'[vc-runner] models loaded in {time.time() - t0:.0f}s', flush=True)
    D_zoe_of = zoe_mean_depths(args.dataset, args.side, args.magnitude, args.seed)

    for idx, src, stem, ele, rad, name, done in plan:
        if done:
            continue
        out_jpg = join(out_dir, name); base = name[:-4]
        t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        try:
            pil = Image.open(src).convert('RGB'); orig_w, orig_h = pil.size
            padded, pad = pad_to_16_9(pil)
            padded_path = join(scratch, base + '_padded_input.png'); padded.save(padded_path)
            pvd.images, pvd.img_ori = pvd.load_initial_images(image_dir=padded_path)
            pvd.run_dust3r(input_images=pvd.images)
            shape = pvd.images[0]['true_shape']; H, W = int(shape[0][0]), int(shape[0][1])
            D_centre = float(pvd.scene.get_depthmaps()[-1][H // 2, W // 2].item())
            D_zoe = D_zoe_of[stem]
            d_theta, d_phi, d_r = -float(ele), 0.0, (rad / D_zoe if rad else 0.0)
            opts.d_theta, opts.d_phi, opts.d_r, opts.d_x, opts.d_y = [d_theta], [d_phi], [d_r], [0.0], [0.0]
            opts.elevation = 0.0
            tseed = torch_seed_for(args.seed, args.dataset, args.side, args.magnitude, stem)
            seed_everything(tseed)
            res = pvd.nvs_single_view()                  # (25, 576, 1024, 3) in [-1, 1]
            frame = res[-1]                              # frame 24 = target pose (linspace end)
            fr = ((frame.float().clamp(-1, 1) + 1) / 2 * 255).round().to(torch.uint8).cpu().numpy()
            bad = bool(np.isnan(frame.float().cpu().numpy()).any()) or fr.mean() < 2.0
            if bad:
                raise RuntimeError(f'degenerate output frame (NaN or black; mean {fr.mean():.2f}) — try --precision fp32')
            view = Image.fromarray(fr).resize(padded.size, Image.BICUBIC)
            l_, t_, r_, b_ = pad
            view = view.crop((l_, t_, padded.size[0] - r_, padded.size[1] - b_))
            assert view.size == (orig_w, orig_h), (view.size, (orig_w, orig_h))
            view.save(out_jpg, quality=95)
            os.remove(padded_path)
            for src_name, dst_name in (('diffusion0.mp4', base + '_diffusion.mp4'), ('render0.mp4', base + '_render.mp4')):
                if os.path.exists(join(scratch, src_name)):
                    os.replace(join(scratch, src_name), join(scratch, dst_name))
            for junk in ('pcd0.ply',):
                if os.path.exists(join(scratch, junk)):
                    os.remove(join(scratch, junk))
            dt = time.time() - t0; vram = torch.cuda.max_memory_allocated() / 1e9
            params[name] = dict(idx=idx, source_stem=stem, ele_deg=ele, azi_deg=AZI_DEG, radius=f'{rad:.2f}', d_theta=f'{d_theta:.1f}',
                                d_phi=f'{d_phi:.1f}', d_r=f'{d_r:.4f}', D_zoe=f'{D_zoe:.4f}', D_centre=f'{D_centre:.4f}', seconds_per_view=f'{dt:.1f}',
                                peak_vram_gb=f'{vram:.2f}', precision=args.precision, steps=args.steps, orig_w=orig_w, orig_h=orig_h,
                                pad_box=' '.join(map(str, pad)), frame_index=24, torch_seed=tseed, out_file=name, video_file=base + '_diffusion.mp4')
            write_csv(params_path, PARAMS_COLS, sorted(params.values(), key=lambda r: int(r['idx'])))
            print(f'  [{idx:03d}] {stem} ele={ele} r={rad:.2f} -> d_theta={d_theta:.0f} d_r={d_r:.4f} (D_zoe {D_zoe:.3f} m, D_centre {D_centre:.3f}) pad={pad} '
                  f'{dt:.0f}s peak {vram:.1f} GB frame mean {fr.mean():.1f}', flush=True)
        except BaseException as e:
            print(f'  [{idx:03d}] FAILED {src}: {e!r}', flush=True); traceback.print_exc()
        finally:
            torch.cuda.empty_cache()
    n_fail = sum(1 for p in plan if p[5] not in params) if part else len(plan) - len(read_csv(params_path)) if not args.limit else sum(1 for p in plan if p[5] not in params)
    print(f'[vc-runner] DONE {folder}: {len(params)} in params log, {n_fail} missing (run genwarp_script/rebuild_manifest.py)', flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
