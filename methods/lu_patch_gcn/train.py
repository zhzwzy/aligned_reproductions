"""Lu et al. (IEEE JBHI 2022) patch-GCN — reproduction entry.

Landmark Localization for Cephalometric Analysis Using Multiscale Image
Patch-Based Graph Convolutional Networks.

IMPORTANT — this method is NOT data-aligned to the 800x640 pipeline. Its very
identity is sampling 64x64 patches from a full-resolution Gaussian pyramid; an
800x640 resize would destroy the multiscale-patch mechanism. It therefore keeps
its own full-resolution data pipeline (methods/lu_patch_gcn/data.py). Metrics
stay comparable because error is computed in original-pixel millimetres with the
same common/metrics.py used by every other method. See this folder's README.

    python -m methods.lu_patch_gcn.train --config configs/lu_patch_gcn.json \
        --run-dir results/lu_patch_gcn/seed0 --seed 0
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import torch
import torch.optim as optim

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # local modules

from common.config import Config          # noqa: E402
from common import io_utils               # noqa: E402
from common import metrics as M           # noqa: E402
import data as gcn_data                   # noqa: E402
from pyramid import build_pyramid         # noqa: E402
from model import load_model              # noqa: E402

NOTES = [
    "Paper: Lu et al., Landmark Localization for Cephalometric Analysis Using "
    "Multiscale Image Patch-Based Graph Convolutional Networks, IEEE JBHI 2022.",
    "Single-stage: the 'coarse-to-fine' is the iterative refinement loop, NOT a "
    "separate fine network.",
    "NOT data-aligned to 800x640: uses full-resolution Gaussian-pyramid 64x64 "
    "patches (the method's core mechanism), so the shared resize/aug pipeline "
    "cannot be applied without destroying the method. Metrics are still computed "
    "in original-pixel mm with the shared common/metrics.py, so numbers remain "
    "directly comparable.",
    "Deep supervision with L1 at every iteration (10 train / 3 test), detach "
    "between iterations; Adam 1e-4, batch 2, StepLR 30/0.5, 100 epochs; final-"
    "epoch model reported (no test-set peeking).",
]


def l1_loss(pred, gt):
    return (pred - gt).abs().mean()


def _init_positions(mean, var, batch, train):
    L = mean.shape[0]
    base = mean.unsqueeze(0).expand(batch, L, 2)
    if not train:
        return base.clone()
    std = var.clamp_min(0).sqrt().unsqueeze(0)
    return base + torch.randn(batch, L, 2, device=mean.device) * std


@torch.no_grad()
def evaluate(model, loader, init_mean, init_var, device, cfg):
    model.eval()
    acc = M.ErrorAccumulator(Config.PIXEL_TO_MM)
    test_iters = cfg.get("test_iterations", 3)
    levels = cfg.get("levels", 6)
    for img, ty, name, gt_x, gt_y, rw, rh in loader:
        inputs = img.to(device)
        pyr = build_pyramid(inputs, levels)
        guess = _init_positions(init_mean, init_var, inputs.shape[0], train=False)
        for _ in range(test_iters):
            guess = (guess + model(pyr, guess, train=False)).detach()
        coords_px = gcn_data.ty_to_px(guess.cpu().numpy())
        for b in range(inputs.shape[0]):
            acc.add(name[b], coords_px[b], gt_x[b].numpy(), gt_y[b].numpy(),
                    float(rw[b]), float(rh[b]))
    return acc.summary(), acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    os.makedirs(os.path.join(args.run_dir, "model"), exist_ok=True)
    cfg = io_utils.load_json_config(args.config)
    io_utils.set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    epochs = args.epochs or cfg.get("epochs", 100)
    levels = cfg.get("levels", 6)
    train_iters = cfg.get("train_iterations", 10)

    train_loader = gcn_data.make_loader(Config, Config.train_csv, cfg, train=True)
    train_stats_loader = gcn_data.make_loader(Config, Config.train_csv, cfg, train=False)
    test1_loader = gcn_data.make_loader(Config, Config.test1_csv, cfg, train=False)
    test2_loader = gcn_data.make_loader(Config, Config.test2_csv, cfg, train=False)

    init_mean, init_var = gcn_data.compute_init_stats(train_stats_loader,
                                                      Config.landmarkNum, device)
    np.save(os.path.join(args.run_dir, "init_stats.npy"),
            {"mean": init_mean.cpu().numpy(), "var": init_var.cpu().numpy()})

    model = load_model(levels=levels, num_landmarks=Config.landmarkNum,
                       patch_size=cfg.get("patch_size", 64), device=device,
                       pretrained=True, aug_rot_deg=cfg.get("aug_rot_deg", 15.0),
                       aug_scale=tuple(cfg.get("aug_scale", (0.95, 1.05))))
    opt = optim.Adam(model.parameters(), lr=cfg.get("learning_rate", 1e-4))
    sched = optim.lr_scheduler.StepLR(opt, step_size=cfg.get("decay_step", 30),
                                      gamma=cfg.get("decay_gamma", 0.5))

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running, nb = 0.0, 0
        for img, ty, name, gt_x, gt_y, rw, rh in train_loader:
            inputs = img.to(device)
            labels = ty.to(device).float()
            pyr = build_pyramid(inputs, levels)
            guess = _init_positions(init_mean, init_var, inputs.shape[0], train=True)
            opt.zero_grad()
            iter_loss_sum = 0.0
            for _ in range(train_iters):
                guess = guess + model(pyr, guess, train=True)
                step_loss = l1_loss(guess, labels) / float(train_iters)
                step_loss.backward()
                iter_loss_sum += float(step_loss.item())
                guess = guess.detach()
            opt.step()
            running += iter_loss_sum
            nb += 1
        sched.step()

        s1, _ = evaluate(model, test1_loader, init_mean, init_var, device, cfg)
        history.append({"epoch": epoch, "train_loss": running / max(nb, 1), "test1": s1})
        io_utils.save_json(os.path.join(args.run_dir, "metrics.json"),
                           {"args": vars(args), "config": cfg, "history": history})
        print(f"[lu_patch_gcn] epoch {epoch:3d}/{epochs} loss {running/max(nb,1):.5f} "
              f"| test1 MRE {s1['mre']:.3f} | {time.time()-t0:.1f}s", flush=True)

    torch.save(model.state_dict(), os.path.join(args.run_dir, "model", "final.pth"))
    s1, acc1 = evaluate(model, test1_loader, init_mean, init_var, device, cfg)
    s2, acc2 = evaluate(model, test2_loader, init_mean, init_var, device, cfg)
    io_utils.write_per_image_csv(os.path.join(args.run_dir, "per_image_errors_test1.csv"),
                                 acc1.per_image_rows())
    io_utils.write_per_image_csv(os.path.join(args.run_dir, "per_image_errors_test2.csv"),
                                 acc2.per_image_rows())
    cfg_frozen = dict(cfg)
    cfg_frozen.update({"_seed": args.seed, "_epochs": epochs,
                       "_best_mre": s1["mre"], "_config": Config.snapshot()})
    io_utils.save_json(os.path.join(args.run_dir, "config_snapshot.json"), cfg_frozen)
    final = io_utils.build_final_metrics("lu_patch_gcn", args.seed, s1["mre"], s1, s2, NOTES)
    io_utils.save_json(os.path.join(args.run_dir, "final_metrics.json"), final)
    print(f"[lu_patch_gcn] DONE test1 MRE {s1['mre']:.3f} test2 MRE {s2['mre']:.3f}", flush=True)


if __name__ == "__main__":
    main()
