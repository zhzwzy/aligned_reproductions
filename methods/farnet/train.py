"""FARNet (Ao & Wu, J. Digital Imaging 2023) — aligned reproduction entry.

Feature Aggregation and Refinement Network for 2D Anatomical Landmark Detection.
Backbone (DenseNet-121) + dual-scale heatmap head + Exponential-Weighted-Center
MSE loss follow the paper. DATA preprocessing/augmentation is the UNIFIED
pipeline (common/dataset.py).

    python -m methods.farnet.train --config configs/farnet.json \
        --run-dir results/farnet/seed0 --seed 0
"""

import os
import sys
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import Config          # noqa: E402
from common import io_utils, engine       # noqa: E402
from common.dataset import make_loader    # noqa: E402
from model import Farnet                  # noqa: E402

NOTES = [
    "Paper: Ao & Wu, Feature Aggregation and Refinement Network for 2D Anatomical "
    "Landmark Detection (FARNet), J. Digital Imaging 2023.",
    "Backbone DenseNet-121 + dual-scale heatmap head + exponential-weighted-center "
    "MSE loss per paper.",
    "DATA ALIGNED to the proposed method: resize 800x640, ImageNet norm, unified "
    "geometric + photometric aug (brightness/contrast in [0.9,1.1]). The paper used "
    "800x640 with NO augmentation; here augmentation is enabled to match the "
    "proposed method's pipeline, per the revision.",
]


class FARNetAdapter:
    def make_loaders(self, cfg, mcfg):
        self._mcfg = mcfg
        nw = int(mcfg.get("num_workers", 0))
        bs = int(mcfg.get("batch_size", 1))
        tr = make_loader(cfg, cfg.train_csv, train=True, target="heatmap",
                         batch_size=bs, num_workers=nw, normalize=True)
        t1 = make_loader(cfg, cfg.test1_csv, train=False, target="heatmap",
                         batch_size=1, num_workers=nw, normalize=True)
        t2 = make_loader(cfg, cfg.test2_csv, train=False, target="heatmap",
                         batch_size=1, num_workers=nw, normalize=True)
        self._W, self._H = cfg.resize_w, cfg.resize_h
        return tr, t1, t2

    def build_model(self, cfg, device):
        return Farnet(num_kp=cfg.landmarkNum)

    def build_optimizer(self, model, mcfg):
        opt = optim.Adam(model.parameters(), lr=mcfg.get("lr", 1e-4))
        if "milestones" in mcfg:
            sched = optim.lr_scheduler.MultiStepLR(
                opt, milestones=mcfg["milestones"], gamma=mcfg.get("lr_gamma", 0.1))
        else:
            sched = None
        self._mse = nn.MSELoss(reduction="none")
        self._base = mcfg.get("base_number", 40.0)
        return opt, sched

    def train_step(self, model, batch, device, mcfg):
        img, hm, hm_r = batch[0].to(device), batch[1].to(device), batch[2].to(device)
        out, out_r = model(img)
        l_hp = torch.mean(self._mse(out, hm) * torch.pow(self._base, hm))
        l_rf = torch.mean(self._mse(out_r, hm_r) * torch.pow(self._base, hm_r))
        return l_hp + l_rf

    @torch.no_grad()
    def predict_px(self, model, batch, device, mcfg):
        img = batch[0].to(device)
        name = batch[3]
        gt_x, gt_y = batch[6], batch[7]
        rw, rh = batch[8], batch[9]
        hp, _ = model(img)                                   # (B,N,H,W)
        B, N, H, W = hp.shape
        flat = hp.view(B, N, -1).argmax(dim=2).cpu().numpy()
        coords = np.zeros((B, N, 2), np.float32)
        coords[..., 0] = flat % W                            # col -> x
        coords[..., 1] = flat // W                           # row -> y
        return (coords, rw.numpy(), rh.numpy(),
                gt_x.numpy(), gt_y.numpy(), list(name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    mcfg = io_utils.load_json_config(args.config)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    epochs = args.epochs or mcfg.get("epochs", 300)
    engine.run_training(FARNetAdapter(), "farnet", mcfg, Config, args.run_dir,
                        args.seed, epochs, device, NOTES)


if __name__ == "__main__":
    main()
