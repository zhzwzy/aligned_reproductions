"""Anatomic (Chen et al., MICCAI 2019) — aligned reproduction entry.

Cephalometric Landmark Detection by Attentive Feature Pyramid Fusion and
Regression-Voting. Backbone (VGG19-BN) + attentive feature pyramid fusion +
binary-disk heatmap / offset regression-voting follow the paper. DATA
preprocessing/augmentation is the UNIFIED pipeline (common/dataset.py).

Note: the official method uses a RAW-scale image (no ImageNet normalization); we
keep that (normalize=False) while still applying the unified resize + geometric
+ photometric augmentation, so the data pipeline matches the proposed method.

    python -m methods.anatomic.train --config configs/anatomic.json \
        --run-dir results/anatomic/seed0 --seed 0
"""

import os
import sys
import argparse

import numpy as np
import torch
import torch.optim as optim

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import Config          # noqa: E402
from common import io_utils, engine       # noqa: E402
from common.dataset import make_loader    # noqa: E402
from model import fusionVGG19             # noqa: E402
from loss import AnatomicLoss             # noqa: E402
from decode import regression_voting      # noqa: E402

NOTES = [
    "Paper: Chen et al., Cephalometric Landmark Detection by Attentive Feature "
    "Pyramid Fusion and Regression-Voting, MICCAI 2019.",
    "Backbone VGG19-BN + attentive feature pyramid fusion + binary-disk heatmap / "
    "offset regression-voting (R1=R2=41) per paper.",
    "DATA ALIGNED to the proposed method: resize 800x640 + unified geometric + "
    "photometric aug (brightness/contrast in [0.9,1.1]); raw-scale image kept "
    "(no ImageNet norm) as in the official method. The paper used 800x640 with "
    "resize-only (no augmentation); augmentation is enabled here per the revision.",
]


class AnatomicAdapter:
    def make_loaders(self, cfg, mcfg):
        self._mcfg = mcfg
        nw = int(mcfg.get("num_workers", 0))
        bs = int(mcfg.get("batch_size", 1))
        # anatomic consumes resize-space coords (x_all,y_all) directly and uses a
        # RAW-scale image (normalize=False), matching the official pipeline.
        tr = make_loader(cfg, cfg.train_csv, train=True, target="coords",
                         batch_size=bs, num_workers=nw, normalize=False)
        t1 = make_loader(cfg, cfg.test1_csv, train=False, target="coords",
                         batch_size=1, num_workers=nw, normalize=False)
        t2 = make_loader(cfg, cfg.test2_csv, train=False, target="coords",
                         batch_size=1, num_workers=nw, normalize=False)
        self._W, self._H, self._N = cfg.resize_w, cfg.resize_h, cfg.landmarkNum
        return tr, t1, t2

    def build_model(self, cfg, device):
        return fusionVGG19(num_kp=cfg.landmarkNum, img_size=(cfg.resize_h, cfg.resize_w))

    def build_optimizer(self, model, mcfg):
        if mcfg.get("optimizer", "Adadelta").lower() == "adadelta":
            opt = optim.Adadelta(model.parameters(), lr=mcfg.get("lr", 1.0))
        else:
            opt = optim.Adam(model.parameters(), lr=mcfg.get("lr", 1e-4),
                             weight_decay=1e-4)
        sched = None
        self._crit = AnatomicLoss(R1=mcfg.get("R1", 41.0), R2=mcfg.get("R2", 41.0),
                                  resize_h=self._H, resize_w=self._W, num_kp=self._N)
        self._R2 = mcfg.get("R2", 41.0)
        return opt, sched

    def train_step(self, model, batch, device, mcfg):
        img, rw, rh, name, x_all, y_all, gt_x, gt_y = batch
        img = img.to(device)
        x_all = x_all.to(device)
        y_all = y_all.to(device)
        pred_maps = model(img)[0]                # (B, 3N, H, W)
        return self._crit(pred_maps, x_all, y_all)

    @torch.no_grad()
    def predict_px(self, model, batch, device, mcfg):
        img, rw, rh, name, x_all, y_all, gt_x, gt_y = batch
        img = img.to(device)
        pred_maps = model(img)[0]
        coords = regression_voting(pred_maps, self._R2, self._N, self._W, self._H)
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
    epochs = args.epochs or mcfg.get("epochs", 400)
    engine.run_training(AnatomicAdapter(), "anatomic", mcfg, Config, args.run_dir,
                        args.seed, epochs, device, NOTES)


if __name__ == "__main__":
    main()
