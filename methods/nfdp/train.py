"""NFDP (Huang et al., IEEE TMI 2024) — aligned reproduction entry.

Landmark Localization from Medical Images with Generative Distribution Prior.
Backbone (ResNet-18 + FPN) + soft-argmax integral + RealNVP flow prior + RLE
loss follow the paper (native 512x512 input, 128x128 heatmap). DATA
preprocessing/augmentation is the UNIFIED pipeline (common/dataset.py): the SAME
augmented 800x640 image is resampled to the method's native 512x512, so
preprocessing/augmentation stays aligned with the proposed method.

    python -m methods.nfdp.train --config configs/nfdp.json \
        --run-dir results/nfdp/seed0 --seed 0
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
from model import HeatmapNFR              # noqa: E402
from loss import RLELoss                  # noqa: E402

NOTES = [
    "Paper: Huang et al., Landmark Localization from Medical Images with Generative "
    "Distribution Prior (NFDP), IEEE TMI 2024.",
    "Backbone ResNet-18 + FPN + soft-argmax integral + RealNVP flow prior + RLE "
    "loss per paper; native 512x512 input, 128x128 heatmap.",
    "DATA ALIGNED to the proposed method: the unified 800x640 pipeline (ImageNet-"
    "free raw scale, geometric + photometric aug with brightness/contrast in "
    "[0.9,1.1]) is applied first, then the augmented image is resampled to the "
    "method's native 512x512. This replaces NFDP's original affine augmentation, "
    "per the revision.",
]


class NFDPAdapter:
    def make_loaders(self, cfg, mcfg):
        self._mcfg = mcfg
        nw = int(mcfg.get("num_workers", 0))
        bs = int(mcfg.get("batch_size", 8))
        ih, iw = mcfg.get("image_size", [512, 512])
        hh, hw = mcfg.get("heatmap_size", [128, 128])
        self._in = (ih, iw)
        self._hm = (hh, hw)
        tr = make_loader(cfg, cfg.train_csv, train=True, target="nfdp",
                         batch_size=bs, num_workers=nw,
                         input_size=(ih, iw), hm_size=(hh, hw))
        t1 = make_loader(cfg, cfg.test1_csv, train=False, target="nfdp",
                         batch_size=1, num_workers=nw,
                         input_size=(ih, iw), hm_size=(hh, hw))
        t2 = make_loader(cfg, cfg.test2_csv, train=False, target="nfdp",
                         batch_size=1, num_workers=nw,
                         input_size=(ih, iw), hm_size=(hh, hw))
        return tr, t1, t2

    def build_model(self, cfg, device):
        ih, iw = self._mcfg.get("image_size", [512, 512])
        hh, hw = self._mcfg.get("heatmap_size", [128, 128])
        model = HeatmapNFR(num_joints=cfg.landmarkNum,
                           resnet_type=self._mcfg.get("resnet_type", 18),
                           img_size=(ih, iw), hm_size=(hh, hw),
                           num_fc_filters=self._mcfg.get("num_fc_filters", [-1]),
                           hidden_list=self._mcfg.get("hidden_list", -1))
        model._initialize()
        return model

    def build_optimizer(self, model, mcfg):
        opt = optim.Adam(model.parameters(), lr=mcfg.get("lr", 4e-4))
        sched = optim.lr_scheduler.MultiStepLR(
            opt, milestones=mcfg.get("milestones", [200]),
            gamma=mcfg.get("lr_gamma", 0.1))
        self._crit = RLELoss(residual=mcfg.get("residual", True))
        return opt, sched

    @staticmethod
    def _labels_to_device(target, device):
        return {k: v.to(device) for k, v in target.items()}

    def train_step(self, model, batch, device, mcfg):
        img, target = batch[0].to(device), batch[1]
        labels = self._labels_to_device(target, device)
        out = model(img, labels["target_uv"])
        return self._crit(out, labels)

    @torch.no_grad()
    def predict_px(self, model, batch, device, mcfg):
        img = batch[0].to(device)
        name = batch[2]
        gt_x, gt_y = batch[3], batch[4]
        rw, rh = batch[5], batch[6]
        out = model(img)
        pts = out.pred_pts.cpu().numpy()          # (B,N,2) in [-0.5,0.5]
        ih, iw = self._in
        coords = np.zeros_like(pts, dtype=np.float32)
        coords[..., 0] = (pts[..., 0] + 0.5) * iw
        coords[..., 1] = (pts[..., 1] + 0.5) * ih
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
    engine.run_training(NFDPAdapter(), "nfdp", mcfg, Config, args.run_dir,
                        args.seed, epochs, device, NOTES)


if __name__ == "__main__":
    main()
