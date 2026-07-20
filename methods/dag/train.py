"""DAG (Li et al., ECCV 2020) — aligned reproduction entry.

Structured Landmark Detection via Topology-Adapting Deep Graph Learning.
Backbone + GCN heads follow the paper; DATA preprocessing/augmentation is the
UNIFIED pipeline (common/dataset.py, 800x640 + the proposed method's aug).

Run from the aligned_reproductions/ root:
    python -m methods.dag.train --config configs/dag.json \
        --run-dir results/dag/seed0 --seed 0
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # for `model`

from common.config import Config                    # noqa: E402
from common import io_utils, engine                 # noqa: E402
from common.hrnet_factory import build_hrnet_w18    # noqa: E402
from common.dataset import make_loader              # noqa: E402
from model import DAGNet, margin_l1_loss, l1_loss   # noqa: E402

NOTES = [
    "Paper: Li et al., Structured Landmark Detection via Topology-Adapting Deep "
    "Graph Learning, ECCV 2020.",
    "Backbone HRNet-W18 + cascaded GCN (global perspective + local iters) per paper.",
    "DATA ALIGNED to the proposed method: resize 800x640, ImageNet norm, unified "
    "geometric aug (rot +/-10, scale 0.9-1.1, trans 0.05) and photometric "
    "brightness/contrast in [0.9,1.1]. This replaces the paper's original 640x800 "
    "resize and rot+/-30/scale0.75-1.25 augmentation, per the revision.",
]


class DAGAdapter:
    def __init__(self):
        self._mean_shape = None

    def make_loaders(self, cfg, mcfg):
        self._mcfg = mcfg
        bs = int(mcfg.get("batch_size", 2))
        nw = int(mcfg.get("num_workers", 0))
        tr = make_loader(cfg, cfg.train_csv, train=True, target="coords",
                         batch_size=bs, num_workers=nw, normalize=True)
        t1 = make_loader(cfg, cfg.test1_csv, train=False, target="coords",
                         batch_size=1, num_workers=nw, normalize=True)
        t2 = make_loader(cfg, cfg.test2_csv, train=False, target="coords",
                         batch_size=1, num_workers=nw, normalize=True)
        # normalized mean shape for graph init (paper 3.1)
        self._mean_shape = io_utils.compute_mean_shape(cfg, cfg.train_csv)  # (N,2)
        self._W, self._H, self._N = cfg.resize_w, cfg.resize_h, cfg.landmarkNum
        return tr, t1, t2

    def build_model(self, cfg, device):
        net, hrnet_cfg = build_hrnet_w18(cfg.hrnet_w18_pretrained)
        model = DAGNet(get_cls_net=lambda c, is_train=True: net, hrnet_cfg=hrnet_cfg,
                       num_kp=cfg.landmarkNum,
                       hidden=self._mcfg.get("gcn_hidden", 256),
                       num_blocks=self._mcfg.get("gcn_blocks", 4),
                       local_iters=self._mcfg.get("local_iters", 3),
                       use_shape_feature=self._mcfg.get("use_shape_feature", True),
                       connectivity=self._mcfg.get("connectivity", "learned"),
                       global_transform=self._mcfg.get("global_transform", "perspective"))
        model.build(device, input_hw=(cfg.resize_h, cfg.resize_w))
        return model

    def build_optimizer(self, model, mcfg):
        opt = optim.Adam(model.parameters(), lr=mcfg.get("lr", 1e-4),
                         weight_decay=mcfg.get("weight_decay", 1e-4))
        sched = optim.lr_scheduler.MultiStepLR(
            opt, milestones=mcfg.get("milestones", [100, 200]),
            gamma=mcfg.get("lr_gamma", 0.1))
        return opt, sched

    def _v0(self, B, device):
        v0 = torch.from_numpy(self._mean_shape).float().to(device)  # (N,2) [0,1]
        return v0.unsqueeze(0).expand(B, -1, -1).contiguous()

    def train_step(self, model, batch, device, mcfg):
        img, rw, rh, name, x_all, y_all, gt_x, gt_y = batch
        img = img.to(device)
        B = img.shape[0]
        # normalized GT coords in [0,1] (resize space -> /W,/H)
        gt = torch.stack([x_all.float() / self._W, y_all.float() / self._H], dim=2).to(device)
        out = model(img, self._v0(B, device))
        loss = (mcfg.get("w_global", 1.0) * margin_l1_loss(out["V1"], gt, mcfg.get("margin", 0.15))
                + mcfg.get("w_local", 1.0) * l1_loss(out["final"], gt))
        return loss

    @torch.no_grad()
    def predict_px(self, model, batch, device, mcfg):
        img, rw, rh, name, x_all, y_all, gt_x, gt_y = batch
        img = img.to(device)
        B = img.shape[0]
        out = model(img, self._v0(B, device))
        coords = out["final"].cpu().numpy()                     # (B,N,2) in [0,1]
        coords[..., 0] *= self._W
        coords[..., 1] *= self._H
        names = list(name)
        return coords, rw.numpy(), rh.numpy(), gt_x.numpy(), gt_y.numpy(), names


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

    adapter = DAGAdapter()
    engine.run_training(adapter, "dag", mcfg, Config, args.run_dir, args.seed,
                        epochs, device, NOTES)


if __name__ == "__main__":
    main()
