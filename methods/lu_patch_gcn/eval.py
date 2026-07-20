"""Lu patch-GCN — standalone evaluation of a finished run.

    python -m methods.lu_patch_gcn.eval --run-dir results/lu_patch_gcn/seed0
"""

import os
import sys
import argparse

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import Config          # noqa: E402
from common import io_utils               # noqa: E402
import data as gcn_data                   # noqa: E402
from model import load_model              # noqa: E402
from train import evaluate, NOTES         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = io_utils.load_json_config(os.path.join(args.run_dir, "config_snapshot.json"))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    levels = cfg.get("levels", 6)

    stats = np.load(os.path.join(args.run_dir, "init_stats.npy"), allow_pickle=True).item()
    init_mean = torch.from_numpy(stats["mean"]).float().to(device)
    init_var = torch.from_numpy(stats["var"]).float().to(device)

    model = load_model(levels=levels, num_landmarks=Config.landmarkNum,
                       patch_size=cfg.get("patch_size", 64), device=device,
                       pretrained=False, aug_rot_deg=cfg.get("aug_rot_deg", 15.0),
                       aug_scale=tuple(cfg.get("aug_scale", (0.95, 1.05))))
    model.load_state_dict(torch.load(os.path.join(args.run_dir, "model", "final.pth"),
                                     map_location=device))

    t1 = gcn_data.make_loader(Config, Config.test1_csv, cfg, train=False)
    t2 = gcn_data.make_loader(Config, Config.test2_csv, cfg, train=False)
    s1, acc1 = evaluate(model, t1, init_mean, init_var, device, cfg)
    s2, acc2 = evaluate(model, t2, init_mean, init_var, device, cfg)
    io_utils.write_per_image_csv(os.path.join(args.run_dir, "per_image_errors_test1.csv"),
                                 acc1.per_image_rows())
    io_utils.write_per_image_csv(os.path.join(args.run_dir, "per_image_errors_test2.csv"),
                                 acc2.per_image_rows())
    final = io_utils.build_final_metrics("lu_patch_gcn", cfg.get("_seed", 0),
                                         s1["mre"], s1, s2, NOTES)
    io_utils.save_json(os.path.join(args.run_dir, "final_metrics.json"), final)
    print(f"[lu_patch_gcn] eval test1 MRE {s1['mre']:.3f} test2 MRE {s2['mre']:.3f}", flush=True)


if __name__ == "__main__":
    main()
