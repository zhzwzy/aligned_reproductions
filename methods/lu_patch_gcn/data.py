"""Dataset and initialization statistics -- paper Sections III.A / III.D / IV.A.

Full-resolution pipeline (NOT downsized to the project's 800x640): the method's
identity is sampling 64x64 patches from a Gaussian pyramid built over the full
image, so the image is kept at original resolution.

Preprocessing (matches the released code):
    * pad the bottom by 32 rows: 2400 -> 2432 (a multiple of 2^6 for 6 pyramid
      levels), and crop the width to 1920 (from 1935, likewise a multiple of 64);
    * sum the RGB channels into a single monochrome channel (values in [0,3]);
    * normalize with the dataset statistics mean=1.4256, std=0.8836.

Because we stay at full resolution and the padding is bottom/right only, a
landmark's original-pixel coordinates equal its coordinates in the padded tensor
(top-left aligned). Coordinates are normalized isotropically to ~[-1,1]:

    ty = (px - center) / (W_pad / 2),   center = (W_pad/2, H_pad/2) = (960, 1216)

so x lands in ~[-1,1] and y in ~[-H_pad/W_pad, H_pad/W_pad]. Eval inverts this
exactly and computes error in ORIGINAL pixels (ratio = 1.0) x PIXEL_TO_MM, using
the shared common/metrics.py so numbers stay comparable to the main model.

`compute_init_stats` returns per-landmark (mean, var) of ty over the training
set, used to initialize landmark positions: Normal(mean, var) at training time
(paper III.D), the mean at inference time.
"""

import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


PAD_H, PAD_W = 2432, 1920          # padded tensor size (H, W)
CENTER = np.array([PAD_W / 2.0, PAD_H / 2.0], dtype=np.float32)   # (960, 1216)
NORM = PAD_W / 2.0                 # isotropic normalization factor (960)


def ty_to_px(ty):
    """Inverse of the normalization: normalized coords -> original pixel coords."""
    return ty * NORM + CENTER


class GCNPaperDataset(Dataset):
    """Full-resolution cephalometric dataset for the from-paper GCN reproduction."""

    def __init__(self, root_dir, csv_file, cfg, train=False):
        import pandas as pd
        self.root_dir = root_dir
        self.frame = pd.read_csv(csv_file)
        self.train = train
        self.num_landmarks = cfg.get("num_landmarks", 19)
        self.norm_mean = cfg.get("norm_mean", 1.4255656)
        self.norm_std = cfg.get("norm_std", 0.8835338)

    def __len__(self):
        return len(self.frame)

    def _load_image(self, path):
        """Return a (1, PAD_H, PAD_W) float32 tensor: summed-RGB, padded, normalized."""
        raw = cv2.imread(path)                       # BGR uint8 (H, W, 3)
        if raw is None:
            raise FileNotFoundError(path)
        img = raw.astype(np.float32) / 255.0
        h, w = img.shape[:2]
        # bottom/right pad to (PAD_H, PAD_W); crop if larger
        canvas = np.zeros((PAD_H, PAD_W, 3), dtype=np.float32)
        hh, ww = min(h, PAD_H), min(w, PAD_W)
        canvas[:hh, :ww, :] = img[:hh, :ww, :]
        mono = canvas.sum(axis=2)                    # (PAD_H, PAD_W), values in [0,3]
        mono = (mono - self.norm_mean) / self.norm_std
        return torch.from_numpy(mono).float().unsqueeze(0)

    def __getitem__(self, idx):
        name = self.frame.iloc[idx, 0]
        path = os.path.join(self.root_dir, name)
        img = self._load_image(path)
        lm = self.frame.iloc[idx, 1:self.num_landmarks * 2 + 1].values.astype(np.float32).reshape(-1, 2)
        gt_x = lm[:, 0].copy()
        gt_y = lm[:, 1].copy()
        ty = (lm - CENTER) / NORM                    # normalized target coords
        # ratio_w = ratio_h = 1.0: predictions are already in original pixels
        return (img, ty.astype(np.float32), name, gt_x, gt_y,
                np.float32(1.0), np.float32(1.0))


def make_loader(Config, csv_path, cfg, train):
    dset = GCNPaperDataset(Config.img_dir, csv_path, cfg, train=train)
    return DataLoader(dset, batch_size=cfg.get("batch_size", 2), shuffle=train,
                      num_workers=cfg.get("num_workers", 0), drop_last=False)


def compute_init_stats(loader, num_landmarks, device):
    """Per-landmark (mean, var) of the normalized target coords over the loader.

    Returns two (num_landmarks, 2) float tensors on `device`.
    """
    pts = []
    for _, ty, *_ in loader:
        pts.append(ty.numpy())
    arr = np.concatenate(pts, axis=0)                # (num_images, L, 2)
    mean = arr.mean(axis=0)                          # (L, 2)
    var = arr.var(axis=0)                            # (L, 2)
    return (torch.tensor(mean, dtype=torch.float32, device=device),
            torch.tensor(var, dtype=torch.float32, device=device))
