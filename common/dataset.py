"""Unified cephalometric dataset for the aligned baseline reproductions.

ONE dataset, shared by every aligned method (DAG, FARNet, NFDP, anatomic). The
image loading, resize, ImageNet normalization, geometric augmentation
(rotation/scale/translation) and photometric augmentation (brightness/contrast)
are byte-for-byte the same pipeline as the proposed method's
`src/cephald_data/aug_dataset.py` -- this is exactly what the revision claims:
"all reproduced baselines use my data preprocessing".

Per-method needs differ only in the *supervision target* built on top of the
identical image, so the dataset exposes a `target` mode:

  target="coords"   -> DAG:      returns resize-space landmark coords only
  target="heatmap"  -> FARNet /  returns full-res + half-res Gaussian heatmaps
                       anatomic   (both consume resize-space coords too)
  target="nfdp"     -> NFDP:      resamples the SAME augmented 800x640 image to
                                  the method's native 512x512 input, and returns
                                  normalized uv in [-0.5,0.5] + a 128x128 heatmap

Every mode returns, as the last four elements, the metric-space quantities used
by common/metrics.py:  ratio_w, ratio_h, gt_x, gt_y  (original-pixel coords),
so all methods are scored identically and comparably in millimetres.

The Lu et al. patch-GCN method does NOT use this dataset: it operates on
full-resolution Gaussian pyramids (64x64 patches) and cannot share an 800x640
resize without destroying the method. It keeps its own data.py; see
methods/lu_patch_gcn/README.md.
"""

import os
import random

import cv2
import numpy as np
import torch
from torchvision import transforms

_IMAGENET_NORM = transforms.Normalize([0.485, 0.456, 0.406],
                                      [0.229, 0.224, 0.225])


def adjust_brightness_contrast(img, brightness_factor=1.0, contrast_factor=1.0):
    """Brightness/contrast on a float image in [0,1] (mirrors the main model's
    helper in Generate_dataset.cnn_dataset). `beta` = brightness_factor*5 keeps
    the same convention as the reference implementation."""
    img_uint8 = np.clip(img * 255, 0, 255).astype(np.uint8)
    img_uint8 = cv2.convertScaleAbs(img_uint8, alpha=contrast_factor,
                                    beta=brightness_factor * 5)
    return img_uint8.astype(np.float32) / 255.0


def _center_gaussian(w, h, cx, cy, sigma, truncate=3):
    """Unbiased float-center Gaussian heatmap (matches the main model's
    CenterLabelHeatMap). Returns (h, w) float32."""
    hm = np.zeros((h, w), dtype=np.float32)
    tmp = int(truncate * sigma)
    ul = [int(cx - tmp), int(cy - tmp)]
    br = [int(cx + tmp + 1), int(cy + tmp + 1)]
    if ul[0] >= w or ul[1] >= h or br[0] < 0 or br[1] < 0:
        return hm
    size = 2 * tmp + 1
    xx = np.arange(0, size, 1, np.float32)
    yy = xx[:, None]
    ccx, ccy = cx - ul[0], cy - ul[1]
    g = np.exp(-((xx - ccx) ** 2 + (yy - ccy) ** 2) / (2 * sigma ** 2))
    gx = max(0, -ul[0]), min(br[0], w) - ul[0]
    gy = max(0, -ul[1]), min(br[1], h) - ul[1]
    ix = max(0, ul[0]), min(br[0], w)
    iy = max(0, ul[1]), min(br[1], h)
    hm[iy[0]:iy[1], ix[0]:ix[1]] = g[gy[0]:gy[1], gx[0]:gx[1]]
    return hm


class UnifiedCephDataset(torch.utils.data.Dataset):
    """Shared dataset for all aligned baselines.

    Args:
        cfg:      common.config.Config (paths, resize, sigma, aug params)
        csv_file: path to a split CSV (image,x1,y1,...,xN,yN in original px)
        train:    enables augmentation when cfg.augment is also True
        target:   "coords" | "heatmap" | "nfdp"
        normalize:True -> ImageNet normalization (DAG/FARNet); anatomic/nfdp
                  pass normalize=False to match their official raw-scale input.
        input_size / hm_size: only for target="nfdp" (defaults 512/128).
    """

    def __init__(self, cfg, csv_file, train, target="coords",
                 normalize=True, input_size=(512, 512), hm_size=(128, 128)):
        import pandas as pd
        self.cfg = cfg
        self.frame = pd.read_csv(csv_file)
        self.root = cfg.img_dir
        self.N = cfg.landmarkNum
        self.rh, self.rw = cfg.resize_h, cfg.resize_w
        self.sigma = cfg.sigma
        self.refine_sigma = getattr(cfg, "refine_sigma", cfg.sigma)
        self.train = train
        self.target = target
        self.normalize = normalize
        self.input_h, self.input_w = input_size
        self.hm_h, self.hm_w = hm_size
        # augmentation params (from the unified config)
        self.augment = getattr(cfg, "augment", True)
        self.rot = cfg.aug_rot
        self.scale = tuple(cfg.aug_scale)
        self.trans = cfg.aug_trans
        self.photo_prob = cfg.aug_photo_prob
        self.brightness = tuple(getattr(cfg, "aug_brightness", (0.9, 1.1)))
        self.contrast = tuple(getattr(cfg, "aug_contrast", (0.9, 1.1)))

    def __len__(self):
        return len(self.frame)

    # -- identical affine to aug_dataset.py: rotate+scale+translate img & pts --
    def _affine(self, img, x, y):
        H, W = img.shape[:2]
        angle = random.uniform(-self.rot, self.rot)
        scale = random.uniform(self.scale[0], self.scale[1])
        tx = random.uniform(-self.trans, self.trans) * W
        ty = random.uniform(-self.trans, self.trans) * H
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        img_a = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT)
        pts = np.stack([x, y, np.ones_like(x)], axis=1)
        pts_a = (M @ pts.T).T
        return img_a, pts_a[:, 0], pts_a[:, 1]

    def _load(self, idx):
        name = self.frame.iloc[idx, 0]
        img = cv2.imread(os.path.join(self.root, name), cv2.IMREAD_COLOR)  # BGR uint8
        if img is None:
            raise FileNotFoundError(os.path.join(self.root, name))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)                          # -> RGB
        oh, ow = img.shape[:2]
        lm = self.frame.iloc[idx, 1:self.N * 2 + 1].values.astype("float").reshape(-1, 2)
        return name, img, ow, oh, lm[:, 0].copy(), lm[:, 1].copy()

    def _resize_and_augment(self, img, gt_x, gt_y):
        """Shared core: resize to (rh, rw), apply the unified augmentation.
        Returns the augmented float image in [0,1] at (rh,rw,3) and the
        landmark coords in RESIZE space."""
        img_r = cv2.resize(img, (self.rw, self.rh),
                           interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        ratio_w = None  # set by caller from original size
        x = gt_x.copy()
        y = gt_y.copy()
        # caller passes gt already scaled to resize space
        if self.train and self.augment:
            img_r = np.ascontiguousarray(img_r, dtype=np.float32)
            img_r, x, y = self._affine(img_r, x, y)
            if random.random() < self.photo_prob:
                img_r = adjust_brightness_contrast(
                    img_r,
                    brightness_factor=random.uniform(*self.brightness),
                    contrast_factor=random.uniform(*self.contrast))
        return img_r, x, y

    def __getitem__(self, idx):
        name, img, ow, oh, gt_x, gt_y = self._load(idx)
        ratio_w = ow / self.rw
        ratio_h = oh / self.rh
        # landmarks in resize space (before augmentation)
        x_all = gt_x / ratio_w
        y_all = gt_y / ratio_h

        img_r, x_all, y_all = self._resize_and_augment(img, x_all, y_all)

        if self.target == "nfdp":
            return self._pack_nfdp(name, img_r, x_all, y_all,
                                   ratio_w, ratio_h, gt_x, gt_y)

        img_t = torch.from_numpy(np.transpose(img_r, (2, 0, 1)).copy()).float()
        if self.normalize:
            img_t = _IMAGENET_NORM(img_t)

        x_all = x_all.astype(np.float32)
        y_all = y_all.astype(np.float32)

        if self.target == "coords":
            # DAG: coords-only
            return (img_t, np.float32(ratio_w), np.float32(ratio_h), name,
                    x_all, y_all,
                    gt_x.astype(np.float32), gt_y.astype(np.float32))

        if self.target == "heatmap":
            # FARNet / anatomic: full-res + half-res Gaussian heatmaps
            hm = np.stack([_center_gaussian(self.rw, self.rh, x_all[i], y_all[i],
                                            self.sigma) for i in range(self.N)])
            hm_r = np.stack([_center_gaussian(self.rw // 2, self.rh // 2,
                                              x_all[i] / 2, y_all[i] / 2,
                                              self.refine_sigma)
                             for i in range(self.N)])
            return (img_t, torch.from_numpy(hm).float(),
                    torch.from_numpy(hm_r).float(), name,
                    x_all, y_all,
                    gt_x.astype(np.float32), gt_y.astype(np.float32),
                    np.float32(ratio_w), np.float32(ratio_h))

        raise ValueError(f"unknown target mode: {self.target}")

    def _pack_nfdp(self, name, img_r, x_all, y_all, ratio_w, ratio_h, gt_x, gt_y):
        """NFDP consumes 512x512 input + normalized uv in [-0.5,0.5] + a 128x128
        heatmap. We resample the SAME augmented 800x640 image (so preprocessing/
        augmentation stays unified) down to the method's native input size, and
        rescale the landmark coords accordingly. Metrics still use original-px
        gt with the effective ratio (orig -> nfdp-input)."""
        sx = self.input_w / self.rw
        sy = self.input_h / self.rh
        img_n = cv2.resize(img_r, (self.input_w, self.input_h),
                           interpolation=cv2.INTER_LINEAR)
        xin = x_all * sx
        yin = y_all * sy
        img_t = torch.from_numpy(np.transpose(img_n.astype(np.float32),
                                              (2, 0, 1)).copy()).float() - 0.5

        uv = np.zeros((self.N, 2), np.float32)
        uv[:, 0] = xin / self.input_w - 0.5
        uv[:, 1] = yin / self.input_h - 0.5
        uv_w = np.ones((self.N, 2), np.float32)
        uv_w[(uv < -0.5) | (uv > 0.5)] = 0.0

        # 128x128 target heatmap
        hx = xin * (self.hm_w / self.input_w)
        hy = yin * (self.hm_h / self.input_h)
        hm = np.stack([_center_gaussian(self.hm_w, self.hm_h, hx[i], hy[i], 3.0)
                       for i in range(self.N)]).astype(np.float32)
        hm_w = np.ones((self.N, 1, 1), np.float32)

        target = {
            "target_uv": torch.from_numpy(uv.reshape(-1)),
            "target_uv_weight": torch.from_numpy(uv_w.reshape(-1)),
            "target_hm": torch.from_numpy(hm),
            "target_hm_weight": torch.from_numpy(hm_w),
        }
        # ratio: original px -> nfdp input px, so metrics can decode predictions
        # (which live in nfdp-input space) straight back to original pixels.
        #   ratio_w = orig/resize;  eff = orig/input = ratio_w * resize/input
        eff_ratio_w = np.float32(ratio_w * self.rw / self.input_w)
        eff_ratio_h = np.float32(ratio_h * self.rh / self.input_h)
        return (img_t, target, name,
                gt_x.astype(np.float32), gt_y.astype(np.float32),
                eff_ratio_w, eff_ratio_h)


def make_loader(cfg, csv_file, train, target, batch_size, num_workers=0,
                normalize=True, input_size=(512, 512), hm_size=(128, 128)):
    ds = UnifiedCephDataset(cfg, csv_file, train=train, target=target,
                            normalize=normalize, input_size=input_size,
                            hm_size=hm_size)
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=train, num_workers=num_workers,
        drop_last=False)
