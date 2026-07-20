"""Standalone, portable configuration for the aligned baseline reproductions.

This file has NO dependency on the private main-model repo. All paths are
resolved relative to this folder (or overridable via environment variables), so
the whole `aligned_reproductions/` directory is self-contained and can be
uploaded to GitHub and run on any machine after the user drops in the ISBI 2015
data (see data/README.md).

Geometry and augmentation below intentionally MIRROR the main model's
`src/cephald_data/aug_dataset.py`, so every aligned baseline trains on the exact
same data pipeline as the proposed method. The only knob changed per the
revision is the photometric (brightness/contrast) range -> [0.9, 1.1].
"""

import os

# --- repository-relative paths ---------------------------------------------
# <this file> = aligned_reproductions/common/config.py
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)                       # aligned_reproductions/
_DATA = os.environ.get("CEPHALD_DATA_DIR", os.path.join(_ROOT, "data"))


class Config:
    # ---- data paths (override the whole data dir via CEPHALD_DATA_DIR) ----
    # Expected layout under <data>/:
    #   images/           all ISBI 2015 cephalograms (*.bmp/*.png/...)
    #   train.csv  image,x1,y1,...,x19,y19   (original-pixel coords)
    #   test1.csv
    #   test2.csv
    img_dir   = os.environ.get("CEPHALD_IMG_DIR",   os.path.join(_DATA, "images"))
    train_csv = os.environ.get("CEPHALD_TRAIN_CSV", os.path.join(_DATA, "train.csv"))
    test1_csv = os.environ.get("CEPHALD_TEST1_CSV", os.path.join(_DATA, "test1.csv"))
    test2_csv = os.environ.get("CEPHALD_TEST2_CSV", os.path.join(_DATA, "test2.csv"))

    # Optional local HRNet-W18 ImageNet weights for the DAG backbone. If empty or
    # missing, DAG falls back to random init and prints a clear WARNING (the run
    # still works, but is a weaker baseline). Put a .pth path here or set the env.
    hrnet_w18_pretrained = os.environ.get("CEPHALD_HRNET_W18", "")

    # ---- image geometry (ISBI 2015) --------------------------------------
    original_w = 1935
    original_h = 2400
    resize_h = 800          # network input height  (matches the proposed method)
    resize_w = 640          # network input width
    landmarkNum = 19
    PIXEL_TO_MM = 0.1       # ISBI 2015 pixel spacing at original resolution

    # ---- heatmap sigma (used by heatmap-based aligned methods) -----------
    sigma = 10              # main-model Gaussian std (aug_dataset default)
    refine_sigma = 10

    # ---- UNIFIED augmentation (mirrors src/cephald_data/aug_dataset.py) ---
    # Applied only when train=True. Identical to the proposed method EXCEPT the
    # photometric range, set to [0.9, 1.1] per the revision (brightness &
    # contrast), whereas the proposed method used [1.1,1.5]/[1.15,1.35].
    augment = True
    aug_rot = 10.0                  # +/- degrees
    aug_scale = (0.9, 1.1)          # random scale
    aug_trans = 0.05                # fraction of image size
    aug_photo_prob = 0.5            # prob. of applying brightness/contrast
    aug_brightness = (0.9, 1.1)     # <-- revision: brightness factor range
    aug_contrast = (0.9, 1.1)       # <-- revision: contrast factor range

    @classmethod
    def snapshot(cls):
        """JSON-safe dict of all config values, frozen per run for provenance."""
        out = {}
        for k, v in vars(cls).items():
            if k.startswith("_"):
                continue
            if isinstance(v, (str, int, float, bool, list, tuple)):
                out[k] = v
        return out
