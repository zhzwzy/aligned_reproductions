# Aligned Baseline Reproductions — Cephalometric Landmark Localization

This repository reproduces five published cephalometric / anatomical landmark
localization methods **under a single, unified data-preprocessing pipeline**, so
that all baselines are trained and evaluated on exactly the same data conditions
as our proposed method. It accompanies the revision of our manuscript and is
provided so reviewers can inspect and re-run the reproductions.

## Why this exists (the fair-comparison statement)

Different papers report results under different input resolutions, augmentation
recipes, and preprocessing. To isolate the effect of the **method** from the
effect of the **data pipeline**, we re-implement each baseline with:

- **network architecture and hyper-parameters taken from the original paper**
  (backbone, layer widths, loss, optimizer, epochs), and
- **data preprocessing and augmentation aligned to our proposed method**
  (identical to `aug_dataset.py` of the main model): resize to **800 × 640**,
  ImageNet normalization, geometric augmentation (rotation ± 10°, scale
  0.9–1.1, translation 0.05) and photometric augmentation with **brightness /
  contrast factors in [0.9, 1.1]**.

Every method is scored with the **same metric code** (`common/metrics.py`):
Mean Radial Error (MRE, mm), SD, Successful Detection Rate at 2/2.5/3/4 mm, and
per-image Max error — computed in original-image millimetres so the numbers are
directly comparable across methods and with the main model.

## The five methods

| Folder | Method | Paper | Backbone (per paper) | Data pipeline |
|---|---|---|---|---|
| `methods/dag` | DAG / TADGL | Li et al., ECCV 2020 | HRNet-W18 + cascaded GCN | **aligned** 800×640 |
| `methods/farnet` | FARNet | Ao & Wu, J. Digital Imaging 2023 | DenseNet-121 | **aligned** 800×640 |
| `methods/nfdp` | NFDP | Huang et al., IEEE TMI 2024 | ResNet-18 + FPN + RLE flow | **aligned**† |
| `methods/anatomic` | AFPF | Chen et al., MICCAI 2019 | VGG19-BN + regression-voting | **aligned** 800×640 |
| `methods/lu_patch_gcn` | Multiscale Patch-GCN | Lu et al., IEEE JBHI 2022 | ResNet-34 patch encoder + GCN | **not aligned**‡ |

† NFDP has a native 512×512 input; we apply the unified 800×640 augmentation
first and then resample the augmented image to 512×512, so the preprocessing /
augmentation still matches the proposed method (see `methods/nfdp/README.md`).

‡ **Lu et al. is intentionally not resolution-aligned.** Its core mechanism is
sampling 64×64 patches from a full-resolution Gaussian pyramid; resizing to
800×640 would destroy the method. It keeps its own full-resolution data pipeline;
only the metric computation is shared, so results remain comparable. This is
documented in `methods/lu_patch_gcn/README.md`.

## Layout

```
aligned_reproductions/
  common/
    config.py            # standalone paths + resize 800x640 + unified aug params
    dataset.py           # ★ UNIFIED dataset (mirrors the proposed method's aug)
    engine.py            # shared train/eval loop for the 4 aligned methods
    metrics.py           # MRE / SD / SDR / Max (identical definition)
    io_utils.py          # seeding, config load, unified output writers
    hrnet_factory.py     # self-contained HRNet-W18 builder (for DAG)
    backbones/cls_hrnet.py  # vendored HRNet (no external repo needed)
  methods/<name>/        # model + train.py + eval.py per method
  configs/<name>.json    # network hyper-parameters per method
  scripts/               # convenience bash launchers
  data/                  # (you place ISBI 2015 here — see data/README.md)
  results/               # run outputs are written here
```

## Setup

```bash
pip install -r requirements.txt
```

Place the ISBI 2015 data under `data/` (see [data/README.md](data/README.md)):

```
data/images/           all cephalograms
data/train.csv  image,x1,y1,...,x19,y19   (original-pixel coords)
data/test1.csv
data/test2.csv
```

Data location can also be pointed elsewhere via environment variables
(`CEPHALD_DATA_DIR`, `CEPHALD_IMG_DIR`, `CEPHALD_TRAIN_CSV`, ...) — see
`common/config.py`.

## Run

From the `aligned_reproductions/` directory:

```bash
# one method, one seed
python -m methods.dag.train      --config configs/dag.json      --run-dir results/dag/seed0      --seed 0
python -m methods.farnet.train   --config configs/farnet.json   --run-dir results/farnet/seed0   --seed 0
python -m methods.nfdp.train     --config configs/nfdp.json     --run-dir results/nfdp/seed0     --seed 0
python -m methods.anatomic.train --config configs/anatomic.json --run-dir results/anatomic/seed0 --seed 0
python -m methods.lu_patch_gcn.train --config configs/lu_patch_gcn.json --run-dir results/lu_patch_gcn/seed0 --seed 0

# re-evaluate a finished run
python -m methods.dag.eval --run-dir results/dag/seed0
```

Or use the convenience scripts:

```bash
bash scripts/train.sh dag seed0 0        # method run_name seed
bash scripts/eval.sh  dag seed0
bash scripts/run_all.sh 0                # all five methods, seed 0
```

Each run writes to `results/<method>/<run_name>/`:

```
model/best.pth (or final.pth for Lu)
metrics.json            # per-epoch progress log
final_metrics.json      # {method, seed, best_mre, test1{mre,sd,sdr,max}, test2{...}, notes}
per_image_errors_test1.csv
per_image_errors_test2.csv
config_snapshot.json    # frozen config for the run
```

## Notes on pretrained weights

- FARNet (DenseNet-121), NFDP (ResNet-18) and anatomic/AFPF (VGG19-BN) load
  ImageNet-pretrained backbones from `torchvision` automatically (needs internet
  on first run; then cached).
- DAG uses HRNet-W18. Put a local HRNet-W18 ImageNet checkpoint path in
  `common/config.py` (`hrnet_w18_pretrained`) or the `CEPHALD_HRNET_W18` env var.
  If none is provided, DAG random-inits the backbone and prints a clear warning
  (runnable, but a weaker baseline).

## Reproducibility / provenance

- Architectures follow the cited papers (and, where public, the authors' code).
  Per-method deviations from the original data pipeline are documented in each
  `methods/<name>/README.md` and echoed in every run's `final_metrics.json`
  under `implementation_notes`.
- All randomness is seeded (`--seed`); run multiple seeds for variance.
