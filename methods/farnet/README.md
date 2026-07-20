# FARNet — Ao & Wu (Journal of Digital Imaging 2023)

**Feature Aggregation and Refinement Network for 2D Anatomical Landmark
Detection.** Yueyuan Ao & Hong Wu. Official repo:
<https://github.com/JuvenileInWind/FARNet>.

## Architecture (from the paper)

- **Backbone**: DenseNet-121 (ImageNet-pretrained `.features`), loaded from
  torchvision.
- **Head**: multi-scale feature aggregation + refinement decoder producing a
  full-resolution heatmap and a half-resolution refine heatmap.
- **Loss**: exponential-weighted-center MSE at both scales
  (`MSE * base_number^target`, base_number = 40), which up-weights pixels near
  the Gaussian peak.
- **Optimizer**: Adam, lr 1e-4, MultiStepLR [200], 300 epochs, batch size 1.
- **Decoding**: argmax over the full-resolution heatmap.

## Data pipeline — ALIGNED to the proposed method

- Input resized to **800 × 640**, ImageNet-normalized; unified geometric +
  photometric augmentation (brightness / contrast in [0.9, 1.1]).
- **Deviation from the paper**: the original FARNet uses 800 × 640 with **no**
  augmentation. Here augmentation is enabled to match the proposed method's data
  pipeline (this is exactly the alignment the revision requests). The Gaussian
  target sigma follows the unified config (`common/config.py: sigma`).

## Pretrained weights

DenseNet-121 ImageNet weights download automatically via torchvision on first
run.

## Run

```bash
python -m methods.farnet.train --config configs/farnet.json --run-dir results/farnet/seed0 --seed 0
python -m methods.farnet.eval  --run-dir results/farnet/seed0
```
