# Anatomic / AFPF — Chen et al. (MICCAI 2019)

**Cephalometric Landmark Detection by Attentive Feature Pyramid Fusion and
Regression-Voting.** Runnan Chen, Yuexin Ma, Nenglun Chen, Daniel Lee,
Wenping Wang. MICCAI 2019. Official repo:
<https://github.com/runnanchen/Anatomic-Landmark-Detection>.

## Architecture (from the paper)

- **Backbone**: VGG19-BN (ImageNet-pretrained), sliced into 4 pyramid stages.
- **Head**: attentive feature pyramid fusion + a dilated-inception block; per
  landmark it predicts one heatmap and two offset maps (x, y).
- **Target / loss**: binary-disk heatmap (radius R1) + offset regression; BCE on
  the disk + L1 on the offsets within the disk. R1 = R2 = 41.
- **Decoding**: regression-voting — top-N high-probability pixels vote (via their
  offsets) for the landmark location; the mode wins.
- **Optimizer**: Adadelta, lr 1.0, 400 epochs, batch size 1.

## Data pipeline — ALIGNED to the proposed method

- Input resized to **800 × 640** with the unified geometric + photometric
  augmentation (brightness / contrast in [0.9, 1.1]).
- **Raw-scale image kept (no ImageNet normalization)** — this matches the
  official AFPF input convention; only the resize + augmentation are unified.
- **Deviation from the paper**: the original AFPF uses 800 × 640 with resize only
  (no augmentation). Here augmentation is enabled to match the proposed method.

## Pretrained weights

VGG19-BN ImageNet weights download automatically via torchvision on first run.

## Run

```bash
python -m methods.anatomic.train --config configs/anatomic.json --run-dir results/anatomic/seed0 --seed 0
python -m methods.anatomic.eval  --run-dir results/anatomic/seed0
```
