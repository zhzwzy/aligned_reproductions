# NFDP — Huang et al. (IEEE TMI 2024)

**Landmark Localization from Medical Images with Generative Distribution Prior.**
Zixun Huang, Rui Zhao, Frank H. F. Leung, et al. IEEE TMI 2024.
DOI: 10.1109/TMI.2024.3371948. Official repo:
<https://github.com/jacksonhzx95/NFDP>.

## Architecture (from the paper)

- **Backbone**: ResNet-18 (ImageNet-pretrained) + FPN neck + Semantic-FPN head
  producing a 128 × 128 heatmap.
- **Coordinate decoding**: soft-argmax integral over the heatmap, giving
  normalized coordinates in [-0.5, 0.5].
- **Distribution prior**: a per-landmark sigma head + a RealNVP normalizing-flow
  prior, trained with the Residual Log-likelihood Estimation (RLE) loss.
- **Optimizer**: Adam, lr 4e-4, MultiStepLR [200], 300 epochs, batch size 8.
- Native input **512 × 512**, heatmap **128 × 128**.

## Data pipeline — ALIGNED to the proposed method

NFDP's native input is 512 × 512, so full resolution alignment is done in two
steps to keep the preprocessing identical to the proposed method:

1. The unified pipeline is applied first: resize to **800 × 640** and the shared
   geometric + photometric augmentation (brightness / contrast in [0.9, 1.1]).
2. The **already-augmented** 800 × 640 image is then resampled to the method's
   native 512 × 512, and the landmark coordinates are rescaled accordingly.

This ensures the augmentation/preprocessing seen by NFDP matches the proposed
method, while the network still runs at its designed input size.

- **Deviation from the paper**: the original NFDP uses its own affine
  augmentation (rotation ± 30°, scale 0.7–1.3, shift 0.15) directly at 512 × 512;
  we replace it with the unified pipeline above.

## Pretrained weights

ResNet-18 ImageNet weights download automatically via torchvision on first run.

## Run

```bash
python -m methods.nfdp.train --config configs/nfdp.json --run-dir results/nfdp/seed0 --seed 0
python -m methods.nfdp.eval  --run-dir results/nfdp/seed0
```
