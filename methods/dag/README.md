# DAG / TADGL — Li et al. (ECCV 2020)

**Structured Landmark Detection via Topology-Adapting Deep Graph Learning.**
Weijian Li, Yuhang Lu, Kang Zheng, et al. ECCV 2020. arXiv:2004.08190.

## Architecture (from the paper)

- **Backbone**: HRNet-W18 (vendored in `common/backbones/cls_hrnet.py`; built by
  `common/hrnet_factory.py`), highest-resolution branch used as the visual
  feature map.
- **Heads**: a cascaded GCN — a global GCN predicting a perspective transform of
  the landmark graph, followed by `local_iters` (default 3) iterations of a local
  GCN regressing per-node offsets. Learnable adjacency initialised to 1/N.
- **Loss**: margin-L1 on the global step (margin 0.15) + L1 on the final coords.
- **Optimizer**: Adam, lr 1e-4, weight decay 1e-4, MultiStepLR [100, 200], 300
  epochs. Coordinate-regression (no heatmaps).

## Data pipeline — ALIGNED to the proposed method

- Input resized to **800 × 640**, ImageNet-normalized.
- Unified geometric augmentation (rotation ± 10°, scale 0.9–1.1, translation
  0.05) and photometric augmentation (brightness / contrast in [0.9, 1.1]).
- **Deviation from the paper**: the original DAG uses a 640 × 800 resize and
  stronger augmentation (rotation ± 30°, scale 0.75–1.25, horizontal flip). We
  replace these with the proposed method's pipeline for a fair comparison.

## Pretrained weights

HRNet-W18 ImageNet weights are optional but recommended. Set
`common/config.py: hrnet_w18_pretrained` (or `CEPHALD_HRNET_W18`) to a local
`.pth`. Without it, the backbone is random-initialised (runnable, weaker baseline)
and a warning is printed.

## Run

```bash
python -m methods.dag.train --config configs/dag.json --run-dir results/dag/seed0 --seed 0
python -m methods.dag.eval  --run-dir results/dag/seed0
```
