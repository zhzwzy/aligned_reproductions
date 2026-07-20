# Lu et al. Multiscale Patch-GCN — IEEE JBHI 2022

**Landmark Localization for Cephalometric Analysis Using Multiscale Image
Patch-Based Graph Convolutional Networks.** Gang Lu, Yuanxiu Zhang, Youyong Kong,
Chen Zhang, Jean-Louis Coatrieux, Huazhong Shu. IEEE JBHI 26(7):3015–3024, 2022.
DOI: 10.1109/JBHI.2022.3157722. Official repo:
<https://github.com/Lugangz/GCN_Ceph_Loc>.

## Why this method is NOT data-aligned to 800 × 640

Unlike the other four baselines, Lu et al. **cannot** share the unified
800 × 640 resize pipeline, because resolution is intrinsic to the method:

- The method samples **64 × 64 image patches from a 6-level Gaussian pyramid**
  built on the **full-resolution** cephalogram. Each pyramid level covers a
  different physical footprint, and the multiscale patch stack is exactly what
  the GCN reasons over.
- Downsizing the whole image to 800 × 640 before building the pyramid would
  collapse the fine-scale patches and eliminate the multiscale signal — i.e. it
  would no longer be the published method.

Therefore this folder keeps the method's **own full-resolution data pipeline**
(`data.py`): images are padded/cropped to 2432 × 1920 (multiples compatible with
6 pyramid levels and 64-pixel patches), converted to a single monochrome
channel, and normalized with the method's own statistics. Patch-level
augmentation (rotation ± 15°, scale 0.95–1.05, small Gaussian noise) is baked
into the differentiable patch sampler, as in the paper.

## What IS kept comparable

Fair comparison is preserved where it matters for the tables: **the evaluation
metric is identical**. Predictions are converted to original-image pixels and
scored with the same `common/metrics.py` (MRE / SD / SDR@{2,2.5,3,4} / Max in
millimetres) as every other method and as the proposed model. So although the
input pipeline differs by necessity, the reported numbers are on the same scale
and directly comparable.

This limitation is stated explicitly here (and in the run's
`final_metrics.json → implementation_notes`) so it is transparent to reviewers.

## Architecture (from the paper)

- **Backbone**: modified ResNet-34 patch encoder (monochrome input, stride-1
  stem, layer4 removed), ImageNet-pretrained.
- **Node feature**: spatialized attention over the patch feature map
  (mass-center / attention pooling).
- **Head**: 3-layer GCN with learnable adjacency (init 1/N) regressing per-node
  offsets; iterative refinement (10 iterations at train, 3 at inference), L1 deep
  supervision at every iteration.
- **Optimizer**: Adam lr 1e-4, StepLR 30/0.5, 100 epochs, batch size 2. Final-
  epoch model reported (no test-set model selection).

## Pretrained weights

ResNet-34 ImageNet weights download automatically via torchvision on first run.

## Run

```bash
python -m methods.lu_patch_gcn.train --config configs/lu_patch_gcn.json --run-dir results/lu_patch_gcn/seed0 --seed 0
python -m methods.lu_patch_gcn.eval  --run-dir results/lu_patch_gcn/seed0
```

> Note: patch sampling is compute-heavy; training is intended to run on a GPU.
