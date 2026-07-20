"""Multiscale image patch sampling -- paper Section III.A.

Two operations from the paper:

1. `build_pyramid` -- the Gaussian pyramid of eq (2). The paper uses a blur
   kernel w(u,v)=exp(-(u^2+v^2)/(2 sigma^2)) with sigma=0.75 and u,v in
   {-2,...,2} (a 5-tap separable kernel), normalized by its sum, followed by
   down-sampling with a decimation factor of 2 along both directions.

2. `sample_patches` -- around each current landmark estimate, sample a 64x64
   patch from every pyramid level via differentiable bilinear interpolation
   (spatial-transformer grid_sample, ref [27]). Per-patch geometric
   augmentation (rotation in [-15,15] deg, scale in [0.95,1.05]) is baked into
   the sampling affine so the appearance transform is applied at extraction
   time; at inference the transform is identity. The rotation `Rs` and `scale`
   applied per landmark are returned so the model can invert them on the
   regressed offsets (the offset is predicted in the rotated/scaled patch frame
   and must be mapped back to image coordinates).

Coordinate convention matches the released code: positions are normalized
isotropically by W_pad/2 (both axes divided by the same factor, centered at the
padded-image center; see data.py). x therefore lands in [-1,1] and y in
[-H/W, H/W]; the sampling grid rescales the y translation by W/H so the square
64x64 patch stays isotropic in original-pixel space and the regressed offset can
be inverted by R^T / scale.
"""

import math

import torch
import torch.nn.functional as F

PYRAMID_SIGMA = 0.75  # paper eq (2)


def _gaussian_1d(sigma=PYRAMID_SIGMA, radius=2):
    """Normalized 1-D Gaussian kernel, u in {-radius,...,radius} (paper eq 2).

    With sigma=0.75, radius=2 this is the 5-tap kernel the paper specifies.
    """
    taps = [math.exp(-(u * u) / (2.0 * sigma * sigma))
            for u in range(-radius, radius + 1)]
    total = sum(taps)
    return [t / total for t in taps]


def build_pyramid(image, levels=6, sigma=PYRAMID_SIGMA):
    """Gaussian pyramid G_0..G_{levels-1} (paper eq 2).

    image: (N, 1, H, W). G_0 is the input; each next level is the previous
    blurred by the separable sigma=0.75 kernel then decimated by 2.
    Returns a list of `levels` tensors.
    """
    weights = _gaussian_1d(sigma, radius=2)
    lw = len(weights) // 2
    wH = torch.tensor(weights, dtype=image.dtype, device=image.device).reshape(1, 1, 1, -1)
    wV = torch.tensor(weights, dtype=image.dtype, device=image.device).reshape(1, 1, -1, 1)

    pyr = [image]
    cur = image
    for _ in range(levels - 1):
        with torch.no_grad():
            blurred = F.conv2d(cur, wH, padding=(0, lw))
            blurred = F.conv2d(blurred, wV, padding=(lw, 0), stride=(2, 2))
        pyr.append(blurred)
        cur = blurred
    return pyr


def sample_patches(pyr, positions, size=64, augment=False,
                   rot_deg=15.0, scale_range=(0.95, 1.05)):
    """Sample a `size`x`size` patch per landmark from every pyramid level.

    pyr:       list of `levels` tensors, each (N, 1, H_l, W_l).
    positions: (N, L, 2) isotropically-normalized coords (x, y) of the current
               landmark estimates (x in [-1,1], y in [-H/W, H/W]).
    Returns:
        patches: (N, L, levels, size, size) sampled monochrome patches.
        Rs:      (N, L, 2, 2) rotation applied per landmark (identity if not augment).
        scales:  (N, L, 1, 1) scale applied per landmark (1.0 if not augment).

    The affine that maps the size x size sampling grid into level-l pixels is
    T_l = (R * scale) placed at the (aspect-corrected) landmark position, then
    scaled by 2**l (coarser levels cover a larger original-image footprint) and
    by size/W, size/H. Sampling uses align_corners=False bilinear grid_sample.
    """
    N, L = positions.shape[0], positions.shape[1]
    levels = len(pyr)
    device = positions.device
    dtype = pyr[0].dtype
    H = pyr[0].shape[2]
    W = pyr[0].shape[3]

    patches = torch.zeros(N, L, levels, size, size, device=device, dtype=dtype)
    Rs = torch.zeros(N, L, 2, 2, device=device, dtype=dtype)
    scales = torch.zeros(N, L, 1, 1, device=device, dtype=dtype)

    # base sampling grid in [-1,1]-ish patch coordinates, shared across landmarks
    sample = torch.arange(-(size - 1) / size, 1, 2 / size, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(sample, sample, indexing="ij")
    ones = torch.ones((size, size), device=device, dtype=dtype)
    grid = torch.stack((gx, gy, ones), 2)                       # (size, size, 3)
    grid = grid.view(1, size * size, 3)                         # (1, size*size, 3)

    # normalized-grid -> level-l pixel scale factor
    px_scale = torch.tensor([size / W, size / W, 1.0,
                             size / H, size / H, 1.0],
                            dtype=dtype, device=device).reshape(2, 3)

    for lm in range(L):
        pos = positions[:, lm, :]                               # (N, 2)
        if augment:
            theta = (torch.rand((N, 1), device=device, dtype=dtype) * 2 - 1) * (rot_deg * math.pi / 180.0)
            lo, hi = scale_range
            scale = torch.empty((N, 1), device=device, dtype=dtype).uniform_(float(lo), float(hi))
        else:
            theta = torch.zeros((N, 1), device=device, dtype=dtype)
            scale = torch.ones((N, 1), device=device, dtype=dtype)

        rsin = theta.sin()
        rcos = theta.cos()
        R = torch.cat((rcos, -rsin, rsin, rcos), 1).view(N, 2, 2)  # (N,2,2)
        Rs[:, lm, :, :] = R
        scales[:, lm, :, :] = scale.view(N, 1, 1)

        # positions are isotropically normalized by W_pad/2 (both axes), so x is
        # already in [-1,1] but y spans [-H/W, H/W]. Rescale the y translation by
        # W/H to bring it into grid_sample's [-1,1] range for the taller image.
        pos_fix = pos.clone()
        pos_fix[:, 1] = pos[:, 1] * (W / H)
        # affine [ R*scale | translation ]  -> (N, 2, 3)
        T = torch.cat((R * scale.view(N, 1, 1), pos_fix.unsqueeze(2)), 2)

        for i in range(levels):
            level_scale = torch.tensor([2 ** i, 2 ** i, 1.0], device=device, dtype=dtype)
            Tl = T * level_scale * px_scale                     # (N, 2, 3)
            g = torch.matmul(grid.expand(N, size * size, 3), Tl.transpose(1, 2))
            g = g.view(N, size, size, 2)
            patch = F.grid_sample(pyr[i], g, align_corners=False)  # (N,1,size,size)
            patches[:, lm, i, :, :] = patch.view(N, size, size)

    if augment:
        patches = patches + torch.randn_like(patches) * 0.01
    return patches, Rs, scales
