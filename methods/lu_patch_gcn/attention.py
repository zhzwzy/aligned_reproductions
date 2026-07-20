"""Spatialized feature generation with an attention module -- paper Section III.B.

The modified ResNet34 emits a feature map E of size 256 x 8 x 8 for a 64 x 64
patch. For every channel k we form a 3-vector combining shape (a spatial
attention centroid along x and y) and local appearance (the attention-weighted
channel response):

    att_k(x, y) = softmax over the 8x8 spatial locations of E_k          (eq 4)

    f_k = [fkx, fky, fkE]
        = sum_{x,y} att_k(x, y) * [ (x - 4.5)/4, (y - 4.5)/4, E_k(x, y) ] (eq 3)

Here x, y index the feature-map columns/rows 1..8; (x-4.5)/4 maps them into
[-7/8, 7/8], i.e. a normalized in-patch coordinate. We generalize the paper's
8x8-specific constants (center 4.5, divisor 4) to a feature map of size (h, w)
as center=(n+1)/2, divisor=n/2, which reduces to the paper's values for n=8 and
matches the normalized coordinate grid used in the released code's `mass2d`.

Output ordering is the paper's [fkx, fky, fkE]. The three components per channel,
stacked over 256 channels and later over the M pyramid levels, form the graph
node feature of size M x 256 x 3 (see model.py / gcn.py).
"""

import torch
import torch.nn.functional as F


def _coord_axis(n, device, dtype):
    """Normalized coordinate values for indices 1..n: (i-(n+1)/2)/(n/2).

    For n=8 this is [-7/8,-5/8,-3/8,-1/8,1/8,3/8,5/8,7/8] == (x-4.5)/4, x=1..8.
    """
    idx = torch.arange(1, n + 1, device=device, dtype=dtype)
    return (idx - (n + 1) / 2.0) / (n / 2.0)


def spatialize(E):
    """Compute the 3-vector spatialized feature per channel (paper eq 3-4).

    E: (B, C, h, w) feature maps (B collapses all of N*multi*landmarks*levels).
    Returns: (B, C, 3) with columns [fkx, fky, fkE].
    """
    B, C, h, w = E.shape
    att = F.softmax(E.view(B, C, h * w), dim=2).view(B, C, h, w)   # eq 4

    xs = _coord_axis(w, E.device, E.dtype)                         # (w,)
    ys = _coord_axis(h, E.device, E.dtype)                         # (h,)
    y_grid, x_grid = torch.meshgrid(ys, xs, indexing="ij")         # (h, w) each

    fkx = (att * x_grid).sum(dim=(2, 3))                           # (B, C)
    fky = (att * y_grid).sum(dim=(2, 3))                           # (B, C)
    fkE = (att * E).sum(dim=(2, 3))                                # (B, C)
    return torch.stack((fkx, fky, fkE), dim=2)                     # (B, C, 3)
