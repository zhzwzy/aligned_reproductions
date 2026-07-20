"""DAG (Deep Adaptive Graph) baseline model.

Reproduction of Li et al., "Structured Landmark Detection via Topology-Adapting
Deep Graph Learning", ECCV 2020, applied to the ISBI-2015 cephalometric task
(19 landmarks) under this project's unified data/geometry (resize W=640, H=800).

Pipeline (paper Fig. 1 / §3):
    image --HRNet--> feature map H (D channels, at stride s)
    V0 = training mean shape, centred on the image
    GCN-global: graph signal -> GIN readout -> MLP -> 9 perspective params
                -> apply perspective transform to V0 -> V1        (coarse)
    GCN-local (x T): recompute graph signal at current coords
                     -> per-node 2D offset -> V_{t+1} = V_t + dV   (fine)

Graph signal per node f_i (paper §3.2):
    visual feature  p_i in R^D  : bilinear-interpolated from H at v_i
    shape feature   q_i in R^{2(N-1)} : displacement vectors to all other nodes
    f_i = concat(p_i, q_i)

Graph convolution (paper Eq. 1):
    f'_i = W1 f_i + sum_j e_ij W2 f_j
with a single learnable, image-shared adjacency E (N x N), init 1/N.

All coordinates inside the model are in NORMALISED space ([0,1] on both axes,
x/(W-1), y/(H-1)) for numerical stability; callers convert to/from resize-space
pixels at the boundary. `grid_sample` samples H at the normalised coords.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Backbone wrapper
# --------------------------------------------------------------------------- #
class HRNetFeature(nn.Module):
    """Wraps the reference `get_cls_net` HRNet-W18 and exposes a single visual
    feature map for interpolation.

    cls_hrnet's forward returns (y_list, y): y_list are the 4 multi-scale
    branch outputs (highest-res first), y is the classification-head fusion.
    We use the highest-resolution branch y_list[0] as the DAG feature map H
    (best spatial fidelity for landmark interpolation). Its channel count is
    discovered lazily on the first forward pass so we stay backbone-agnostic.
    """

    def __init__(self, get_cls_net, cfg, pretrained_ok=True):
        super().__init__()
        self.backbone = get_cls_net(cfg, is_train=True)
        self.out_channels = None  # filled on first forward / by probe_channels

    @torch.no_grad()
    def probe_channels(self, device, hw=(800, 640)):
        """Run one tiny dummy forward to discover the feature-map channel count
        WITHOUT needing real data. Used to build the GCN heads eagerly (before
        the optimizer is created) so their params are actually optimized."""
        was_training = self.training
        self.eval()
        dummy = torch.zeros(1, 3, hw[0], hw[1], device=device)
        _ = self.forward(dummy)
        if was_training:
            self.train()
        return self.out_channels

    def forward(self, x):
        out = self.backbone(x)
        if isinstance(out, (tuple, list)):
            y_list = out[0]
        else:
            y_list = out
        feat = y_list[0] if isinstance(y_list, (tuple, list)) else y_list
        if self.out_channels is None:
            self.out_channels = feat.shape[1]
        return feat


# --------------------------------------------------------------------------- #
# Graph convolution (paper Eq. 1) and residual GCN block
# --------------------------------------------------------------------------- #
class GraphConv(nn.Module):
    """f'_i = W1 f_i + sum_j e_ij W2 f_j   (E shared, passed in as adj)."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.w_self = nn.Linear(in_dim, out_dim)
        self.w_neigh = nn.Linear(in_dim, out_dim)

    def forward(self, f, adj):
        # f: (B, N, in_dim); adj: (N, N)
        neigh = torch.matmul(adj, f)              # (B, N, in_dim)  aggregate
        return self.w_self(f) + self.w_neigh(neigh)


class ResGCNBlock(nn.Module):
    """Residual GCN block (paper cites DeepGCNs [30]); GraphConv -> ReLU with a
    residual add when dims match."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.gc = GraphConv(in_dim, out_dim)
        self.act = nn.ReLU(inplace=True)
        self.proj = None if in_dim == out_dim else nn.Linear(in_dim, out_dim)

    def forward(self, f, adj):
        res = f if self.proj is None else self.proj(f)
        return self.act(self.gc(f, adj) + res)


class GCNStack(nn.Module):
    """N_blocks residual GCN blocks operating at a fixed hidden width, with an
    input projection from the graph-signal dim to hidden."""

    def __init__(self, in_dim, hidden, num_blocks):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList(
            [ResGCNBlock(hidden, hidden) for _ in range(num_blocks)])

    def forward(self, f, adj):
        h = F.relu(self.inp(f), inplace=True)
        feats = [h]
        for blk in self.blocks:
            h = blk(h, adj)
            feats.append(h)
        return h, feats  # final node feats + per-layer feats (for GIN readout)


# --------------------------------------------------------------------------- #
# The two cascaded GCN heads
# --------------------------------------------------------------------------- #
class GCNGlobal(nn.Module):
    """Predicts a single 3x3 perspective transform for the whole graph via a
    GIN-style readout (sum over nodes at every layer) + MLP (paper Eq. 3)."""

    def __init__(self, in_dim, hidden, num_blocks):
        super().__init__()
        self.gcn = GCNStack(in_dim, hidden, num_blocks)
        # READOUT concatenates summed node feats from input proj + each block
        readout_dim = hidden * (num_blocks + 1)
        self.mlp = nn.Sequential(
            nn.Linear(readout_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, 9))
        # init to identity perspective transform: last layer -> 0, bias = I(3x3)
        nn.init.zeros_(self.mlp[-1].weight)
        self.mlp[-1].bias.data = torch.tensor(
            [1., 0., 0., 0., 1., 0., 0., 0., 1.], dtype=torch.float32)

    def forward(self, f, adj):
        _, feats = self.gcn(f, adj)
        readout = torch.cat([layer.sum(dim=1) for layer in feats], dim=1)
        M = self.mlp(readout).view(-1, 3, 3)      # (B, 3, 3)
        return M


class GCNLocal(nn.Module):
    """Predicts a per-node 2D offset (paper Eq. 5). Last layer zero-init so the
    module starts as identity (dV = 0), giving a stable warm start."""

    def __init__(self, in_dim, hidden, num_blocks):
        super().__init__()
        self.gcn = GCNStack(in_dim, hidden, num_blocks)
        self.head = nn.Linear(hidden, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, f, adj):
        h, _ = self.gcn(f, adj)
        return self.head(h)                       # (B, N, 2) offset


# --------------------------------------------------------------------------- #
# Full DAG network
# --------------------------------------------------------------------------- #
def apply_perspective(coords, M):
    """coords: (B, N, 2) normalised; M: (B, 3, 3). Returns (B, N, 2) normalised.
    Homogeneous perspective warp with a safe denominator."""
    B, N, _ = coords.shape
    ones = torch.ones(B, N, 1, device=coords.device, dtype=coords.dtype)
    hom = torch.cat([coords, ones], dim=2)             # (B, N, 3)
    warped = torch.bmm(hom, M.transpose(1, 2))         # (B, N, 3)
    denom = warped[..., 2:3]
    denom = torch.where(denom.abs() < 1e-6,
                        torch.full_like(denom, 1e-6), denom)
    return warped[..., :2] / denom


def shape_feature(coords):
    """coords: (B, N, 2) -> flattened displacement vectors to all other nodes,
    (B, N, 2*(N-1))  (paper §3.2 q_i)."""
    B, N, _ = coords.shape
    diff = coords.unsqueeze(2) - coords.unsqueeze(1)   # (B, N, N, 2): v_i - v_j
    # for node i, drop the self entry j=i, flatten the remaining (N-1) vectors
    mask = ~torch.eye(N, dtype=torch.bool, device=coords.device)
    diff = diff[:, mask].view(B, N, N - 1, 2)
    return diff.reshape(B, N, 2 * (N - 1))


def sample_visual(feat_map, coords):
    """Bilinear-interpolate feat_map at normalised coords.
    feat_map: (B, D, h, w); coords: (B, N, 2) in [0,1] -> (B, N, D)."""
    B, D, h, w = feat_map.shape
    # grid_sample expects grid in [-1, 1], shape (B, H_out, W_out, 2) with (x, y)
    grid = coords * 2.0 - 1.0                           # [0,1] -> [-1,1]
    grid = grid.unsqueeze(1)                            # (B, 1, N, 2)
    sampled = F.grid_sample(feat_map, grid, mode='bilinear',
                            align_corners=True)         # (B, D, 1, N)
    return sampled.squeeze(2).permute(0, 2, 1).contiguous()  # (B, N, D)


class DAGNet(nn.Module):
    def __init__(self, get_cls_net, hrnet_cfg, num_kp=19, hidden=256,
                 num_blocks=4, local_iters=3, visual_dim=None,
                 use_shape_feature=True, connectivity="learned",
                 global_transform="perspective"):
        super().__init__()
        self.num_kp = num_kp
        self.local_iters = local_iters
        self.use_shape_feature = use_shape_feature
        self.connectivity = connectivity            # learned|uniform|self
        self.global_transform = global_transform    # perspective|affine
        self.backbone = HRNetFeature(get_cls_net, hrnet_cfg)
        # visual feature dim D; if unknown, lazily build heads on first forward
        self._visual_dim = visual_dim
        self.hidden = hidden
        self.num_blocks = num_blocks
        # learnable, image-shared adjacency, init 1/N (paper §3.3 / §4.2). Only
        # used when connectivity=='learned'; for uniform/self we use a fixed adj.
        self.adj = nn.Parameter(torch.full((num_kp, num_kp), 1.0 / num_kp))
        self.gcn_global = None
        self.gcn_local = None
        if visual_dim is not None:
            self._build_heads(visual_dim)

    def _signal_dim(self, visual_dim):
        return visual_dim + (2 * (self.num_kp - 1) if self.use_shape_feature else 0)

    def _build_heads(self, visual_dim):
        in_dim = self._signal_dim(visual_dim)         # p_i (+) q_i
        self.gcn_global = GCNGlobal(in_dim, self.hidden, self.num_blocks)
        self.gcn_local = GCNLocal(in_dim, self.hidden, self.num_blocks)
        self._visual_dim = visual_dim

    def build(self, device, input_hw=(800, 640)):
        """Eagerly build ALL trainable heads and move to `device`, so they exist
        BEFORE the optimizer is created and their params are actually optimized.

        This is the fix for the classic "lazy head after optimizer" trap: if the
        GCN heads were only created on the first forward (after Adam was already
        built over model.parameters()), those params would never be optimized —
        the model would run and loss would drop only via the backbone, while the
        graph heads stayed at their init. We probe the backbone's feature-map
        channel count with a tiny dummy forward (no data needed) and build the
        heads here. Returns self (chainable)."""
        self.to(device)
        if self.gcn_global is None:
            if self._visual_dim is not None:
                vd = self._visual_dim
            else:
                vd = self.backbone.probe_channels(device, hw=input_hw)
            self._build_heads(vd)
        self.to(device)
        return self

    def _get_adj(self, device):
        if self.connectivity == "self":
            return torch.eye(self.num_kp, device=device)
        if self.connectivity == "uniform":
            return torch.full((self.num_kp, self.num_kp), 1.0 / self.num_kp,
                              device=device)
        return self.adj                               # learned (default)

    def _graph_signal(self, feat_map, coords):
        vis = sample_visual(feat_map, coords)          # (B, N, D)
        if not self.use_shape_feature:
            return vis
        shp = shape_feature(coords)                    # (B, N, 2(N-1))
        return torch.cat([vis, shp], dim=2)

    def forward(self, x, init_coords):
        """x: (B, 3, H, W) image. init_coords: (B, N, 2) NORMALISED mean shape.
        Returns dict with 'V1' (after global) and 'Vt' (list incl. final) all
        NORMALISED (B, N, 2).

        NOTE: heads are normally built eagerly via build() before the optimizer.
        The lazy fallback below only triggers if forward() is somehow called
        first (e.g. probe_channels); build() guarantees params are optimized."""
        feat_map = self.backbone(x)
        if self.gcn_global is None:                    # lazy fallback (see build())
            self._build_heads(feat_map.shape[1])
            self.gcn_global = self.gcn_global.to(feat_map.device)
            self.gcn_local = self.gcn_local.to(feat_map.device)
        adj = self._get_adj(feat_map.device)

        coords = init_coords
        # ---- GCN-global: one global transform ----
        f0 = self._graph_signal(feat_map, coords)
        M = self.gcn_global(f0, adj)
        if self.global_transform == "affine":
            # zero the projective row's effect on w: force g=h=0, i=1 so the
            # transform reduces to affine (paper §8 ablation).
            M = M.clone()
            M[:, 2, 0] = 0.0
            M[:, 2, 1] = 0.0
            M[:, 2, 2] = 1.0
        V1 = apply_perspective(coords, M)
        # ---- GCN-local: T iterative refinements ----
        steps = [V1]
        coords = V1
        for _ in range(self.local_iters):
            f = self._graph_signal(feat_map, coords)
            dV = self.gcn_local(f, adj)
            coords = coords + dV
            steps.append(coords)
        return {"V1": V1, "steps": steps, "final": coords}


# --------------------------------------------------------------------------- #
# Losses (paper §3.4)
# --------------------------------------------------------------------------- #
def margin_l1_loss(pred, gt, margin):
    """L_global (Eq. 6): [ (1/N) sum |v1 - v| - m ]_+ , per-sample then mean.
    pred/gt: (B, N, 2) normalised coords."""
    per_sample = (pred - gt).abs().mean(dim=(1, 2))    # (B,)
    hinged = torch.clamp(per_sample - margin, min=0.0)
    return hinged.mean()


def l1_loss(pred, gt):
    """L_local (Eq. 7): mean |vT - v|."""
    return (pred - gt).abs().mean()
