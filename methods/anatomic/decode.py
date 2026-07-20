"""Regression-voting decode for the anatomic (Chen 2019 AFPF) baseline.

Faithful copy of the official decode used by the reproduction: sigmoid the
heatmap channels, read the offset maps, let the top-N high-probability pixels
vote (via their offset) for a landmark location, take the mode.
"""

import numpy as np
import torch


def regression_voting(pred_maps, R, num_kp, W, H):
    B, C, h_feat, w_feat = pred_maps.shape
    topN = int(R * R * 3.1415926)

    Pmap = torch.sigmoid(pred_maps[:, :num_kp, :, :]).detach()
    offset_y = (pred_maps[:, num_kp:2 * num_kp, :, :].detach() * R).round().long()
    offset_x = (pred_maps[:, 2 * num_kp:3 * num_kp, :, :].detach() * R).round().long()

    Pmap_flat = Pmap.view(B, num_kp, -1)
    offset_y_flat = offset_y.view(B, num_kp, -1) * W
    offset_x_flat = offset_x.view(B, num_kp, -1)

    topkP, indexs = torch.topk(Pmap_flat, topN, dim=2)
    predicted_coords = np.zeros((B, num_kp, 2), dtype=np.float32)

    for b in range(B):
        for k in range(num_kp):
            idx_bk = indexs[b, k]
            vote_pos = (offset_y_flat[b, k, idx_bk] + offset_x_flat[b, k, idx_bk]
                        + idx_bk).cpu().numpy().astype(int)
            valid_mask = (vote_pos >= 0) & (vote_pos < H * W)
            valid_votes = vote_pos[valid_mask]
            if len(valid_votes) > 0:
                max_flat_idx = np.argmax(np.bincount(valid_votes))
            else:
                max_flat_idx = int(idx_bk[0].item())
            predicted_coords[b, k] = [float(max_flat_idx % W), float(max_flat_idx // W)]

    return predicted_coords
