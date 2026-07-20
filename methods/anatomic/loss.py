import torch
import torch.nn as nn

class AnatomicLoss(nn.Module):
    def __init__(self, R1, R2, resize_h, resize_w, num_kp):
        super(AnatomicLoss, self).__init__()
        self.R1 = R1
        self.R2 = R2
        self.H = resize_h
        self.W = resize_w
        self.num_kp = num_kp

        self.binaryLoss = nn.BCEWithLogitsLoss(reduction='mean')
        self.l1Loss = nn.L1Loss(reduction='mean')

    def forward(self, pred_maps, x_all, y_all):
        # pred_maps: (B, 3 * num_kp, H, W)
        # x_all: (B, num_kp) - horizontal coordinates in [0, W-1] (pixels)
        # y_all: (B, num_kp) - vertical coordinates in [0, H-1] (pixels)
        B = pred_maps.shape[0]
        device = pred_maps.device

        # Create coordinate grids
        grid_y, grid_x = torch.meshgrid(
            torch.arange(self.H, dtype=torch.float32, device=device),
            torch.arange(self.W, dtype=torch.float32, device=device),
            indexing='ij'
        ) # grid_y shape (H, W), grid_x shape (H, W)

        # Reshape coords to (B, num_kp, 1, 1)
        target_x = x_all.view(B, self.num_kp, 1, 1)
        target_y = y_all.view(B, self.num_kp, 1, 1)

        # Distances from all pixels to target landmark
        dx = target_x - grid_x.unsqueeze(0).unsqueeze(0) # shape (B, num_kp, H, W)
        dy = target_y - grid_y.unsqueeze(0).unsqueeze(0) # shape (B, num_kp, H, W)
        dist = torch.sqrt(dx ** 2 + dy ** 2)

        # Ground truth heatmap: 1 within radius R1, 0 otherwise
        target_hm = (dist <= self.R1).float()

        # Ground truth offsets: vertical (dy) and horizontal (dx) in pixels, normalized by R2
        target_offset_y = dy / self.R2 # vertical offset (row index offset)
        target_offset_x = dx / self.R2 # horizontal offset (col index offset)

        pred_hm = pred_maps[:, :self.num_kp, :, :]
        pred_offset_y = pred_maps[:, self.num_kp:2*self.num_kp, :, :]
        pred_offset_x = pred_maps[:, 2*self.num_kp:3*self.num_kp, :, :]

        # 1. Heatmap loss (BCE)
        loss_hm = 2.0 * self.binaryLoss(pred_hm, target_hm)

        # 2. Offset losses (L1, only within radius R1)
        mask = (target_hm > 0)
        if mask.any():
            loss_offset_y = self.l1Loss(pred_offset_y[mask], target_offset_y[mask])
            loss_offset_x = self.l1Loss(pred_offset_x[mask], target_offset_x[mask])
            loss_offset = loss_offset_y + loss_offset_x
        else:
            loss_offset = torch.tensor(0.0, device=device)

        loss = loss_hm + loss_offset
        return loss
