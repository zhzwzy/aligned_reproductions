"""Residual Log-likelihood Estimation loss for the NFDP baseline (faithful copy
of the official RLELoss used by the reproduction)."""

import math

import torch


class RLELoss(torch.nn.Module):
    def __init__(self, size_average=True, residual=True):
        super().__init__()
        self.residual = residual
        self.size_average = size_average
        self.amp = 1.0 / math.sqrt(2 * math.pi)

    def logQ(self, gt_uv, pred_jts, sigma):
        return torch.log(sigma / self.amp) + torch.abs(gt_uv - pred_jts) / (
            (math.sqrt(2) * sigma) + 1e-9)

    def forward(self, output, labels):
        nf_loss = output.nf_loss
        pred_jts = output.pred_pts
        sigma = output.sigma
        target_uv = labels["target_uv"].reshape(pred_jts.shape)
        gt_uv_weight = labels["target_uv_weight"].reshape(pred_jts.shape)

        nf_loss = nf_loss * gt_uv_weight[:, :, :1]
        if self.residual:
            Q_logprob = self.logQ(target_uv, pred_jts, sigma) * gt_uv_weight
            loss = nf_loss + Q_logprob

        if self.size_average and gt_uv_weight.sum() > 0:
            return loss.sum() / len(loss)
        return loss.sum()
