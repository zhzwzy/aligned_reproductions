import os
import sys
import numpy as np
import torch
import torch.distributions as distributions
import torch.nn as nn
class EasyDict(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)
    def __setattr__(self, name, value):
        self[name] = value

# Allow imports from the local folders
_HERE = os.path.dirname(os.path.abspath(__file__))
_LAYERS = os.path.join(_HERE, "layers")
if _LAYERS not in sys.path:
    sys.path.insert(0, _LAYERS)

from layers.integral import Softmax_Integral
from layers.real_nvp import RealNVP
from layers.resnet import ResNet
from layers.fpn_neck import FPN_neck_hm, FPNHead

def nets():
    return nn.Sequential(nn.Linear(2, 64), nn.LeakyReLU(), nn.Linear(64, 64), nn.LeakyReLU(), nn.Linear(64, 2),
                         nn.Tanh())

def nett():
    return nn.Sequential(nn.Linear(2, 64), nn.LeakyReLU(), nn.Linear(64, 64), nn.LeakyReLU(), nn.Linear(64, 2))

class Linear(nn.Module):
    def __init__(self, in_channel, out_channel, bias=True, norm=True):
        super(Linear, self).__init__()
        self.bias = bias
        self.norm = norm
        self.linear = nn.Linear(in_channel, out_channel, bias)
        nn.init.xavier_uniform_(self.linear.weight, gain=0.01)

    def forward(self, x):
        y = x.matmul(self.linear.weight.t())
        if self.norm:
            x_norm = torch.norm(x, dim=1, keepdim=True)
            y = y / x_norm
        if self.bias:
            y = y + self.linear.bias
        return y

class HeatmapNFR(nn.Module):
    def __init__(self, num_joints=19, resnet_type=18, img_size=(512, 512), hm_size=(128, 128), num_fc_filters=[-1], hidden_list=-1):
        super(HeatmapNFR, self).__init__()
        self.num_joints = num_joints
        self.height_dim, self.width_dim = img_size
        self.hm_height_dim, self.hm_width_dim = hm_size
        self.fc_dim = num_fc_filters
        self.hidden_list = hidden_list

        self.preact = ResNet(f"resnet{resnet_type}")

        # Imagenet pretrain model loading
        import torchvision.models as tm
        resnet_name = f"resnet{resnet_type}"
        # We load pretrained model dynamically
        x = getattr(tm, resnet_name)(pretrained=True)

        self.feature_channel = 512 if resnet_type in [18, 34] else 2048
        self.decoder_feature_channel = [64, 128, 256, 512] if resnet_type in [18, 34] else [256, 512, 1024, 2048]

        self.fcs, out_channel = self._make_fc_layer()
        self.neck = FPN_neck_hm(
            in_channels=self.decoder_feature_channel,
            out_channels=self.decoder_feature_channel[0],
            num_outs=4,
        )
        self.head = FPNHead(
            feature_strides=(4, 8, 16, 32),
            in_channels=[self.decoder_feature_channel[0]] * 4,
            channels=128,
            num_classes=self.num_joints,
            norm_cfg=dict(type='BN', requires_grad=True)
        )

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc_sigma = Linear(out_channel, self.num_joints * 2, norm=False)
        self.integral_hm = Softmax_Integral(num_pts=self.num_joints, hm_width=self.hm_width_dim, hm_height=self.hm_height_dim)

        self.fc_layers = [self.fc_sigma]
        prior = distributions.MultivariateNormal(torch.zeros(2), torch.eye(2))
        masks = torch.from_numpy(np.array([[0, 1], [1, 0]] * 3).astype(np.float32))
        self.flow = RealNVP(nets, nett, masks, prior)

        # Load weights
        model_state = self.preact.state_dict()
        state = {k: v for k, v in x.state_dict().items()
                 if k in self.preact.state_dict() and v.size() == self.preact.state_dict()[k].size()}
        model_state.update(state)
        self.preact.load_state_dict(model_state)

    def _make_fc_layer(self):
        fc_layers = []
        num_deconv = len(self.fc_dim)
        input_channel = self.feature_channel
        for i in range(num_deconv):
            if self.fc_dim[i] > 0:
                fc = nn.Linear(input_channel, self.fc_dim[i])
                bn = nn.BatchNorm1d(self.fc_dim[i])
                fc_layers.append(fc)
                fc_layers.append(bn)
                fc_layers.append(nn.ReLU(inplace=True))
                input_channel = self.fc_dim[i]
            else:
                fc_layers.append(nn.Identity())
        return nn.Sequential(*fc_layers), input_channel

    def _initialize(self):
        for m in self.fcs:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
        for m in self.fc_layers:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)

    def forward(self, x, target_uv=None):
        BATCH_SIZE = x.shape[0]
        feats = self.preact.forward_feat(x)
        feats_for_sigma = self.avg_pool(feats[-1]).reshape(BATCH_SIZE, -1)
        feats = self.neck(feats)
        output_hm = self.head(feats)
        out_coord = self.integral_hm(output_hm)
        out_sigma = self.fc_sigma(feats_for_sigma).reshape(BATCH_SIZE, self.num_joints, -1)

        pred_pts = out_coord.reshape(BATCH_SIZE, self.num_joints, 2)
        sigma = out_sigma.reshape(BATCH_SIZE, self.num_joints, -1).sigmoid()
        scores = 1 - sigma
        scores = torch.mean(scores, dim=2, keepdim=True)

        if self.training and target_uv is not None:
            gt_uv = target_uv.reshape(pred_pts.shape)
            bar_mu = (pred_pts - gt_uv) / sigma
            log_phi = self.flow.log_prob(bar_mu.reshape(-1, 2)).reshape(BATCH_SIZE, self.num_joints, 1)
            nf_loss = torch.log(sigma) - log_phi
        else:
            nf_loss = None

        output = EasyDict(
            pred_pts=pred_pts,
            heatmap=output_hm,
            sigma=sigma,
            maxvals=scores.float(),
            nf_loss=nf_loss
        )
        return output
