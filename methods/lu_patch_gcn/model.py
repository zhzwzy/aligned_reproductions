"""The complete PyramidGCN model -- paper Section III (assembly).

Pipeline per refinement iteration:
    positions -> pyramid.sample_patches -> modified ResNet34 -> feature map E
    -> attention.spatialize (eq 3-4) -> node feature F (L x M*256*3)
    -> gcn.GCNHead (eq 5) -> per-landmark 2-D offset in the patch frame
    -> invert the per-patch rotation/scale -> offset in image coords
    -> returned to the caller, which does x_hat <- x_hat + offset.

Modified ResNet34 (paper Section III.B):
    * input is monochrome; the first conv takes the SECOND-channel weights of the
      ImageNet-pretrained conv1 (paper: "the weights of the second channel in the
      first convolutional layer are chosen").
    * conv1 stride 2 -> 1.
    * layer4 and the fully connected layer are discarded.
    * output feature map E has size 256 x 8 x 8 for a 64 x 64 input patch.
"""

import torch
import torch.nn as nn
import torchvision.models.resnet as resnet_mod

import attention as attn
import pyramid as pyr_mod
from gcn import GCNHead


class ModifiedResNet34(resnet_mod.ResNet):
    """ResNet34 truncated after layer3, monochrome input, stride-1 stem."""

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x                                    # (B, 256, 8, 8) for 64x64 input

    def patch_for_monochrome(self):
        """Apply the paper's structural edits to a pretrained ResNet34."""
        conv1_weight = self.conv1.weight            # (64, 3, 7, 7)
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=1, padding=3, bias=False)
        with torch.no_grad():
            # take the SECOND input channel (index 1) of the pretrained kernel
            self.conv1.weight.copy_(conv1_weight[:, [1], :, :])
        self.layer4 = nn.Identity()
        self.fc = nn.Identity()


def _build_backbone(pretrained=True):
    model = ModifiedResNet34(resnet_mod.BasicBlock, [3, 4, 6, 3])
    if pretrained:
        weights_enum = getattr(resnet_mod, "ResNet34_Weights", None)
        if weights_enum is not None:
            state = resnet_mod.resnet34(weights=weights_enum.DEFAULT).state_dict()
        else:  # older torchvision
            state = resnet_mod.resnet34(pretrained=True).state_dict()
        model.load_state_dict(state)
    model.patch_for_monochrome()
    return model


class PyramidGCN(nn.Module):
    """Multiscale patch-based GCN landmark localizer (single iteration = one forward).

    forward(pyr, positions, train) returns the per-landmark image-coordinate
    offset for the current estimate. The caller runs this repeatedly
    (10x train / 3x inference) and accumulates x_hat <- x_hat + offset.
    """

    def __init__(self, levels=6, num_landmarks=19, patch_size=64,
                 pretrained=True, aug_rot_deg=15.0, aug_scale=(0.95, 1.05)):
        super().__init__()
        self.levels = levels
        self.num_landmarks = num_landmarks
        self.patch_size = patch_size
        self.aug_rot_deg = aug_rot_deg
        self.aug_scale = tuple(aug_scale)
        self.backbone = _build_backbone(pretrained=pretrained)
        # node feature dim = levels * channels(256) * 3-vector
        self.node_dim = levels * 256 * 3
        self.gcn = GCNHead(self.node_dim, num_landmarks=num_landmarks)

    def forward(self, pyramid, positions, train=False):
        """
        pyramid:   list of `levels` tensors (N, 1, H_l, W_l) from build_pyramid.
        positions: (N, L, 2) current landmark estimates (normalized coords).
        Returns:   (N, L, 2) offset in the same normalized image coordinates.
        """
        N, L = positions.shape[0], positions.shape[1]
        patches, Rs, scales = pyr_mod.sample_patches(
            pyramid, positions, size=self.patch_size, augment=train,
            rot_deg=self.aug_rot_deg, scale_range=self.aug_scale)
        # patches: (N, L, levels, size, size) -> batch through the backbone
        batched = patches.view(N * L * self.levels, 1, self.patch_size, self.patch_size)
        E = self.backbone(batched)                              # (N*L*levels, 256, 8, 8)

        F_nodes = attn.spatialize(E)                            # (N*L*levels, 256, 3)
        # regroup into per-landmark node features: (N, L, levels*256*3)
        F_nodes = F_nodes.view(N, L, self.levels, 256, 3)
        F_nodes = F_nodes.reshape(N, L, self.node_dim)

        offset = self.gcn(F_nodes)                              # (N, L, 2) in patch frame
        # invert per-patch rotation/scale: image_offset = offset @ (R^T / scale)
        offset = offset.unsqueeze(2)                            # (N, L, 1, 2)
        image_offset = torch.matmul(offset, Rs.transpose(2, 3) / scales.clamp_min(1e-6))
        return image_offset.view(N, L, 2)


def load_model(levels=6, num_landmarks=19, patch_size=64, device=None,
               pretrained=True, aug_rot_deg=15.0, aug_scale=(0.95, 1.05)):
    model = PyramidGCN(levels=levels, num_landmarks=num_landmarks,
                       patch_size=patch_size, pretrained=pretrained,
                       aug_rot_deg=aug_rot_deg, aug_scale=aug_scale)
    if device is not None:
        model = model.to(device)
    return model
