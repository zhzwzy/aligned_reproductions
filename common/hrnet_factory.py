"""Self-contained HRNet-W18 factory for the DAG baseline.

Vendors the reference `cls_hrnet.get_cls_net` (in common/backbones/cls_hrnet.py)
and the HRNet-W18-C stage config, so DAG needs NO external repo. Optionally loads
local ImageNet-pretrained W18 weights if Config.hrnet_w18_pretrained points to a
valid .pth; otherwise it random-inits and prints a clear warning (weaker but
runnable baseline).
"""

import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_BACKBONES = os.path.join(_HERE, "backbones")
if _BACKBONES not in sys.path:
    sys.path.insert(0, _BACKBONES)

from cls_hrnet import get_cls_net       # noqa: E402  (vendored)


def hrnet_w18_cfg():
    """Full HRNet-W18-C stage configuration (channels [18,36,72,144])."""
    return {
        "MODEL": {
            "EXTRA": {
                "STAGE1": {"NUM_MODULES": 1, "NUM_BRANCHES": 1, "BLOCK": "BOTTLENECK",
                           "NUM_BLOCKS": [4], "NUM_CHANNELS": [64], "FUSE_METHOD": "SUM"},
                "STAGE2": {"NUM_MODULES": 1, "NUM_BRANCHES": 2, "BLOCK": "BASIC",
                           "NUM_BLOCKS": [4, 4], "NUM_CHANNELS": [18, 36], "FUSE_METHOD": "SUM"},
                "STAGE3": {"NUM_MODULES": 4, "NUM_BRANCHES": 3, "BLOCK": "BASIC",
                           "NUM_BLOCKS": [4, 4, 4], "NUM_CHANNELS": [18, 36, 72], "FUSE_METHOD": "SUM"},
                "STAGE4": {"NUM_MODULES": 3, "NUM_BRANCHES": 4, "BLOCK": "BASIC",
                           "NUM_BLOCKS": [4, 4, 4, 4], "NUM_CHANNELS": [18, 36, 72, 144],
                           "FUSE_METHOD": "SUM"},
            },
            "PRETRAINED": "",
        },
    }


def build_hrnet_w18(pretrained_path=""):
    """Return an HRNet-W18 backbone; load `pretrained_path` if it exists."""
    cfg = hrnet_w18_cfg()
    net = get_cls_net(cfg, is_train=True)
    if pretrained_path and os.path.isfile(pretrained_path):
        pre = torch.load(pretrained_path, map_location="cpu", weights_only=True)
        bsd = net.state_dict()
        matched = {k: v for k, v in pre.items()
                   if k in bsd and bsd[k].shape == v.shape}
        bsd.update(matched)
        net.load_state_dict(bsd)
        print(f"[dag] HRNet-W18 loaded pretrained: matched {len(matched)}/{len(bsd)} tensors",
              flush=True)
    else:
        print("[dag][WARN] no HRNet-W18 pretrained weights found "
              f"(path='{pretrained_path}'); backbone is RANDOMLY INITIALISED "
              "(weaker baseline). Set Config.hrnet_w18_pretrained to a .pth to fix.",
              flush=True)
    return net, cfg
