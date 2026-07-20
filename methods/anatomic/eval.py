"""Anatomic — standalone evaluation of a finished run.

    python -m methods.anatomic.eval --run-dir results/anatomic/seed0
"""

import os
import sys
import argparse

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import Config          # noqa: E402
from common import engine                 # noqa: E402
from train import AnatomicAdapter, NOTES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    engine.run_eval_only(AnatomicAdapter(), "anatomic", args.run_dir, Config, device, NOTES)


if __name__ == "__main__":
    main()
