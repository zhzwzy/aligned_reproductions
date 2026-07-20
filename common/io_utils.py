"""Shared I/O helpers: seeding, JSON config loading, unified run outputs.

Unified run directory layout (identical schema to the main model, so baseline
numbers drop straight into the comparison tables):

    results/<method>/<run_name>/
      model/best.pth
      metrics.json                 # per-epoch history + best_mre (progress log)
      final_metrics.json           # final schema (build_final_metrics)
      per_image_errors_test1.csv
      per_image_errors_test2.csv
      config_snapshot.json         # frozen effective config for this run
"""

import os
import csv
import json
import random

import numpy as np


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def load_json_config(path):
    with open(path) as f:
        return json.load(f)


def write_per_image_csv(path, rows):
    if not rows:
        with open(path, "w", newline="") as f:
            f.write("")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def build_final_metrics(method, seed, best_mre, test1_summary, test2_summary,
                        implementation_notes):
    return {
        "method": method,
        "seed": seed,
        "best_mre": float(best_mre),
        "test1": test1_summary,
        "test2": test2_summary,
        "implementation_notes": list(implementation_notes),
    }


def save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def compute_mean_shape(cfg, csv_file):
    """Training mean landmark shape in NORMALISED [0,1] coords, re-centred on the
    image centre. DAG initialises its graph with this (paper 3.1)."""
    import pandas as pd
    df = pd.read_csv(csv_file)
    N = cfg.landmarkNum
    coords = df.iloc[:, 1:N * 2 + 1].values.astype(float).reshape(len(df), N, 2)
    ow = cfg.original_w or coords[..., 0].max()
    oh = cfg.original_h or coords[..., 1].max()
    norm = coords / np.array([ow, oh])
    mean_norm = norm.mean(axis=0)
    mean_norm = mean_norm - mean_norm.mean(axis=0) + 0.5
    return mean_norm.astype(np.float32)      # (N, 2) in [0,1]
