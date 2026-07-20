"""Shared train/eval engine for the aligned baselines.

Every aligned method (DAG, FARNet, NFDP, anatomic) plugs a small adapter into
this engine so the training loop, checkpointing, evaluation and the unified
output schema are written once. The adapter provides:

    build_model(cfg, device)            -> nn.Module
    build_optimizer(model, mcfg)        -> (optimizer, scheduler_or_None)
    make_loaders(cfg, mcfg)             -> (train_loader, test1_loader, test2_loader)
    train_step(model, batch, device, mcfg) -> scalar loss tensor
    predict_px(model, batch, device, mcfg) -> (coords_px (B,N,2), ratio_w, ratio_h,
                                               gt_x, gt_y, names)  for metrics

`coords_px` are in the space whose (ratio_w, ratio_h) map them back to original
pixels -- consistent with common/metrics.py.
"""

import os

import numpy as np
import torch

from . import io_utils
from .metrics import ErrorAccumulator


def _evaluate(adapter, model, loader, cfg, device, mcfg):
    model.eval()
    acc = ErrorAccumulator(cfg.PIXEL_TO_MM)
    with torch.no_grad():
        for batch in loader:
            coords_px, rw, rh, gt_x, gt_y, names = adapter.predict_px(
                model, batch, device, mcfg)
            coords_px = np.asarray(coords_px)
            B = coords_px.shape[0]
            for b in range(B):
                acc.add(names[b], coords_px[b],
                        np.asarray(gt_x[b]), np.asarray(gt_y[b]),
                        float(rw[b]), float(rh[b]))
    return acc


def run_training(adapter, method, mcfg, cfg, run_dir, seed, epochs, device,
                 implementation_notes):
    io_utils.set_seed(seed)
    os.makedirs(os.path.join(run_dir, "model"), exist_ok=True)

    train_loader, test1_loader, test2_loader = adapter.make_loaders(cfg, mcfg)
    model = adapter.build_model(cfg, device).to(device)
    optimizer, scheduler = adapter.build_optimizer(model, mcfg)
    eval_interval = int(mcfg.get("eval_interval", 1))
    grad_clip = float(mcfg.get("grad_clip_norm", 0.0))

    best_mre = 1e9
    best_path = os.path.join(run_dir, "model", "best.pth")
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        n = 0
        for batch in train_loader:
            optimizer.zero_grad()
            loss = adapter.train_step(model, batch, device, mcfg)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            running += float(loss.detach())
            n += 1
        if scheduler is not None:
            scheduler.step()
        tr_loss = running / max(1, n)

        rec = {"epoch": epoch, "train_loss": tr_loss,
               "lr": optimizer.param_groups[0]["lr"]}
        if epoch % eval_interval == 0 or epoch == epochs:
            m1 = _evaluate(adapter, model, test1_loader, cfg, device, mcfg).summary()
            rec["test1"] = m1
            if m1["mre"] < best_mre:
                best_mre = m1["mre"]
                torch.save(model.state_dict(), best_path)
                rec["is_best"] = True
        history.append(rec)
        io_utils.save_json(os.path.join(run_dir, "metrics.json"),
                           {"method": method, "seed": seed, "history": history,
                            "best_mre": best_mre})
        msg = f"[{method}|seed{seed}] ep{epoch:3d} loss {tr_loss:.4f}"
        if "test1" in rec:
            msg += f" | test1 MRE {rec['test1']['mre']:.3f} SDR2 {rec['test1']['sdr']['2.0']:.2f}"
        print(msg, flush=True)

    # freeze config snapshot
    snap = dict(mcfg)
    snap.update({"_seed": seed, "_epochs": epochs, "_best_mre": best_mre,
                 "_config": cfg.snapshot()})
    io_utils.save_json(os.path.join(run_dir, "config_snapshot.json"), snap)

    # final evaluation on best checkpoint
    if os.path.isfile(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
    return finalize(adapter, method, model, cfg, device, mcfg, run_dir,
                    seed, best_mre, test1_loader, test2_loader,
                    implementation_notes)


def finalize(adapter, method, model, cfg, device, mcfg, run_dir, seed, best_mre,
             test1_loader, test2_loader, implementation_notes):
    acc1 = _evaluate(adapter, model, test1_loader, cfg, device, mcfg)
    acc2 = _evaluate(adapter, model, test2_loader, cfg, device, mcfg)
    io_utils.write_per_image_csv(
        os.path.join(run_dir, "per_image_errors_test1.csv"), acc1.per_image_rows())
    io_utils.write_per_image_csv(
        os.path.join(run_dir, "per_image_errors_test2.csv"), acc2.per_image_rows())
    final = io_utils.build_final_metrics(method, seed, best_mre,
                                         acc1.summary(), acc2.summary(),
                                         implementation_notes)
    io_utils.save_json(os.path.join(run_dir, "final_metrics.json"), final)
    print(f"[{method}|seed{seed}] DONE  test1 MRE {final['test1']['mre']:.3f}  "
          f"test2 MRE {final['test2']['mre']:.3f}", flush=True)
    return final


def run_eval_only(adapter, method, run_dir, cfg, device, implementation_notes):
    """Rebuild from config_snapshot.json + best.pth and re-score test1/test2."""
    mcfg = io_utils.load_json_config(os.path.join(run_dir, "config_snapshot.json"))
    seed = mcfg.get("_seed", 0)
    best_mre = mcfg.get("_best_mre", 0.0)
    _, test1_loader, test2_loader = adapter.make_loaders(cfg, mcfg)
    model = adapter.build_model(cfg, device).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "model", "best.pth"),
                                     map_location=device))
    return finalize(adapter, method, model, cfg, device, mcfg, run_dir, seed,
                    best_mre, test1_loader, test2_loader, implementation_notes)
