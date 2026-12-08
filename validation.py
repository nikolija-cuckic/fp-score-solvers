# Fixed validation set for early stopping. Because the exact score is known, early
# stopping can use the true score error instead of the training loss.
# The set is drawn once on the CPU from val_seed, saved as
# early_stopping_test_d{d}.pt and shared by all methods and members at that dimension.

from __future__ import annotations

import os
from pathlib import Path

import torch

from metrics import relative_l2_score_error
from problem import OUProblem, sample_times


def validation_set_path(cfg) -> Path:
    return Path(cfg.out_dir) / "validation" / f"early_stopping_test_d{cfg.d}.pt"


# Returns (x, t) on device, loading the cached file if it matches the config
def get_validation_set(cfg, device):
    path = validation_set_path(cfg)

    if path.exists():
        try:
            blob = torch.load(path, map_location="cpu")
            if (
                blob.get("d") == cfg.d
                and blob.get("val_seed") == cfg.val_seed
                and blob.get("n") == cfg.es_n_val
            ):
                return blob["x"].to(device), blob["t"].to(device)
        except Exception:
            # Corrupt or partially written file, rebuild it
            pass

    prob_cpu = OUProblem(d=cfg.d, seed=cfg.sigma_seed, dtype=cfg.torch_dtype, device="cpu")
    g = torch.Generator().manual_seed(cfg.val_seed)
    t = sample_times(
        cfg.es_n_val, cfg.t_min, cfg.T, device="cpu", dtype=cfg.torch_dtype, generator=g
    )
    x = prob_cpu.sample_marginal(t, generator=g)

    # Write to a temp file and rename, so two processes running in parallel never see
    # a half written file
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    torch.save(
        {
            "x": x, "t": t, "d": cfg.d, "val_seed": cfg.val_seed,
            "n": cfg.es_n_val, "t_min": cfg.t_min, "T": cfg.T,
        },
        tmp,
    )
    os.replace(tmp, path)

    return x.to(device), t.to(device)


# Relative L2 score error of one model on the validation set
@torch.no_grad()
def validation_error(model, problem, x_val, t_val) -> float:
    was_training = model.training
    model.eval()
    pred = model(x_val, t_val)
    err = float(relative_l2_score_error(pred, x_val, t_val, problem))
    if was_training:
        model.train()
    return err
