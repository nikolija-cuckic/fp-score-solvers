# Shared runner used by the scripts in experiments/: trains an ensemble, evaluates it
# and writes the per run figures. On two GPUs, for example:
#
# python -m experiments.run_sm --d 50 --device cuda:0 &
# python -m experiments.run_ssm --d 50 --device cuda:0 &
# python -m experiments.run_scorepinn --d 50 --device cuda:1 &
#
# Score-PINN gets its own GPU because it is by far the most expensive method.

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from config import Config, environment_info, set_all_seeds
from ensemble import (
    load_all_histories, load_ensemble, members_present, run_dir, train_ensemble,
)
from evaluate import evaluate_ensemble
from losses import get_loss
from models import build_model
from problem import OUProblem
from train import estimate_step_time


def setup_device(cfg: Config) -> torch.device:
    if cfg.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"config requests {cfg.device} but CUDA is not available. "
                f"Pass --device cpu to run on the CPU."
            )
        index = int(cfg.device.split(":")[1]) if ":" in cfg.device else 0
        n = torch.cuda.device_count()
        if index >= n:
            raise RuntimeError(
                f"config requests {cfg.device} but only {n} CUDA device(s) are visible."
            )
        torch.cuda.set_device(index)
    return torch.device(cfg.device)


# Estimates the cost of the run from a few timed steps
def project_sweep_cost(cfg: Config, problem, loss_fn) -> dict:
    set_all_seeds(cfg.base_seed)
    model = build_model(cfg, device=cfg.device)
    sec_per_step = estimate_step_time(model, problem, cfg, loss_fn)

    per_member_s = sec_per_step * cfg.n_epochs
    per_run_s = per_member_s * cfg.n_ensemble
    return {
        "sec_per_step": sec_per_step,
        "hours_per_member": per_member_s / 3600.0,
        "hours_this_run": per_run_s / 3600.0,
    }


def run(cfg: Config, pilot_only: bool = False, verbose: bool = True) -> dict:
    device = setup_device(cfg)
    cfg.resolve()

    problem = OUProblem(d=cfg.d, seed=cfg.sigma_seed, dtype=cfg.torch_dtype, device=device)
    loss_fn = get_loss(cfg.method)

    if verbose:
        env = environment_info()
        print(f"=== {cfg.run_name} ===")
        print(
            f"method={cfg.method} d={cfg.d} M={cfg.n_ensemble} "
            f"hard_constraint={cfg.hard_constraint}"
        )
        print(
            f"device={cfg.device} ({env['gpu']}) torch={env['torch']} "
            f"commit={env['git_commit']}"
        )

    cost = project_sweep_cost(cfg, problem, loss_fn)
    if verbose:
        print(
            f"pilot: {cost['sec_per_step'] * 1000:.1f} ms/step -> "
            f"{cost['hours_per_member']:.2f} h/member, "
            f"{cost['hours_this_run']:.2f} h for this run "
            f"({cfg.n_ensemble} members)"
        )

    if pilot_only:
        return {"run_name": cfg.run_name, "cost_projection": cost}

    t0 = time.time()
    train_ensemble(problem, cfg, loss_fn, verbose=verbose)
    train_s = time.time() - t0

    out = run_dir(cfg)

    # Evaluate only when all members exist. Otherwise evaluation.json is not written,
    # so the run counts as unfinished and a later session can continue it.
    present = members_present(cfg)
    if len(present) < cfg.n_ensemble:
        missing_from = len(present)
        print(
            f"[{cfg.run_name}] {len(present)}/{cfg.n_ensemble} members trained so far. "
            f"Evaluation deferred until the ensemble is complete - re-run with "
            f"member_start={missing_from} (e.g. --member-start {missing_from}) to "
            f"train the rest."
        )
        return {
            "run_name": cfg.run_name, "incomplete": True,
            "members_done": len(present), "n_ensemble": cfg.n_ensemble,
        }

    members = load_ensemble(cfg)
    histories, val_histories = load_all_histories(cfg)

    summary = evaluate_ensemble(members, problem, cfg, verbose=verbose)
    summary["train_seconds"] = train_s
    summary["cost_projection"] = cost
    summary["environment"] = environment_info()
    summary["iters_per_sec"] = _iters_per_sec(histories)

    with open(out / "evaluation.json", "w") as f:
        json.dump(summary, f, indent=2)

    # A plotting error should not fail a finished run
    try:
        from plot import plot_training_curves, plot_validation_curves
        plot_training_curves(histories, cfg)
        if any(vh for vh in val_histories):
            plot_validation_curves(val_histories, cfg)
    except Exception as e:
        print(f"warning: could not write per-run figure: {e}")

    if verbose:
        ips = summary["iters_per_sec"]
        print(
            f"[{cfg.run_name}] total training {train_s / 60:.1f} min; "
            f"{ips:.0f} it/s per member; artefacts in {Path(out)}"
        )

    return summary


# Mean optimiser steps per second over members, read from their training logs
def _iters_per_sec(histories) -> float:
    rates = []
    for h in histories:
        if not h:
            continue
        last = h[-1]
        step, elapsed = last.get("step", 0), last.get("elapsed_s", 0.0)
        if elapsed and step:
            rates.append(step / elapsed)
    return float(sum(rates) / len(rates)) if rates else float("nan")
