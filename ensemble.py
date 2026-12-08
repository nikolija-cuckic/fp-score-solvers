# Deep ensemble (Lakshminarayanan et al., 2017): M networks trained independently
# from different random initialisations. Member m uses seed base_seed + m, set
# before the model is built, so it also sees its own stream of training points.

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from config import set_all_seeds
from models import build_model, count_parameters
from train import train_model
from validation import get_validation_set


def run_dir(cfg) -> Path:
    p = Path(cfg.out_dir) / "checkpoints" / cfg.run_name
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load_json(path):
    if Path(path).exists():
        with open(path) as f:
            return json.load(f)
    return []


def members_present(cfg):
    out = run_dir(cfg)
    return [m for m in range(cfg.n_ensemble) if (out / f"member_{m}.pt").exists()]


# Histories of all members, including ones trained in an earlier session
def load_all_histories(cfg):
    out = run_dir(cfg)
    histories = [_load_json(out / f"history_{m}.json") for m in range(cfg.n_ensemble)]
    val_histories = [
        _load_json(out / f"val_history_{m}.json") for m in range(cfg.n_ensemble)
    ]
    return histories, val_histories


# Trains members in [member_start, member_stop) and saves each one to disk.
# Members whose checkpoint already exists are loaded instead of retrained.
def train_ensemble(problem, cfg, loss_fn, verbose: bool = True):
    out = run_dir(cfg)
    cfg.to_json(out / "config.json")

    # The same validation points for every member at this dimension
    val_set = get_validation_set(cfg, cfg.device) if cfg.early_stopping else None

    members, histories, val_histories = [], [], []

    stop = cfg.member_stop if cfg.member_stop and cfg.member_stop > 0 else cfg.n_ensemble
    stop = min(stop, cfg.n_ensemble)
    for m in range(max(0, cfg.member_start), stop):
        ckpt_path = out / f"member_{m}.pt"

        if ckpt_path.exists():
            try:
                cached = build_model(cfg, device=cfg.device)
                cached.load_state_dict(
                    torch.load(ckpt_path, map_location=cfg.device)["state_dict"]
                )
                cached.eval()
                members.append(cached)
                histories.append(_load_json(out / f"history_{m}.json"))
                val_histories.append(_load_json(out / f"val_history_{m}.json"))
                if verbose:
                    print(f"[{cfg.run_name}] member {m} already trained - loaded from cache")
                continue
            except Exception as e:
                if verbose:
                    print(f"[{cfg.run_name}] member {m} cache unreadable ({e}); retraining")

        seed = cfg.member_seed(m)

        set_all_seeds(seed)
        model = build_model(cfg, device=cfg.device)

        if verbose:
            print(
                f"[{cfg.run_name}] member {m + 1}/{cfg.n_ensemble} "
                f"| seed {seed} | device {cfg.device} "
                f"| {count_parameters(model):,} parameters"
            )

        t0 = time.time()
        model, history, val_history = train_model(
            model, problem, cfg, loss_fn, val_set=val_set
        )
        runtime = time.time() - t0

        model.eval()
        members.append(model)
        histories.append(history)
        val_histories.append(val_history)

        # The last entry of val_history is the early stopping summary
        summary = val_history[-1] if val_history and val_history[-1].get("summary") else {}

        torch.save(
            {
                "state_dict": model.state_dict(),
                "member": m,
                "seed": seed,
                "method": cfg.method,
                "d": cfg.d,
                "hard_constraint": cfg.hard_constraint,
                "runtime_s": runtime,
                "final_loss": history[-1]["loss"] if history else None,
                "best_val_rel_l2": summary.get("best_val_rel_l2"),
                "best_step": summary.get("best_step"),
                "stopped_early": summary.get("stopped_early", False),
                "total_steps": summary.get("total_steps"),
            },
            out / f"member_{m}.pt",
        )

        with open(out / f"history_{m}.json", "w") as f:
            json.dump(history, f, indent=2)

        with open(out / f"val_history_{m}.json", "w") as f:
            json.dump(val_history, f, indent=2)

        if verbose:
            final = history[-1]["loss"] if history else float("nan")
            if summary:
                tag = "stopped early" if summary.get("stopped_early") else "ran full"
                print(
                    f"[{cfg.run_name}] member {m + 1} done | {runtime:.1f} s "
                    f"| {tag} at step {summary.get('total_steps')} "
                    f"| best val rel-L2 {summary.get('best_val_rel_l2'):.4e} "
                    f"(step {summary.get('best_step')})"
                )
            else:
                print(
                    f"[{cfg.run_name}] member {m + 1} done "
                    f"| {runtime:.1f} s | final loss {final:.4e}"
                )

    return members, histories, val_histories


def load_ensemble(cfg):
    out = run_dir(cfg)
    members = []
    for m in range(cfg.n_ensemble):
        path = out / f"member_{m}.pt"
        if not path.exists():
            raise FileNotFoundError(
                f"missing checkpoint {path}. Expected {cfg.n_ensemble} members for run "
                f"'{cfg.run_name}'; train them first."
            )
        ckpt = torch.load(path, map_location=cfg.device)
        model = build_model(cfg, device=cfg.device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        members.append(model)
    return members


# Predictions of all members at the same points, shape (M, B, d)
@torch.no_grad()
def ensemble_predict(members, x, t):
    return torch.stack([model(x, t) for model in members], dim=0)
