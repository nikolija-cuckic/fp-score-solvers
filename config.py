# Configuration for all experiments. Each run is described by one Config object,
# which is saved as JSON next to the checkpoints.
# Defaults follow Hu et al. (2024), Section 4.1, except where marked as a deviation
# (smaller network and fewer epochs, to fit the compute budget).

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
from dataclasses import dataclass, asdict, fields

import numpy as np
import torch


@dataclass
class Config:
    # Problem: anisotropic OU process dx = -x/2 dt + Sigma^{1/2} dW, p_0 = N(0, I)
    d: int = 10
    T: float = 1.0
    # Times are drawn from Uniform[t_min, T]. The SM target grows like 1/t near
    # t = 0, so t_min keeps the variance of the loss bounded.
    t_min: float = 1e-3
    # Seed for Sigma, the same for all ensemble members
    sigma_seed: int = 0

    # Model
    hidden_dim: int = 256 # deviation: Hu et al. use 512
    n_layers: int = 4
    # Must be smooth, Score-PINN differentiates the network twice
    activation: str = "tanh"
    # True: s(x, t) = NN(x, t) * t - x, so s(x, 0) = -x exactly
    # False: s(x, t) = NN(x, t)
    hard_constraint: bool = True

    # Training
    n_epochs: int = 20_000 # deviation: Hu et al. use 100k
    batch_size: int = 1024
    lr_init: float = 1e-3
    lr_decay: float = 0.9
    lr_decay_every: int = 2_000
    grad_clip: float = 0.0 # 0 disables clipping

    # Method specific
    sm_weighting: str = "sqrt_t" # "sqrt_t" or "none"
    n_projections: int = 1 # SSM projection vectors per sample
    ssm_projection: str = "gaussian" # "gaussian" or "rademacher"
    n_hutchinson: int = 1 # Score-PINN Hutchinson vectors
    lambda_init: float = 1.0 # unused with hard_constraint
    lambda_res: float = 1.0
    # "jvp" uses one forward-mode pass, "loop" uses d backward passes
    time_deriv_mode: str = "jvp"

    # Early stopping on the true relative L2 score error, measured on a fixed
    # validation set. The best weights are restored at the end.
    early_stopping: bool = True
    es_check_every: int = 1000
    es_patience: int = 5
    es_rel_tol: float = 0.01 # improvement means at least a 1% relative drop
    es_warmup: int = 3000
    es_n_val: int = 4096
    val_seed: int = 20240101

    # Deep ensemble
    n_ensemble: int = 10
    base_seed: int = 1234

    # Train only members in [member_start, member_stop), so a large ensemble can be
    # trained over several sessions. member_stop = 0 means n_ensemble.
    member_start: int = 0
    member_stop: int = 0

    # Evaluation
    n_test: int = 10_000
    eval_times: tuple = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

    # Runtime
    method: str = "sm" # "sm", "ssm" or "scorepinn"
    device: str = "cuda:0"
    dtype: str = "float32"
    out_dir: str = "results"
    run_name: str = ""
    log_every: int = 1_000

    def member_seed(self, m: int) -> int:
        # Depends only on m, so member m starts from the same initialisation for
        # every method, which makes the methods easier to compare.
        return self.base_seed + m

    def resolve(self) -> "Config":
        if not self.run_name:
            hc = "hc" if self.hard_constraint else "nohc"
            self.run_name = f"{self.method}_d{self.d}_{hc}_M{self.n_ensemble}"
        return self

    def to_json(self, path) -> None:
        with open(path, "w") as f:
            json.dump(
                {"config": asdict(self), "environment": environment_info()},
                f, indent=2, default=str,
            )

    @property
    def torch_dtype(self):
        return {"float32": torch.float32, "float64": torch.float64}[self.dtype]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def environment_info() -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "git_commit": _git_commit(),
    }


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() if out.returncode == 0 else "not-a-git-repo"
    except Exception:
        return "unavailable"


# Every Config field is exposed as --field-name, booleans also get --no-field-name.
# Example: python -m experiments.run_sm --d 50 --device cuda:0
def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(
        description="Score-based Fokker-Planck solvers for the anisotropic "
        "Ornstein-Uhlenbeck process."
    )
    defaults = Config()

    for f in fields(Config):
        flag = "--" + f.name.replace("_", "-")
        val = getattr(defaults, f.name)
        if isinstance(val, bool):
            p.add_argument(flag, dest=f.name, action="store_true", default=None)
            p.add_argument(
                "--no-" + f.name.replace("_", "-"), dest=f.name, action="store_false"
            )
        elif isinstance(val, tuple):
            p.add_argument(flag, dest=f.name, type=float, nargs="+", default=None)
        else:
            p.add_argument(flag, dest=f.name, type=type(val), default=None)

    ns = p.parse_args(argv)
    cfg = Config()
    for f in fields(Config):
        v = getattr(ns, f.name)
        if v is None:
            continue
        setattr(cfg, f.name, tuple(v) if isinstance(getattr(cfg, f.name), tuple) else v)
    return cfg.resolve()
