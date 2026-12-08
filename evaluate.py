# Evaluation of a trained ensemble. At every time in cfg.eval_times fresh test points
# are drawn from p_t, and we compute the score error, the epistemic variance, their
# correlation, and the KL and W2 distance of the implied Gaussian to the true one.
# The main question is whether the epistemic variance, which needs no ground truth,
# follows the score error.

from __future__ import annotations

import json
from pathlib import Path

import torch

from ensemble import ensemble_predict, run_dir
from metrics import (
    density_distance,
    ensemble_mean,
    epistemic_variance_field,
    relative_l2_score_error,
    score_error_field,
)


def _pearson(a, b):
    a = a.double()
    b = b.double()
    a = a - a.mean()
    b = b - b.mean()
    denom = (a.norm() * b.norm()).clamp_min(1e-30)
    return float((a @ b) / denom)


# Spearman rank correlation, ties are ignored since the values are continuous
def _spearman(a, b):
    ra = a.argsort().argsort().double()
    rb = b.argsort().argsort().double()
    return _pearson(ra, rb)


def evaluate_at_time(members, problem, cfg, t_value: float) -> dict:
    B = cfg.n_test
    t = torch.full((B, 1), float(t_value), device=problem.device, dtype=problem.dtype)

    with torch.no_grad():
        x = problem.sample_marginal(t)

        preds = ensemble_predict(members, x, t)
        s_bar = ensemble_mean(preds)

        err_field = score_error_field(s_bar, x, t, problem)
        var_field = epistemic_variance_field(preds)
        rel_l2 = relative_l2_score_error(s_bar, x, t, problem)

        dens = density_distance(s_bar, x, t, problem)

    return {
        "t": float(t_value),
        "score_error": float(err_field.mean()),
        "score_error_std": float(err_field.std()),
        "relative_l2_score_error": float(rel_l2),
        "epistemic_variance": float(var_field.mean()),
        "epistemic_variance_std": float(var_field.std()),
        "corr_pearson_var_err": _pearson(var_field, err_field),
        "corr_spearman_var_err": _spearman(var_field, err_field),
        "kl": dens["kl"],
        "w2": dens["w2"],
        "linearity_residual": dens["linearity_residual"],
        "implied_gaussian_valid": dens["implied_gaussian_valid"],
    }


# Evaluates at every time in cfg.eval_times and writes evaluation.json.
# The summary also has rank correlations across times between the score error and
# the density error, and between the variance and the score error.
def evaluate_ensemble(members, problem, cfg, verbose: bool = True) -> dict:
    per_time = [evaluate_at_time(members, problem, cfg, t) for t in cfg.eval_times]

    if verbose:
        print(
            f"\n[{cfg.run_name}] evaluation "
            f"(M = {cfg.n_ensemble}, d = {cfg.d}, "
            f"hard_constraint = {cfg.hard_constraint})"
        )
        print(
            f"{'t':>6} {'rel L2':>11} {'Err_s':>11} {'Var_ep':>11} "
            f"{'rho(V,E)':>9} {'KL':>10} {'W2':>10} {'lin.res':>9}"
        )
        for r in per_time:
            print(
                f"{r['t']:>6.2f} {r['relative_l2_score_error']:>11.3e} "
                f"{r['score_error']:>11.3e} {r['epistemic_variance']:>11.3e} "
                f"{r['corr_spearman_var_err']:>9.3f} {r['kl']:>10.3e} "
                f"{r['w2']:>10.3e} {r['linearity_residual']:>9.2e}"
            )

    errs = torch.tensor([r["score_error"] for r in per_time])
    kls = torch.tensor([r["kl"] for r in per_time])
    w2s = torch.tensor([r["w2"] for r in per_time])
    vars_ = torch.tensor([r["epistemic_variance"] for r in per_time])

    finite = torch.isfinite(kls) & torch.isfinite(w2s)
    # A rank correlation needs at least three points
    enough = int(finite.sum()) >= 3
    enough_all = len(errs) >= 3

    summary = {
        "run_name": cfg.run_name,
        "method": cfg.method,
        "d": cfg.d,
        "hard_constraint": cfg.hard_constraint,
        "n_ensemble": cfg.n_ensemble,
        "t_min": cfg.t_min,
        "mean_score_error": float(errs.mean()),
        "mean_epistemic_variance": float(vars_.mean()),
        "mean_relative_l2": float(
            torch.tensor([r["relative_l2_score_error"] for r in per_time]).mean()
        ),
        "corr_scoreerr_kl": _spearman(errs[finite], kls[finite]) if enough else None,
        "corr_scoreerr_w2": _spearman(errs[finite], w2s[finite]) if enough else None,
        "corr_var_scoreerr": _spearman(vars_, errs) if enough_all else None,
        "per_time": per_time,
    }

    out = run_dir(cfg) / "evaluation.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    if verbose:
        print(f"[{cfg.run_name}] written to {out}")

    return summary


# All evaluation.json files under out_dir/checkpoints
def collect_results(out_dir: str = "results") -> list:
    root = Path(out_dir) / "checkpoints"
    if not root.exists():
        return []

    summaries = []
    for path in sorted(root.glob("*/evaluation.json")):
        with open(path) as f:
            summaries.append(json.load(f))
    return summaries
