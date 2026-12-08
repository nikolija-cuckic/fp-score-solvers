# Losses for conditional score matching (SM), sliced score matching (SSM) and
# Score-PINN. Each loss samples its own batch, because the methods need different
# sampling laws. Squared errors are summed over coordinates and averaged over the
# batch. Every loss returns (loss, parts) where parts holds detached values for logging.

from __future__ import annotations

import torch

from problem import sample_times


# lambda(t) in the SM loss. sqrt(t) is from Hu et al. (2024) and keeps the expected
# loss finite, since the target grows like 1/t.
def _lambda_t(t, weighting: str):
    if weighting == "sqrt_t":
        return torch.sqrt(t).squeeze(-1)
    if weighting == "none":
        return torch.ones_like(t).squeeze(-1)
    raise ValueError(f"unknown sm_weighting: {weighting!r}")


# Random vectors with E[v v^T] = I for the sliced and Hutchinson estimators
def _random_projections(shape, kind: str, device, dtype):
    if kind == "gaussian":
        return torch.randn(shape, device=device, dtype=dtype)
    if kind == "rademacher":
        return torch.randint(0, 2, shape, device=device).to(dtype) * 2.0 - 1.0
    raise ValueError(f"unknown projection distribution: {kind!r}")


# Conditional score matching:
# E[lambda(t) || s(x, t) - grad log p_{0t}(x | x_0) ||^2], with x_0 ~ p_0, x ~ p_{0t}(. | x_0)
def sm_loss(model, problem, cfg):
    B = cfg.batch_size
    t = sample_times(B, cfg.t_min, cfg.T, device=problem.device, dtype=problem.dtype)

    x0 = problem.sample_initial(B)
    x = problem.sample_conditional(x0, t)
    target = problem.conditional_score(x, x0, t)

    pred = model(x, t)
    w = _lambda_t(t, cfg.sm_weighting)
    per_sample = (pred - target).pow(2).sum(dim=-1)
    loss = (w * per_sample).mean()

    return loss, {"sm": loss.detach()}


# Sliced score matching, variance reduced form (Song et al., 2020):
# E[ ||s||^2 / 2 + v^T J_x s v ], x ~ p_t
def ssm_loss(model, problem, cfg):
    B = cfg.batch_size
    t = sample_times(B, cfg.t_min, cfg.T, device=problem.device, dtype=problem.dtype)

    x = problem.sample_marginal(t).detach().requires_grad_(True)
    s = model(x, t)

    norm_term = 0.5 * s.pow(2).sum(dim=-1)

    trace_term = torch.zeros_like(norm_term)
    for _ in range(cfg.n_projections):
        v = _random_projections(s.shape, cfg.ssm_projection, x.device, x.dtype)
        # Summing over the batch is fine, each output depends only on its own input
        Jt_v = torch.autograd.grad((s * v).sum(), x, create_graph=True)[0]
        trace_term = trace_term + (Jt_v * v).sum(dim=-1)
    trace_term = trace_term / cfg.n_projections

    loss = (norm_term + trace_term).mean()
    return loss, {
        "ssm": loss.detach(),
        "ssm_norm": norm_term.mean().detach(),
        "ssm_trace": trace_term.mean().detach(),
    }


# Hutchinson estimate of tr(Sigma J_s) = div(Sigma s), one value per sample (B,)
def hutchinson_div_sigma_s(s, x, problem, n_vectors: int, kind: str = "rademacher"):
    total = torch.zeros(s.shape[0], device=s.device, dtype=s.dtype)
    Sigma_s = problem.apply_sigma(s)
    for _ in range(n_vectors):
        v = _random_projections(s.shape, kind, s.device, s.dtype)
        g = torch.autograd.grad((Sigma_s * v).sum(), x, create_graph=True)[0]
        total = total + (g * v).sum(dim=-1)
    return total / n_vectors


# Returns s and ds/dt, both (B, d). ds/dt must be the full vector, not a sum.
def _time_derivative(model, x, t, mode: str):
    if mode == "jvp":
        s, ds_dt = torch.func.jvp(lambda tt: model(x, tt), (t,), (torch.ones_like(t),))
        return s, ds_dt

    if mode == "loop":
        s = model(x, t)
        cols = []
        for j in range(s.shape[1]):
            g = torch.autograd.grad(
                s[:, j].sum(), t, create_graph=True, retain_graph=True
            )[0]
            cols.append(g)
        return s, torch.cat(cols, dim=-1)

    raise ValueError(f"unknown time_deriv_mode: {mode!r}")


# Score-PINN (Hu et al., 2024). The score PDE for the OU process is
# d_t s = grad_x phi, phi = div(Sigma s) / 2 + s^T Sigma s / 2 + <x, s> / 2 + d / 2
# The loss is the squared residual plus the initial condition term s(x, 0) = -x,
# which is skipped with the hard constraint because it is then exactly zero.
def score_pinn_loss(model, problem, cfg):
    B = cfg.batch_size
    t = sample_times(B, cfg.t_min, cfg.T, device=problem.device, dtype=problem.dtype)
    t = t.requires_grad_(True)

    x = problem.sample_marginal(t).detach().requires_grad_(True)

    s, ds_dt = _time_derivative(model, x, t, cfg.time_deriv_mode)

    div_term = hutchinson_div_sigma_s(s, x, problem, cfg.n_hutchinson)
    quad_term = 0.5 * (problem.apply_sigma(s) * s).sum(dim=-1)
    inner_term = 0.5 * (x * s).sum(dim=-1)
    phi = 0.5 * div_term + quad_term + inner_term + 0.5 * problem.d

    rhs = torch.autograd.grad(phi.sum(), x, create_graph=True)[0]

    loss_res = (ds_dt - rhs).pow(2).sum(dim=-1).mean()

    if cfg.hard_constraint:
        loss_init = torch.zeros((), device=loss_res.device, dtype=loss_res.dtype)
    else:
        x0 = problem.sample_initial(B)
        t0 = torch.zeros(B, 1, device=problem.device, dtype=problem.dtype)
        s_init = model(x0, t0)
        loss_init = (s_init - problem.initial_score(x0)).pow(2).sum(dim=-1).mean()

    loss = cfg.lambda_res * loss_res + cfg.lambda_init * loss_init
    return loss, {
        "pinn": loss.detach(),
        "pinn_res": loss_res.detach(),
        "pinn_init": loss_init.detach(),
    }


LOSSES = {
    "sm": sm_loss,
    "ssm": ssm_loss,
    "scorepinn": score_pinn_loss,
}


def get_loss(method: str):
    if method not in LOSSES:
        raise ValueError(f"method must be one of {list(LOSSES)}, got {method!r}")
    return LOSSES[method]
