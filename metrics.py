# Metrics: score error (needs the exact score), epistemic variance (needs no ground
# truth) and the KL and W2 distance between the Gaussian implied by the learned score
# and the true marginal.

from __future__ import annotations

import torch


# ||s_bar(x, t) - s_t(x)||^2 per test point, shape (B,)
def score_error_field(mean_pred, x, t, problem):
    s_true = problem.exact_score(x, t)
    return (mean_pred - s_true).pow(2).sum(dim=-1)


def score_error(mean_pred, x, t, problem):
    return score_error_field(mean_pred, x, t, problem).mean()


# sqrt(sum ||s_bar - s||^2 / sum ||s||^2), as reported by Hu et al. (2024).
# Dimensionless, so it can be compared across d.
def relative_l2_score_error(mean_pred, x, t, problem):
    s_true = problem.exact_score(x, t)
    num = (mean_pred - s_true).pow(2).sum()
    den = s_true.pow(2).sum()
    return torch.sqrt(num / den)


# preds: (M, B, d) -> (B, d)
def ensemble_mean(preds):
    return preds.mean(dim=0)


# (1/M) sum_m ||s_m - s_bar||^2 per test point, shape (B,).
# Uses 1/M and not 1/(M - 1), and sums over coordinates.
def epistemic_variance_field(preds):
    return preds.var(dim=0, unbiased=False).sum(dim=-1)


def epistemic_variance(preds):
    return epistemic_variance_field(preds).mean()


# Per coordinate variance (B, d), only for diagnostics
def epistemic_variance_per_component(preds):
    return preds.var(dim=0, unbiased=False)


# The true score is linear, s_t(x) = -Sigma_t^{-1} x. Fit s_bar(x) ~ -P x by least
# squares and return Sigma_hat = P^{-1}, together with the fraction of s_bar that the
# linear fit does not explain. If that fraction is large the learned score is far from
# linear and KL and W2 computed from Sigma_hat are not meaningful.
# Returns (None, residual) if the fitted P is not positive definite.
def implied_covariance(mean_pred, x, ridge: float = 1e-6):
    x = x.double()
    S = -mean_pred.double()
    d = x.shape[1]

    # min_P ||S - X P^T||^2, so P^T = (X^T X)^{-1} X^T S
    XtX = x.T @ x + ridge * torch.eye(d, dtype=x.dtype, device=x.device)
    XtS = x.T @ S
    Pt = torch.linalg.solve(XtX, XtS)
    P = Pt.T

    pred_lin = -(x @ Pt)
    resid = (mean_pred.double() - pred_lin).pow(2).sum()
    total = mean_pred.double().pow(2).sum().clamp_min(1e-30)
    lin_residual = (resid / total).item()

    P_sym = 0.5 * (P + P.T)

    eigvals = torch.linalg.eigvalsh(P_sym)
    if eigvals.min() <= 0:
        return None, lin_residual

    Sigma_hat = torch.linalg.inv(P_sym)
    return Sigma_hat, lin_residual


# KL(N(0, Sigma_hat) || N(0, Sigma_true)) in float64
def gaussian_kl(Sigma_hat, Sigma_true):
    A = Sigma_hat.double()
    B = Sigma_true.double()
    d = A.shape[0]
    tr = torch.linalg.solve(B, A).diagonal().sum()
    logdet_B = torch.linalg.slogdet(B)[1]
    logdet_A = torch.linalg.slogdet(A)[1]
    return (0.5 * (tr - d + logdet_B - logdet_A)).item()


# W2 between two zero mean Gaussians:
# W2^2 = tr(A + B - 2 (B^{1/2} A B^{1/2})^{1/2})
# W2 is used instead of W1 because it has a closed form, and W1 <= W2.
def gaussian_w2(Sigma_hat, Sigma_true):
    A = Sigma_hat.double()
    B = Sigma_true.double()

    def _sqrtm_sym(M):
        w, V = torch.linalg.eigh(M)
        w = w.clamp_min(0.0)
        return (V * torch.sqrt(w)) @ V.T

    B_half = _sqrtm_sym(B)
    cross = _sqrtm_sym(B_half @ A @ B_half)
    w2_sq = A.diagonal().sum() + B.diagonal().sum() - 2.0 * cross.diagonal().sum()
    return torch.sqrt(w2_sq.clamp_min(0.0)).item()


def density_distance(mean_pred, x, t, problem):
    Sigma_hat, lin_residual = implied_covariance(mean_pred, x)
    t_scalar = float(t.reshape(-1)[0]) if torch.is_tensor(t) else float(t)
    Sigma_true = problem.sigma_t_dense(t_scalar)

    if Sigma_hat is None:
        return {
            "kl": float("nan"),
            "w2": float("nan"),
            "linearity_residual": lin_residual,
            "implied_gaussian_valid": False,
        }

    return {
        "kl": gaussian_kl(Sigma_hat, Sigma_true),
        "w2": gaussian_w2(Sigma_hat, Sigma_true),
        "linearity_residual": lin_residual,
        "implied_gaussian_valid": True,
    }
