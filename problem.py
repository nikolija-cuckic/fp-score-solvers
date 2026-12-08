# Anisotropic Ornstein-Uhlenbeck benchmark with exact solution and sampling.
#
# dx_t = -x_t / 2 dt + Sigma^{1/2} dW_t, p_0 = N(0, I_d)
#
# Sigma = Q^T Gamma Q with Q orthogonal and eigenvalues paired as (lambda, 1/lambda),
# so det(Sigma) = 1 (Hu et al., 2024, Section 4.1). The exact solution is
#
# marginal: p_t = N(0, Sigma_t), Sigma_t = e^{-t} I + (1 - e^{-t}) Sigma
# conditional: p_{0t}(x | x_0) = N(e^{-t/2} x_0, Sigma_cond(t)), Sigma_cond(t) = (1 - e^{-t}) Sigma
#
# Both covariances are diagonal in the eigenbasis of Sigma, with eigenvalues
# a(t) = e^{-t} + (1 - e^{-t}) gamma and c(t) = (1 - e^{-t}) gamma. So all inverses,
# square roots and sampling reduce to elementwise operations plus two products with Q.
#
# Batches are stored as rows (B, d), so applying a matrix M is X @ M.T.

from __future__ import annotations

import numpy as np
import torch


# Returns Sigma, Q (rows are eigenvectors) and the eigenvalues gamma.
# Eigenvalues come in pairs lambda ~ U[1, 1.1] and 1/lambda, for odd d the last is 1.
def build_sigma(d: int, seed: int = 0, dtype=torch.float32):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))

    gamma = np.ones(d)
    for i in range(0, d - 1, 2):
        lam = rng.uniform(1.0, 1.1)
        gamma[i] = lam
        gamma[i + 1] = 1.0 / lam

    Sigma = Q.T @ np.diag(gamma) @ Q

    assert np.allclose(Sigma, Sigma.T, atol=1e-10), "Sigma must be symmetric"
    assert gamma.min() > 0, "Sigma must be positive definite"

    to = lambda a: torch.tensor(a, dtype=dtype)
    return to(Sigma), to(Q), to(gamma)


# All methods take t of shape (B, 1), one time per sample, and return (B, d).
class OUProblem:
    def __init__(self, d: int, seed: int = 0, dtype=torch.float32, device="cpu"):
        self.d = d
        self.seed = seed
        Sigma, Q, gamma = build_sigma(d, seed=seed, dtype=dtype)
        self.Sigma = Sigma.to(device)
        self.Q = Q.to(device)
        self.gamma = gamma.to(device)
        self.device = device
        self.dtype = dtype

    def to(self, device):
        self.Sigma = self.Sigma.to(device)
        self.Q = self.Q.to(device)
        self.gamma = self.gamma.to(device)
        self.device = device
        return self

    def _as_col(self, t):
        if not torch.is_tensor(t):
            t = torch.tensor(float(t), dtype=self.dtype, device=self.device)
        if t.dim() == 0:
            t = t.reshape(1, 1)
        elif t.dim() == 1:
            t = t.reshape(-1, 1)
        return t

    # Eigenvalues of Sigma_t
    def eig_marginal(self, t):
        t = self._as_col(t)
        e = torch.exp(-t)
        return e + (1.0 - e) * self.gamma

    # Eigenvalues of Sigma_cond(t), they go to 0 as t -> 0
    def eig_conditional(self, t):
        t = self._as_col(t)
        return (1.0 - torch.exp(-t)) * self.gamma

    def _to_eig(self, x):
        return x @ self.Q.T

    def _from_eig(self, u):
        return u @ self.Q

    def apply_sigma(self, x):
        return self._from_eig(self._to_eig(x) * self.gamma)

    # x ~ N(0, Sigma_t). For a scalar t, n is the number of samples.
    def sample_marginal(self, t, n=None, generator=None):
        t = self._as_col(t)
        if t.shape[0] == 1 and n is not None:
            t = t.expand(n, 1)
        a = self.eig_marginal(t)
        z = torch.randn(
            t.shape[0], self.d, device=self.device, dtype=self.dtype, generator=generator
        )
        return self._from_eig(torch.sqrt(a) * z)

    # Exact marginal score -Sigma_t^{-1} x
    def exact_score(self, x, t):
        a = self.eig_marginal(t)
        return -self._from_eig(self._to_eig(x) / a)

    # Dense Sigma_t for one scalar time, only used for KL and W2
    def sigma_t_dense(self, t: float):
        a = self.eig_marginal(t)[0]
        return self.Q.T @ torch.diag(a) @ self.Q

    def sample_initial(self, n, generator=None):
        return torch.randn(
            n, self.d, device=self.device, dtype=self.dtype, generator=generator
        )

    def conditional_mean(self, x0, t):
        return torch.exp(-self._as_col(t) / 2.0) * x0

    # x ~ p_{0t}(x | x_0). Used by SM, x has to be drawn given x_0 and not from p_t.
    def sample_conditional(self, x0, t, generator=None):
        c = self.eig_conditional(t)
        z = torch.randn(
            x0.shape[0], self.d, device=self.device, dtype=self.dtype, generator=generator
        )
        return self.conditional_mean(x0, t) + self._from_eig(torch.sqrt(c) * z)

    # -Sigma_cond(t)^{-1} (x - m_t(x_0))
    def conditional_score(self, x, x0, t):
        c = self.eig_conditional(t)
        dx = x - self.conditional_mean(x0, t)
        return -self._from_eig(self._to_eig(dx) / c)

    @staticmethod
    def initial_score(x):
        return -x


# n times from Uniform[t_min, T], shape (n, 1)
def sample_times(n, t_min, T, device="cpu", dtype=torch.float32, generator=None):
    u = torch.rand(n, 1, device=device, dtype=dtype, generator=generator)
    return t_min + (T - t_min) * u
