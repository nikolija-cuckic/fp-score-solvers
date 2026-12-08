# Correctness checks, to run before a sweep. Most quantities here have a closed form,
# so they can be checked directly. The most important check plugs the exact score into
# the score PDE and requires the residual to vanish.
#
# python smoke_test.py (all checks, with short training runs)
# python smoke_test.py --no-train (analytic checks only)
# python smoke_test.py --device cuda:0

from __future__ import annotations

import sys

import torch

from config import Config, set_all_seeds
from ensemble import ensemble_predict
from losses import _time_derivative, hutchinson_div_sigma_s, get_loss
from metrics import ensemble_mean, implied_covariance, relative_l2_score_error
from models import ScoreNet
from problem import OUProblem, sample_times
from train import train_model


PASSED, FAILED = [], []


def check(name: str, ok: bool, detail: str = ""):
    (PASSED if ok else FAILED).append(name)
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f" - {detail}" if detail else ""))
    return ok


def test_problem(device, dtype=torch.float64):
    print("\n1. OU benchmark (analytical solution)")
    d = 4
    p = OUProblem(d=d, seed=0, dtype=dtype, device=device)

    eig = torch.linalg.eigvalsh(p.Sigma)
    check("Sigma is positive definite", bool(eig.min() > 0), f"min eigenvalue {eig.min():.4f}")
    check(
        "det(Sigma) = 1", bool(abs(torch.linalg.det(p.Sigma) - 1.0) < 1e-6),
        f"det = {torch.linalg.det(p.Sigma):.6f}",
    )

    # Eigenbasis formula against the dense e^{-t} I + (1 - e^{-t}) Sigma
    worst = 0.0
    for t_val in (0.05, 0.5, 1.0):
        t = torch.tensor([[t_val]], dtype=dtype, device=device)
        dense = (
            torch.exp(-t) * torch.eye(d, dtype=dtype, device=device)
            + (1 - torch.exp(-t)) * p.Sigma
        )
        worst = max(worst, float((p.sigma_t_dense(t_val) - dense).abs().max()))
    check("Sigma_t from eigenbasis == dense formula", worst < 1e-10, f"max |diff| {worst:.2e}")

    eye = torch.eye(d, dtype=dtype, device=device)
    check("Sigma_0 = I", bool((p.sigma_t_dense(0.0) - eye).abs().max() < 1e-10))
    check(
        "Sigma_t -> Sigma as t -> inf",
        bool((p.sigma_t_dense(50.0) - p.Sigma).abs().max() < 1e-10),
    )

    t = torch.full((200_000, 1), 0.7, dtype=dtype, device=device)
    x = p.sample_marginal(t)
    emp = (x.T @ x) / x.shape[0]
    err = float((emp - p.sigma_t_dense(0.7)).abs().max())
    check("sample_marginal has covariance Sigma_t", err < 0.03, f"max |diff| {err:.4f} (MC)")

    x0 = torch.ones(1, d, dtype=dtype, device=device)
    t_val = 0.7
    tt = torch.full((200_000, 1), t_val, dtype=dtype, device=device)
    xs = p.sample_conditional(x0.expand(200_000, d), tt)
    m_emp = xs.mean(0)
    m_true = (torch.exp(torch.tensor(-t_val / 2, dtype=dtype, device=device)) * x0)[0]
    check(
        "conditional mean = e^{-t/2} x0", float((m_emp - m_true).abs().max()) < 0.02,
        f"max |diff| {float((m_emp - m_true).abs().max()):.4f} (MC)",
    )

    dx = xs - m_true
    cov_emp = (dx.T @ dx) / xs.shape[0]
    cov_true = (1 - torch.exp(torch.tensor(-t_val, dtype=dtype, device=device))) * p.Sigma
    e2 = float((cov_emp - cov_true).abs().max())
    check("conditional covariance = (1 - e^{-t}) Sigma", e2 < 0.03, f"max |diff| {e2:.4f} (MC)")

    # The conditional covariance is a different matrix from Sigma_t - I
    sig_t = p.sigma_t_dense(t_val)
    diff = float((cov_true - (sig_t - eye)).abs().max())
    check("Sigma_cond(t) is NOT Sigma_t - I", diff > 1e-3, f"they differ by {diff:.4f}")

    # Exact score against autograd of log p_t
    x = p.sample_marginal(torch.full((64, 1), 0.6, dtype=dtype, device=device))
    xg = x.clone().requires_grad_(True)
    S_inv = torch.linalg.inv(p.sigma_t_dense(0.6))
    logp = -0.5 * ((xg @ S_inv) * xg).sum(dim=-1)
    s_auto = torch.autograd.grad(logp.sum(), xg)[0]
    s_ana = p.exact_score(x, torch.full((64, 1), 0.6, dtype=dtype, device=device))
    check(
        "exact_score == grad of log p_t (autograd)",
        float((s_auto - s_ana).abs().max()) < 1e-8,
        f"max |diff| {float((s_auto - s_ana).abs().max()):.2e}",
    )

    check("initial_score(x) = -x", bool((p.initial_score(x) + x).abs().max() < 1e-12))
    return p


def test_hard_constraint(device, dtype=torch.float64):
    print("\n2. Hard constraint s(x,t) = NN(x,t) * t - x")
    d = 4
    set_all_seeds(0)
    x = torch.randn(32, d, dtype=dtype, device=device)
    t0 = torch.zeros(32, 1, dtype=dtype, device=device)

    # Has to hold for untrained weights too
    net_hc = ScoreNet(d, 32, 3, hard_constraint=True).to(device).to(dtype)
    err = float((net_hc(x, t0) - (-x)).abs().max())
    check(
        "hard constraint gives s(x,0) = -x exactly (untrained)", err < 1e-12,
        f"max |diff| {err:.2e}",
    )

    net_plain = ScoreNet(d, 32, 3, hard_constraint=False).to(device).to(dtype)
    err_plain = float((net_plain(x, t0) - (-x)).abs().max())
    check(
        "plain network does NOT satisfy it (as expected)", err_plain > 1e-3,
        f"max |diff| {err_plain:.3f}",
    )


def test_autodiff(problem, device, dtype=torch.float64):
    print("\n3. Automatic differentiation")
    d = problem.d
    set_all_seeds(0)
    net = ScoreNet(d, 32, 3, hard_constraint=True).to(device).to(dtype)

    x = torch.randn(16, d, dtype=dtype, device=device, requires_grad=True)
    t = torch.rand(16, 1, dtype=dtype, device=device).requires_grad_(True)

    try:
        _, ds_jvp = _time_derivative(net, x, t, "jvp")
        _, ds_loop = _time_derivative(net, x, t, "loop")
        diff = float((ds_jvp - ds_loop).abs().max())
        check("time derivative: jvp == loop", diff < 1e-8, f"max |diff| {diff:.2e}")
        check(
            "time derivative has shape (B, d), not a broadcast scalar",
            ds_jvp.shape == (16, d) and float(ds_jvp.std(dim=1).mean()) > 1e-10,
            f"shape {tuple(ds_jvp.shape)}",
        )
    except Exception as e:
        check("time derivative: jvp == loop", False, f"jvp raised {type(e).__name__}: {e}")
        print("        -> run everything with --time-deriv-mode loop")

    x2 = torch.randn(8, d, dtype=dtype, device=device, requires_grad=True)
    t2 = torch.full((8, 1), 0.5, dtype=dtype, device=device)
    s = net(x2, t2)

    exact = []
    for i in range(8):
        J = torch.autograd.functional.jacobian(
            lambda xi: net(xi.reshape(1, d), t2[:1]).reshape(d),
            x2[i].detach(), vectorize=True,
        )
        exact.append(torch.trace(problem.Sigma @ J))
    exact = torch.stack(exact)

    est = hutchinson_div_sigma_s(s, x2, problem, n_vectors=4000)
    rel = float(((est - exact).abs() / exact.abs().clamp_min(1e-8)).max())
    check(
        "Hutchinson estimator -> tr(Sigma J_s)", rel < 0.08,
        f"max relative error {rel:.3f} over 4000 vectors (Monte Carlo)",
    )
    check(
        "Hutchinson returns a per-sample field, shape (B,)", est.shape == (8,),
        f"shape {tuple(est.shape)}",
    )


# The exact score has to satisfy the score PDE. The divergence is computed exactly,
# so there is no Monte Carlo error in this check.
def test_score_pde(problem, device, dtype=torch.float64):
    print("\n4. Score PDE residual at the analytical score")

    d = problem.d
    B = 64
    x = problem.sample_marginal(torch.rand(B, 1, dtype=dtype, device=device))
    x = x.detach().requires_grad_(True)
    t = sample_times(B, 0.05, 1.0, device=device, dtype=dtype).requires_grad_(True)

    exact_fn = lambda xx, tt: problem.exact_score(xx, tt) # noqa: E731

    _, ds_dt = _time_derivative(exact_fn, x, t, "loop")

    s = exact_fn(x, t)
    Sigma_s = problem.apply_sigma(s)
    div = torch.zeros(B, dtype=dtype, device=device)
    for j in range(d):
        gj = torch.autograd.grad(Sigma_s[:, j].sum(), x, create_graph=True)[0]
        div = div + gj[:, j]

    quad = 0.5 * (problem.apply_sigma(s) * s).sum(dim=-1)
    inner = 0.5 * (x * s).sum(dim=-1)
    phi = 0.5 * div + quad + inner + 0.5 * d
    rhs = torch.autograd.grad(phi.sum(), x, create_graph=True)[0]

    residual = (ds_dt - rhs).abs().max()
    scale = ds_dt.abs().max().clamp_min(1e-12)
    rel = float(residual / scale)
    check("exact score satisfies the score PDE", rel < 1e-6, f"max |residual| / |d_t s| = {rel:.2e}")


# Short runs at d = 2, where every method should learn the linear score
def test_training(device):
    print("\n5. Short training runs at d = 2")

    results = {}
    for method in ("sm", "ssm", "scorepinn"):
        cfg = Config(
            d=2, method=method, device=str(device), dtype="float32",
            hidden_dim=64, n_layers=3, n_epochs=3000, batch_size=512,
            lr_init=2e-3, lr_decay_every=1000, n_ensemble=2, n_test=4000,
            log_every=1000, hard_constraint=True, t_min=1e-3,
        ).resolve()

        problem = OUProblem(d=2, seed=0, dtype=cfg.torch_dtype, device=device)
        loss_fn = get_loss(method)

        members = []
        for m in range(cfg.n_ensemble):
            set_all_seeds(cfg.member_seed(m))
            net = ScoreNet(
                cfg.d, cfg.hidden_dim, cfg.n_layers, hard_constraint=cfg.hard_constraint
            ).to(device)
            net, hist, _ = train_model(net, problem, cfg, loss_fn)
            net.eval()
            members.append(net)

        t_val = 0.5
        t = torch.full((cfg.n_test, 1), t_val, device=device, dtype=cfg.torch_dtype)
        with torch.no_grad():
            x = problem.sample_marginal(t)
            preds = ensemble_predict(members, x, t)
            s_bar = ensemble_mean(preds)
            rel = float(relative_l2_score_error(s_bar, x, t, problem))

            Sigma_hat, lin_res = implied_covariance(s_bar, x)
            if Sigma_hat is not None:
                cov_err = float(
                    (Sigma_hat - problem.sigma_t_dense(t_val).double()).abs().max()
                )
            else:
                cov_err = float("inf")

        results[method] = rel
        # Loose threshold, this is a correctness check and not a benchmark
        check(
            f"{method:9s} learns the score (rel L2 < 0.15)", rel < 0.15,
            f"rel L2 = {rel:.4f}, |Sigma_hat - Sigma_t| = {cov_err:.4f}, "
            f"nonlinearity = {lin_res:.4f}",
        )

    return results


def main():
    argv = sys.argv[1:]
    do_train = "--no-train" not in argv
    device = torch.device(argv[argv.index("--device") + 1] if "--device" in argv else "cpu")

    print(f"Smoke test | device = {device} | torch {torch.__version__}")
    print("=" * 72)

    problem = test_problem(device)
    test_hard_constraint(device)
    test_autodiff(problem, device)
    test_score_pde(problem, device)
    if do_train:
        test_training(device)
    else:
        print("\n5. Training runs skipped (--no-train)")

    print("\n" + "=" * 72)
    print(f"{len(PASSED)} passed, {len(FAILED)} failed")
    if FAILED:
        print("\nFAILED:")
        for name in FAILED:
            print(f"  - {name}")
        print("\nDo not launch the sweep until these pass.")
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
