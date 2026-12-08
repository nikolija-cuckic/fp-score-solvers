# Score network s_theta(x, t), shared by all methods.
# With hard_constraint=True the output is NN(x, t) * t - x (Hu et al., 2024), so the
# initial condition s(x, 0) = -x holds for any weights. With hard_constraint=False it
# is a plain MLP and the initial condition is only enforced by the Score-PINN loss.

from __future__ import annotations

import torch
import torch.nn as nn


# Only smooth activations, Score-PINN needs second derivatives in x
_ACTIVATIONS = {
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
}


class ScoreNet(nn.Module):
    # Input: x (B, d) and t (B, 1). Output: score of shape (B, d).
    def __init__(
        self, d: int, hidden_dim: int = 256, n_layers: int = 4,
        activation: str = "tanh", hard_constraint: bool = True,
    ):
        super().__init__()
        if n_layers < 2:
            raise ValueError(f"n_layers must be at least 2, got {n_layers}")
        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {list(_ACTIVATIONS)}, got {activation!r}"
            )

        act = _ACTIVATIONS[activation]
        layers = [nn.Linear(d + 1, hidden_dim), act()]
        for _ in range(n_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), act()]
        layers += [nn.Linear(hidden_dim, d)]

        self.net = nn.Sequential(*layers)
        self.d = d
        self.hard_constraint = hard_constraint

    def forward(self, x, t):
        if t.dim() == 0:
            t = t.reshape(1, 1).expand(x.shape[0], 1)
        raw = self.net(torch.cat([x, t], dim=-1))
        if self.hard_constraint:
            return raw * t - x
        return raw


# The caller seeds before this, the initialisation is what makes members differ
def build_model(cfg, device=None) -> ScoreNet:
    model = ScoreNet(
        d=cfg.d,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
        activation=cfg.activation,
        hard_constraint=cfg.hard_constraint,
    )
    return model.to(device or cfg.device)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
