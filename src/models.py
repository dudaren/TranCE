"""Two-stream outcome regressor, selection propensity, treatment propensity.

All three are simple MLPs (no GNN aggregator in this MVP because
neighbor aggregation is already baked into the Z_bar feature). Swap
phi_spill for a real GNN if you want to model deeper neighborhood
nonlinearity later.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TwoStreamMu(nn.Module):
    """mu(t, e, w) = h(phi_dir(t, z), phi_spill(onehot(e), f, z_bar))."""

    def __init__(self, d_z: int, d_f: int, d_zbar: int, hidden: int = 64,
                 n_levels: int = 3):
        super().__init__()
        self.d_z = d_z
        self.d_f = d_f
        self.d_zbar = d_zbar
        self.n_levels = n_levels
        self.phi_dir = nn.Sequential(
            nn.Linear(1 + d_z, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.phi_spill = nn.Sequential(
            nn.Linear(n_levels + d_f + d_zbar, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, t: torch.Tensor, e: torch.Tensor,
                z: torch.Tensor, f: torch.Tensor, z_bar: torch.Tensor) -> torch.Tensor:
        t_in = t.float().unsqueeze(-1) if t.dim() == 1 else t.float()
        e_idx = e.long().squeeze(-1) if e.dim() > 1 else e.long()
        e_oh = torch.nn.functional.one_hot(e_idx, self.n_levels).float()
        dir_emb = self.phi_dir(torch.cat([t_in, z], dim=-1))
        spill_emb = self.phi_spill(torch.cat([e_oh, f, z_bar], dim=-1))
        return self.head(torch.cat([dir_emb, spill_emb], dim=-1)).squeeze(-1)


class SelectionPropensity(nn.Module):
    """pi_S(w) = P(S = Pi | w). Logistic regression by design (low variance)."""

    def __init__(self, d_w: int):
        super().__init__()
        self.linear = nn.Linear(d_w, 1)

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.linear(w).squeeze(-1))


class TreatmentPropensity(nn.Module):
    """pi_T(t = 1 | w) for binary treatment. Used only when source is observational."""

    def __init__(self, d_w: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_w, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(w).squeeze(-1))
