"""Minimal baselines for the Q1 main table.

(1) SingleStreamMu -- the doubly-robust transport pipeline with a single-stream
    outcome model instead of the two-stream (direct / spillover) decomposition.
    Used as `mu_class` in crossfit_transport, so it goes through the IDENTICAL
    DR + bootstrap machinery; the only change is the outcome network. This is
    the ablation that isolates the value of the two-stream decomposition (the
    "DR transport without spillover decomposition" competitor in the paper).

(2) TARNet -- two outcome heads mu_0(z), mu_1(z) that IGNORE the network
    (no T_bar, F_str, Z_bar), trained on the source and applied zero-shot to the
    target as a plug-in, with NO transport reweighting and NO spillover term.
    It is the "tabular transfer that ignores network shift" competitor. Its
    spillover estimate is structurally 0 (it cannot see neighbour exposure).

Both expose the same evaluation surface as the main estimator: given source and
target domain dicts they return {tau_dir, tau_spill, tau_total} point estimates.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from torch.optim import Adam


class SingleStreamMu(nn.Module):
    """mu(t, e, w) as ONE MLP over the full concatenated input -- no
    direct/spillover split. Same depth/width as TwoStreamMu for a fair ablation
    and the SAME forward signature, so it is a drop-in `mu_class`."""

    def __init__(self, d_z: int, d_f: int, d_zbar: int, hidden: int = 64,
                 n_levels: int = 3):
        super().__init__()
        self.n_levels = n_levels
        d_in = 1 + n_levels + d_z + d_f + d_zbar      # t, onehot(e), z, f, z_bar
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, t, e, z, f, z_bar):
        t_in = t.float().unsqueeze(-1) if t.dim() == 1 else t.float()
        e_idx = e.long().squeeze(-1) if e.dim() > 1 else e.long()
        e_oh = torch.nn.functional.one_hot(e_idx, self.n_levels).float()
        x = torch.cat([t_in, e_oh, z, f, z_bar], dim=-1)
        return self.net(x).squeeze(-1)


class MuNoExposure(nn.Module):
    """Deliberately MISSPECIFIED mu(t, e, w): ignores the exposure e entirely
    (the outcome model that misses the exposure pathway). Same forward
    signature as TwoStreamMu, so it is a drop-in `mu_class`. Its plug-in
    spillover contrast is structurally 0; what DR recovers on top isolates
    the value of the propensity-side correction (double robustness)."""

    def __init__(self, d_z: int, d_f: int, d_zbar: int, hidden: int = 64,
                 n_levels: int = 3):
        super().__init__()
        self.n_levels = n_levels
        d_in = 1 + d_z + d_f + d_zbar          # t, z, f, z_bar -- NO e
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, t, e, z, f, z_bar):
        t_in = t.float().unsqueeze(-1) if t.dim() == 1 else t.float()
        x = torch.cat([t_in, z, f, z_bar], dim=-1)
        return self.net(x).squeeze(-1)


class _TarHead(nn.Module):
    def __init__(self, d_z: int, hidden: int = 64):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(d_z, hidden), nn.ReLU(),
                                    nn.Linear(hidden, hidden), nn.ReLU())
        self.h0 = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.h1 = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, z):
        phi = self.shared(z)
        return self.h0(phi).squeeze(-1), self.h1(phi).squeeze(-1)


def tarnet_estimate(
    source: Dict[str, torch.Tensor],
    target: Dict[str, torch.Tensor],
    *,
    epochs: int = 300,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    hidden: int = 64,
    device: str = "cpu",
    seed: int = 0,
) -> Dict[str, float]:
    """TARNet plug-in: train mu_0/mu_1(z) on source, evaluate the direct
    contrast on the target covariate law. Ignores network interference and
    domain shift -> tau_spill is structurally 0."""
    dev = torch.device(device)
    zs, ts, ys = source["Z"].to(dev), source["T"].to(dev).float(), source["Y"].to(dev)
    zt = target["Z"].to(dev)
    torch.manual_seed(seed)
    model = _TarHead(zs.size(1), hidden=hidden).to(dev)
    opt = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        m0, m1 = model(zs)
        pred = torch.where(ts > 0.5, m1, m0)
        loss = nn.functional.mse_loss(pred, ys)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m0t, m1t = model(zt)
        tau_dir = float((m1t - m0t).mean())
    return {"tau_dir_dr": tau_dir, "tau_spill_dr": 0.0, "tau_total_dr": tau_dir,
            "tau_dir_plug": tau_dir, "tau_spill_plug": 0.0, "tau_total_plug": tau_dir,
            "method": "tarnet"}
