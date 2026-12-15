"""Candidate outcome-model architectures for the method bake-off.

Motivation
----------
On the unstressed main table the original `TwoStreamMu` (a NONLINEAR head that
mixes the direct and spillover embeddings) loses to the single-stream AIPW
because:
  (1) the semi-synthetic outcome is ADDITIVE in a direct term and a spillover
      term, so a nonlinear head is a mis-specified inductive bias and only adds
      variance, and it pollutes the own-treatment contrast (flipping t moves the
      shared head nonlinearly);
  (2) the spillover coefficient is heterogeneous in the OWN covariate z0
      (coef_spill = beta_spill + beta_het*z0 + beta_str*norm_deg), but the
      original spillover stream phi_spill(onehot(e), f, z_bar) never sees z, so
      it structurally cannot represent the z0 x E interaction that the
      single-stream MLP captures for free.

`AdditiveTwoStreamMu` fixes both: mu(t,e,w) = f_dir(t,z) + f_spill(e,f,z_bar[,z]).
The additive head matches the additive DGP and yields an exposure-independent,
clean direct contrast; `spill_sees_z=True` lets spillover susceptibility depend
on own covariates. This is also a more faithful reading of the paper's
"total effect = direct component + spillover component" decomposition.

All classes share the TwoStreamMu forward signature mu(t, e, z, f, z_bar) so
they are drop-in `mu_class` values for crossfit_transport.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .models import TwoStreamMu


def _mlp(d_in: int, hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, d_out),
    )


class AdditiveTwoStreamMu(nn.Module):
    """mu(t,e,w) = f_dir(t, z) + f_spill(onehot(e), f, z_bar [, z]).

    Additive decomposition (no nonlinear mixing head). With spill_sees_z=True
    the spillover stream also receives own covariates z, so it can represent a
    spillover coefficient that is heterogeneous in z0.
    """

    def __init__(self, d_z: int, d_f: int, d_zbar: int, hidden: int = 64,
                 n_levels: int = 3, spill_sees_z: bool = True):
        super().__init__()
        self.n_levels = n_levels
        self.spill_sees_z = spill_sees_z
        self.f_dir = _mlp(1 + d_z, hidden, 1)
        spill_in = n_levels + d_f + d_zbar + (d_z if spill_sees_z else 0)
        self.f_spill = _mlp(spill_in, hidden, 1)

    def forward(self, t, e, z, f, z_bar):
        t_in = t.float().unsqueeze(-1) if t.dim() == 1 else t.float()
        e_idx = e.long().squeeze(-1) if e.dim() > 1 else e.long()
        e_oh = torch.nn.functional.one_hot(e_idx, self.n_levels).float()
        dir_out = self.f_dir(torch.cat([t_in, z], dim=-1)).squeeze(-1)
        spill_parts = [e_oh, f, z_bar] + ([z] if self.spill_sees_z else [])
        spill_out = self.f_spill(torch.cat(spill_parts, dim=-1)).squeeze(-1)
        return dir_out + spill_out


class AdditiveTwoStreamNoZ(AdditiveTwoStreamMu):
    """Additive head, spillover stream does NOT see z (isolates the value of the
    additive head alone, separately from feeding z to the spillover stream)."""

    def __init__(self, d_z, d_f, d_zbar, hidden=64, n_levels=3):
        super().__init__(d_z, d_f, d_zbar, hidden=hidden, n_levels=n_levels,
                         spill_sees_z=False)


class TwoStreamZ(TwoStreamMu):
    """Original NONLINEAR-head two-stream, but the spillover stream additionally
    receives z (isolates the value of feeding z to the spillover stream alone,
    separately from the additive head)."""

    def __init__(self, d_z, d_f, d_zbar, hidden=64, n_levels=3):
        super().__init__(d_z, d_f, d_zbar, hidden=hidden, n_levels=n_levels)
        self.phi_spill = nn.Sequential(
            nn.Linear(n_levels + d_f + d_zbar + d_z, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )

    def forward(self, t, e, z, f, z_bar):
        t_in = t.float().unsqueeze(-1) if t.dim() == 1 else t.float()
        e_idx = e.long().squeeze(-1) if e.dim() > 1 else e.long()
        e_oh = torch.nn.functional.one_hot(e_idx, self.n_levels).float()
        dir_emb = self.phi_dir(torch.cat([t_in, z], dim=-1))
        spill_emb = self.phi_spill(torch.cat([e_oh, f, z_bar, z], dim=-1))
        return self.head(torch.cat([dir_emb, spill_emb], dim=-1)).squeeze(-1)
