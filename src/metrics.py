"""Structural-gap metric for Q2 (tab:gap).

Delta_G = RBF-MMD between source and target STRUCTURAL contexts F^str only.
Including Z_bar swamps the structural signal under covariate-identical SBM
draws (validated 2026-06-13), so the paper defines Delta_G on F^str.
"""
from __future__ import annotations

import torch


def mmd_fstr(F_src: torch.Tensor, F_tgt: torch.Tensor) -> float:
    """Biased RBF-MMD^2 estimate on jointly standardized F^str (gamma = 1/d)."""
    X, Y = F_src.float(), F_tgt.float()
    XY = torch.cat([X, Y], 0)
    mu, sd = XY.mean(0), XY.std(0).clamp_min(1e-6)
    X, Y = (X - mu) / sd, (Y - mu) / sd
    g = 1.0 / X.shape[1]

    def k(A, B):
        return torch.exp(-g * (A.unsqueeze(1) - B.unsqueeze(0)).pow(2).sum(-1))

    return float(k(X, X).mean() + k(Y, Y).mean() - 2 * k(X, Y).mean())
