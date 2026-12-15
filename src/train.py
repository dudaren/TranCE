"""Training loops for mu, pi_S, pi_T. All are simple Adam + early stopping."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from torch.optim import Adam

from .models import TwoStreamMu, SelectionPropensity, TreatmentPropensity


def train_mu(
    model: TwoStreamMu,
    source: Dict[str, torch.Tensor],
    *,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    verbose: bool = False,
) -> TwoStreamMu:
    """Train mu on source domain (interventional data). MSE loss on Y."""
    opt = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for epoch in range(epochs):
        opt.zero_grad()
        pred = model(source['T'], source['E'],
                     source['Z'], source['F_str'], source['Z_bar'])
        loss = nn.functional.mse_loss(pred, source['Y'])
        loss.backward()
        opt.step()
        if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
            print(f'[mu] epoch {epoch:4d}  loss={loss.item():.4f}')
    return model


def train_selection(
    model: SelectionPropensity,
    w_source: torch.Tensor,
    w_target: torch.Tensor,
    *,
    epochs: int = 300,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    verbose: bool = False,
) -> SelectionPropensity:
    """Train pi_S = P(S = Pi | w) on pooled (source, target).

    Source label = 1, target label = 0.
    """
    w = torch.cat([w_source, w_target], dim=0)
    y = torch.cat([
        torch.ones(w_source.size(0), device=w.device),
        torch.zeros(w_target.size(0), device=w.device),
    ], dim=0)

    opt = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for epoch in range(epochs):
        opt.zero_grad()
        p = model(w).clamp(1e-4, 1 - 1e-4)
        loss = nn.functional.binary_cross_entropy(p, y)
        loss.backward()
        opt.step()
        if verbose and (epoch % 100 == 0 or epoch == epochs - 1):
            with torch.no_grad():
                pred_label = (p > 0.5).float()
                acc = (pred_label == y).float().mean().item()
            print(f'[pi_S] epoch {epoch:4d}  loss={loss.item():.4f}  acc={acc:.3f}')
    return model


def train_treatment(
    model: TreatmentPropensity,
    source: Dict[str, torch.Tensor],
    *,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    verbose: bool = False,
) -> TreatmentPropensity:
    """Train pi_T = P(T = 1 | w) on the source domain only."""
    opt = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    w = source['w']
    t = source['T']
    for epoch in range(epochs):
        opt.zero_grad()
        p = model(w).clamp(1e-4, 1 - 1e-4)
        loss = nn.functional.binary_cross_entropy(p, t)
        loss.backward()
        opt.step()
        if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
            print(f'[pi_T] epoch {epoch:4d}  loss={loss.item():.4f}')
    return model
