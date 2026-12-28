"""TranCE: cross-fitted transport of direct, spillover and total effects."""
from __future__ import annotations

import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
_APPLIED = False
N_EXP_LEVELS = int(os.environ.get("N_EXP_LEVELS", "3"))
EXP_LOW, EXP_HIGH = 0, N_EXP_LEVELS - 1
EFFECTS = ("dir", "spill", "total")


def set_global_determinism():
    """Configure deterministic training when available."""
    global _APPLIED
    if _APPLIED:
        return
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:                      # older torch without warn_only
        torch.use_deterministic_algorithms(True)
    _APPLIED = True


def seed_everything(seed: int):
    """Seed the fold split and model training."""
    seed = int(seed) % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_device(dom: Dict[str, torch.Tensor], device) -> Dict[str, torch.Tensor]:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in dom.items()}


def _folds(n: int, n_folds: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return paired training and held-out node indices."""
    idx = np.arange(n)
    if n_folds <= 1:
        return [(idx, idx)]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(idx)
    chunks = np.array_split(perm, n_folds)
    out = []
    for k in range(n_folds):
        test = chunks[k]
        train = np.concatenate([chunks[j] for j in range(n_folds) if j != k])
        out.append((np.sort(train), np.sort(test)))
    return out


class SelectionPropensity(nn.Module):
    """Logistic model for source membership given the context."""

    def __init__(self, d_w: int):
        super().__init__()
        self.linear = nn.Linear(d_w, 1)

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.linear(w).squeeze(-1))


def train_selection(
    model: SelectionPropensity,
    w_source: torch.Tensor,
    w_target: torch.Tensor,
    *,
    epochs: int = 300,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
) -> SelectionPropensity:
    """Fit the source-membership model on pooled training folds."""
    w = torch.cat([w_source, w_target], dim=0)
    y = torch.cat([
        torch.ones(w_source.size(0), device=w.device),
        torch.zeros(w_target.size(0), device=w.device),
    ], dim=0)

    opt = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        p = model(w).clamp(1e-4, 1 - 1e-4)
        loss = nn.functional.binary_cross_entropy(p, y)
        loss.backward()
        opt.step()
    return model


class TwoHeadGNNMu(nn.Module):
    """Treatment-specific response heads and graph-based spillover response."""

    def __init__(self, d_z: int, hidden: int = 64, n_levels: int = N_EXP_LEVELS):
        super().__init__()
        from torch_geometric.nn import GCNConv
        self.n_levels = n_levels

        def head(din):
            return nn.Sequential(nn.Linear(din, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))
        self.h0 = head(d_z)
        self.h1 = head(d_z)
        self.g1 = GCNConv(d_z, hidden)
        self.g2 = GCNConv(hidden, hidden)
        self.f_spill = nn.Sequential(nn.Linear(n_levels + hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, 1))

    def embed(self, z, edge_index):
        h = torch.relu(self.g1(z, edge_index))
        return torch.relu(self.g2(h, edge_index))

    def pred(self, t, e, z, h):
        tv = t.float()
        e_oh = torch.nn.functional.one_hot(e.long(), self.n_levels).float()
        dir_out = (1 - tv) * self.h0(z).squeeze(-1) + tv * self.h1(z).squeeze(-1)
        spill_out = self.f_spill(torch.cat([e_oh, h], dim=-1)).squeeze(-1)
        return dir_out + spill_out


def _train_gnn_masked(gnn, dom, train_idx, *, epochs, lr=1e-3, weight_decay=1e-4):
    """Use the full graph for message passing and training nodes for the loss."""
    opt = Adam(gnn.parameters(), lr=lr, weight_decay=weight_decay)
    dev = dom["Z"].device
    mask = torch.as_tensor(train_idx, dtype=torch.long, device=dev)
    gnn.train()
    for _ in range(epochs):
        opt.zero_grad()
        h = gnn.embed(dom["Z"], dom["edge_index"])
        pred = gnn.pred(dom["T"], dom["E"], dom["Z"], h)
        se = (pred[mask] - dom["Y"][mask]) ** 2
        loss = se.mean()
        loss.backward()
        opt.step()
    gnn.eval()
    return gnn


def gnn_crossfit_transport(
    source: Dict[str, torch.Tensor],
    target: Dict[str, torch.Tensor],
    *,
    n_folds: int = 5,
    seed: int = 0,
    gnn_epochs: int = 200,
    pi_s_epochs: int = 300,
    hidden: int = 64,
    pi_t_known: float = 0.5,
    clip_pi_s: Tuple[float, float] = (0.05, 0.95),
    clip_r: Tuple[float, float] = (0.05, 20.0),
    clip_pi_e: float = 0.02,
    mu_kind: str = "twohead",
    device: str = "cpu",
) -> Dict[str, float]:
    """Estimate direct, spillover and total effects in a target network.

    Both domains supply Z [n,d], w [n,p], edge_index [2,m] and integer
    exposure E [n]. The source also supplies treatment T [n], outcome
    Y [n] and exposure probabilities pi_E [n,levels]. The primary
    estimates are tau_dir_snshr, tau_spill_snshr and tau_total_snshr.
    """
    if mu_kind != "twohead":
        raise ValueError("The TranCE estimator uses mu_kind='twohead'.")
    set_global_determinism()
    seed_everything(seed)
    dev = torch.device(device)
    source = _to_device(source, dev)
    target = _to_device(target, dev)
    n_s, n_t = source["Z"].size(0), target["Z"].size(0)
    d_z, d_w = source["Z"].size(1), source["w"].size(1)

    g = {R: torch.zeros(n_t, device=dev) for R in EFFECTS}
    corr = {R: torch.zeros(n_s, device=dev) for R in EFFECTS}
    _CELLS = ("T1", "T0", "0lo", "0hi", "1hi")
    sw = {c: 0.0 for c in _CELLS}
    swr = {c: 0.0 for c in _CELLS}
    # Weighted moments for the self-normalised correction.
    sw2 = {c: 0.0 for c in _CELLS}   # sum w^2
    a1 = {c: 0.0 for c in _CELLS}    # sum w^2 * resid
    a2 = {c: 0.0 for c in _CELLS}    # sum w^2 * resid^2

    src_folds = _folds(n_s, n_folds, seed)
    tgt_folds = _folds(n_t, n_folds, seed + 1)
    pi1, pi0 = float(pi_t_known), 1.0 - float(pi_t_known)

    for k, ((s_tr, s_te), (t_tr, t_te)) in enumerate(zip(src_folds, tgt_folds)):
        seed_everything(seed * 1000 + k)
        gnn = TwoHeadGNNMu(d_z, hidden=hidden).to(dev)
        _train_gnn_masked(gnn, source, s_tr, epochs=gnn_epochs)
        pi_S = SelectionPropensity(d_w).to(dev)
        train_selection(pi_S, source["w"][s_tr], target["w"][t_tr], epochs=pi_s_epochs)
        pi_S.eval()

        s_te_t = torch.as_tensor(s_te, dtype=torch.long, device=dev)
        t_te_t = torch.as_tensor(t_te, dtype=torch.long, device=dev)

        with torch.no_grad():
            # Evaluate the target plug-in terms on held-out nodes.
            h_t = gnn.embed(target["Z"], target["edge_index"])
            E_t = target["E"]

            def Pt(t, e):
                tv = torch.full((n_t,), float(t), device=dev)
                ev = E_t if e is None else torch.full((n_t,), int(e), dtype=torch.long, device=dev)
                return gnn.pred(tv, ev, target["Z"], h_t)
            plug = {"dir": Pt(1, None) - Pt(0, None),
                    "spill": Pt(0, EXP_HIGH) - Pt(0, EXP_LOW),
                    "total": Pt(1, EXP_HIGH) - Pt(0, EXP_LOW)}
            for R in EFFECTS:
                g[R].index_copy_(0, t_te_t, plug[R][t_te_t])

            # Use the paired held-out source fold for the residual correction.
            h_s = gnn.embed(source["Z"], source["edge_index"])
            T, E, Y = source["T"], source["E"], source["Y"]

            def Ps(t, e):
                tv = torch.full((n_s,), float(t), device=dev)
                ev = E if e is None else torch.full((n_s,), int(e), dtype=torch.long, device=dev)
                return gnn.pred(tv, ev, source["Z"], h_s)
            mu_obs = gnn.pred(T, E, source["Z"], h_s)
            resid_obs = Y - mu_obs
            pi_s_vals = pi_S(source["w"]).clamp(*clip_pi_s)
            r_vals = ((1 - pi_s_vals) / pi_s_vals).clamp(*clip_r)

            kappa_dir = (T == 1).float() / pi1 - (T == 0).float() / pi0
            corr_dir = r_vals * kappa_dir * resid_obs

            def cell_corr(t, e, piT):
                pe = source["pi_E"][:, e].clamp_min(clip_pi_e)
                ind = ((T == t) & (E == e)).float()
                return r_vals * ind / (piT * pe) * (Y - Ps(t, e))
            corr_spill = cell_corr(0, EXP_HIGH, pi0) - cell_corr(0, EXP_LOW, pi0)
            corr_total = cell_corr(1, EXP_HIGH, pi1) - cell_corr(0, EXP_LOW, pi0)
            kcorr = {"dir": corr_dir, "spill": corr_spill, "total": corr_total}
            for R in EFFECTS:
                corr[R].index_copy_(0, s_te_t, kcorr[R][s_te_t])

            # Accumulate the numerator and denominator for each contrast.
            sel = s_te_t
            w1 = (r_vals * (T == 1).float() / pi1)[sel]
            w0 = (r_vals * (T == 0).float() / pi0)[sel]
            ro = resid_obs[sel]
            for nm_, w_ in (("T1", w1), ("T0", w0)):
                sw[nm_] += float(w_.sum())
                swr[nm_] += float((w_ * ro).sum())
                w2 = w_ * w_
                sw2[nm_] += float(w2.sum())
                a1[nm_] += float((w2 * ro).sum())
                a2[nm_] += float((w2 * ro * ro).sum())
            for (t_, e_, nm, piT) in [(0, EXP_LOW, "0lo", pi0), (0, EXP_HIGH, "0hi", pi0),
                                      (1, EXP_HIGH, "1hi", pi1)]:
                pe = source["pi_E"][:, e_].clamp_min(clip_pi_e)
                ind = ((T == t_) & (E == e_)).float()
                wc = (r_vals * ind / (piT * pe))[sel]
                rc = (Y - Ps(t_, e_))[sel]
                sw[nm] += float(wc.sum())
                swr[nm] += float((wc * rc).sum())
                wc2 = wc * wc
                sw2[nm] += float(wc2.sum())
                a1[nm] += float((wc2 * rc).sum())
                a2[nm] += float((wc2 * rc * rc).sum())

    def _cell(nm):
        return swr[nm] / sw[nm] if sw[nm] > 1e-12 else 0.0
    sn_corr = {"dir": _cell("T1") - _cell("T0"),
               "spill": _cell("0hi") - _cell("0lo"),
               "total": _cell("1hi") - _cell("0lo")}

    def _cellvar(nm):
        # Hajek ratio variance sum_i w_i^2 (resid_i - ratio)^2 / (sum w)^2
        if sw[nm] <= 1e-12:
            return 0.0
        ratio = swr[nm] / sw[nm]
        return (a2[nm] - 2.0 * ratio * a1[nm] + ratio * ratio * sw2[nm]) / (sw[nm] ** 2)
    var_csn = {"dir": _cellvar("T1") + _cellvar("T0"),
               "spill": _cellvar("0hi") + _cellvar("0lo"),
               "total": _cellvar("1hi") + _cellvar("0lo")}

    out: Dict[str, float] = {"n_folds": int(n_folds)}
    for R in EFFECTS:
        plug_in = float(g[R].mean())
        dr_correction = float(corr[R].sum()) / n_t
        var_src = float((corr[R] ** 2).sum()) / (n_t ** 2)
        out[f"tau_{R}_plug"] = plug_in
        out[f"tau_{R}_dr"] = plug_in + dr_correction
        out[f"tau_{R}_sn"] = plug_in + sn_corr[R]
        c_sn = sn_corr[R]
        js = max(0.0, 1.0 - var_src / (c_sn * c_sn + 1e-12))
        out[f"tau_{R}_snshr"] = plug_in + c_sn * js
        js2 = max(0.0, 1.0 - var_csn[R] / (c_sn * c_sn + 1e-12))
        out[f"tau_{R}_snshr2"] = plug_in + c_sn * js2
        out[f"corrsn_{R}"] = c_sn
        out[f"js_{R}"] = js
        out[f"js2_{R}"] = js2
        out[f"varsrc_{R}"] = var_src
        out[f"varcsn_{R}"] = var_csn[R]
        # Wald intervals for the shrinkage estimator.
        # V_hat* = (1/n*^2)[ sum_target (g - gbar)^2 + sum_source corr^2 ]
        var_tgt = float(((g[R] - g[R].mean()) ** 2).sum()) / (n_t ** 2)
        se = (var_tgt + var_src) ** 0.5
        out[f"se_{R}"] = se
        out[f"ci_low_{R}"] = out[f"tau_{R}_snshr"] - 1.96 * se
        out[f"ci_high_{R}"] = out[f"tau_{R}_snshr"] + 1.96 * se
        out[f"half_{R}"] = 1.96 * se
    return out
