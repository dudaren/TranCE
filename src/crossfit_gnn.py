"""Cross-fitted doubly-robust transport with a GNN outcome model.

Motivation
----------
The transport correction is orthogonal to the choice of outcome model. On the
real Twitch networks a graph-convolutional outcome model (NetEst-style) fits the
neighbourhood better than the hand-crafted context w, so we make the GNN the
outcome model of OUR estimator and add the cross-fitted, self-normalised,
shrinkage transport correction on top. Then the no-transport GNN (NetEst) is
exactly our outcome model without the correction, an ablation that ours
dominates under shift and ties under no shift (the shrinkage reverts).

Transductive cross-fitting
--------------------------
A GNN cannot be trained on a node subset without breaking message passing, so we
keep the FULL source graph and mask the training loss to the training-fold
nodes, then evaluate the influence terms on the held-out nodes. The GNN trained
on the source is applied zero-shot to the target graph for the plug-in term.
Selection propensity / density ratio use w and are unchanged from crossfit.py.

Returns the same keys as crossfit.crossfit_transport for the reported effects:
  tau_{R}_plug, tau_{R}_dr, tau_{R}_sn, tau_{R}_snshr  (R in dir/spill/total)
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

from .data import EXP_LOW, EXP_HIGH, N_EXP_LEVELS
from .models import SelectionPropensity
from .train import train_selection
from .crossfit import _folds, _subset, _to_device

EFFECTS = ("dir", "spill", "total")


class GNNMu(nn.Module):
    """GCN encoder over node covariates + MLP head on (t, onehot(e), embedding)."""

    def __init__(self, d_z: int, hidden: int = 64, n_levels: int = N_EXP_LEVELS):
        super().__init__()
        from torch_geometric.nn import GCNConv
        self.n_levels = n_levels
        self.g1 = GCNConv(d_z, hidden)
        self.g2 = GCNConv(hidden, hidden)
        self.head = nn.Sequential(
            nn.Linear(1 + n_levels + hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))

    def embed(self, z, edge_index):
        h = torch.relu(self.g1(z, edge_index))
        return torch.relu(self.g2(h, edge_index))

    def pred(self, t, e, z, h):           # z unused (single-stream); kept for a uniform API
        t_in = t.float().unsqueeze(-1)
        e_oh = torch.nn.functional.one_hot(e.long(), self.n_levels).float()
        return self.head(torch.cat([t_in, e_oh, h], dim=-1)).squeeze(-1)


class TwoStreamGNNMu(nn.Module):
    """Additive direct + spillover decomposition: a clean MLP estimates the
    own-treatment (direct) response f_dir(t, z), and a GCN estimates the
    neighbourhood (spillover) response f_spill(onehot(e), GCN(z)). mu = f_dir +
    f_spill. The direct contrast flips t in f_dir only (no graph, low variance),
    the spillover contrast moves e in f_spill only (graph-aware), so each effect
    is read by the stream best suited to it."""

    def __init__(self, d_z: int, hidden: int = 64, n_levels: int = N_EXP_LEVELS):
        super().__init__()
        from torch_geometric.nn import GCNConv
        self.n_levels = n_levels
        self.f_dir = nn.Sequential(nn.Linear(1 + d_z, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU(),
                                   nn.Linear(hidden, 1))
        self.g1 = GCNConv(d_z, hidden)
        self.g2 = GCNConv(hidden, hidden)
        self.f_spill = nn.Sequential(nn.Linear(n_levels + hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, 1))

    def embed(self, z, edge_index):
        h = torch.relu(self.g1(z, edge_index))
        return torch.relu(self.g2(h, edge_index))

    def pred(self, t, e, z, h):
        t_in = t.float().unsqueeze(-1)
        e_oh = torch.nn.functional.one_hot(e.long(), self.n_levels).float()
        dir_out = self.f_dir(torch.cat([t_in, z], dim=-1)).squeeze(-1)
        spill_out = self.f_spill(torch.cat([e_oh, h], dim=-1)).squeeze(-1)
        return dir_out + spill_out


class TwoHeadGNNMu(nn.Module):
    """Two-stream model with a TARNet-style two-head direct stream: separate
    potential-outcome heads h0(z), h1(z) replace the single f_dir(t, z), so the
    treatment indicator is not washed out inside a shared representation. The
    spillover stream is unchanged, and mu = (1-t) h0(z) + t h1(z) +
    f_spill(onehot(e), GCN(z)). This targets the direct-effect bias, where a
    single-input direct MLP trails a dedicated two-head estimator."""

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


class TwoHeadNoExpGNNMu(TwoHeadGNNMu):
    """Deliberately MISSPECIFIED two-head GNN: identical to TwoHeadGNNMu but the
    spillover head ignores the exposure e, so its spillover contrast is
    structurally zero. Isolates what the DR correction recovers on the
    propensity side (double robustness in the two-stream architecture)."""

    def __init__(self, d_z, hidden=64, n_levels=N_EXP_LEVELS):
        super().__init__(d_z, hidden=hidden, n_levels=n_levels)
        self.f_spill = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, 1))

    def pred(self, t, e, z, h):
        tv = t.float()
        dir_out = (1 - tv) * self.h0(z).squeeze(-1) + tv * self.h1(z).squeeze(-1)
        spill_out = self.f_spill(h).squeeze(-1)     # ignores e -> spill contrast 0
        return dir_out + spill_out


class GraphAwareMu(nn.Module):
    """Graph-aware outcome model with a treatment-exposure interaction. A GCN
    encodes a pre-treatment representation h(z, G), and
        mu(t,e,w) = m0(h) + t*m1(h) + m2(e,h) + t*m3(e,h).
    Unlike TwoStreamGNNMu, whose direct stream f_dir(t,z) ignores the graph, the
    direct contrast here is m1(h) + m3(e,h), so the direct effect can vary with
    graph context (structural position, neighbourhood). This tests whether a
    graph-aware direct effect helps."""

    def __init__(self, d_z: int, hidden: int = 64, n_levels: int = N_EXP_LEVELS):
        super().__init__()
        from torch_geometric.nn import GCNConv
        self.n_levels = n_levels
        self.g1 = GCNConv(d_z, hidden)
        self.g2 = GCNConv(hidden, hidden)

        def head(din):
            return nn.Sequential(nn.Linear(din, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.m0 = head(hidden)
        self.m1 = head(hidden)
        self.m2 = head(n_levels + hidden)
        self.m3 = head(n_levels + hidden)

    def embed(self, z, edge_index):
        h = torch.relu(self.g1(z, edge_index))
        return torch.relu(self.g2(h, edge_index))

    def pred(self, t, e, z, h):
        tv = t.float().unsqueeze(-1)
        e_oh = torch.nn.functional.one_hot(e.long(), self.n_levels).float()
        he = torch.cat([e_oh, h], dim=-1)
        base = self.m0(h).squeeze(-1) + tv.squeeze(-1) * self.m1(h).squeeze(-1)
        spill = self.m2(he).squeeze(-1) + tv.squeeze(-1) * self.m3(he).squeeze(-1)
        return base + spill


def _train_gnn_masked(gnn, dom, train_idx, *, epochs, lr=1e-3, weight_decay=1e-4,
                      vrex_beta=0.0):
    """Train on the full graph with the loss restricted to train_idx nodes.
    vrex_beta>0 adds a V-REx invariance penalty across degree-tercile
    environments (the variance of the per-environment risk), which makes the
    outcome model stable under covariate shift and helps the direct effect."""
    opt = Adam(gnn.parameters(), lr=lr, weight_decay=weight_decay)
    dev = dom["Z"].device
    mask = torch.as_tensor(train_idx, dtype=torch.long, device=dev)
    if vrex_beta > 0:
        deg = dom["F_str"][:, 0]
        q1, q2 = torch.quantile(deg[mask], 1 / 3.), torch.quantile(deg[mask], 2 / 3.)
        env = torch.zeros_like(deg, dtype=torch.long)
        env[deg >= q1] = 1
        env[deg >= q2] = 2
    gnn.train()
    for _ in range(epochs):
        opt.zero_grad()
        h = gnn.embed(dom["Z"], dom["edge_index"])
        pred = gnn.pred(dom["T"], dom["E"], dom["Z"], h)
        se = (pred[mask] - dom["Y"][mask]) ** 2
        loss = se.mean()
        if vrex_beta > 0:
            em = env[mask]
            risks = torch.stack([se[em == e].mean() for e in range(3) if (em == e).any()])
            loss = loss + vrex_beta * risks.var()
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
    mu_kind: str = "single",          # "single" | "twostream" (direct MLP + spill GCN)
    corrupt_weights: bool = False,    # DR stress test: drop density ratio + skew pi_E
    vrex_beta: float = 0.0,           # >0 adds invariance penalty (helps direct effect)
    device: str = "cpu",
) -> Dict[str, float]:
    from .determinism import set_global_determinism, seed_everything
    set_global_determinism()
    seed_everything(seed)
    dev = torch.device(device)
    _MU = {"single": GNNMu, "twostream": TwoStreamGNNMu,
           "twohead": TwoHeadGNNMu, "twohead_noexp": TwoHeadNoExpGNNMu,
           "interact": GraphAwareMu}[mu_kind]
    source = _to_device(source, dev)
    target = _to_device(target, dev)
    n_s, n_t = source["Z"].size(0), target["Z"].size(0)
    d_z, d_w = source["Z"].size(1), source["w"].size(1)

    g = {R: torch.zeros(n_t, device=dev) for R in EFFECTS}
    corr = {R: torch.zeros(n_s, device=dev) for R in EFFECTS}
    _CELLS = ("T1", "T0", "0lo", "0hi", "1hi")
    sw = {c: 0.0 for c in _CELLS}
    swr = {c: 0.0 for c in _CELLS}
    # accumulators for the Hajek-scale variance of the self-normalised
    # correction, used by the calibrated shrinkage snshr2
    sw2 = {c: 0.0 for c in _CELLS}   # sum w^2
    a1 = {c: 0.0 for c in _CELLS}    # sum w^2 * resid
    a2 = {c: 0.0 for c in _CELLS}    # sum w^2 * resid^2

    src_folds = _folds(n_s, n_folds, seed)
    tgt_folds = _folds(n_t, n_folds, seed + 1)
    pi1, pi0 = float(pi_t_known), 1.0 - float(pi_t_known)

    for k, ((s_tr, s_te), (t_tr, t_te)) in enumerate(zip(src_folds, tgt_folds)):
        seed_everything(seed * 1000 + k)
        gnn = _MU(d_z, hidden=hidden).to(dev)
        _train_gnn_masked(gnn, source, s_tr, epochs=gnn_epochs, vrex_beta=vrex_beta)
        pi_S = SelectionPropensity(d_w).to(dev)
        train_selection(pi_S, source["w"][s_tr], target["w"][t_tr], epochs=pi_s_epochs)
        pi_S.eval()

        s_te_t = torch.as_tensor(s_te, dtype=torch.long, device=dev)
        t_te_t = torch.as_tensor(t_te, dtype=torch.long, device=dev)

        with torch.no_grad():
            # ---- target plug-in contrasts on held-out target nodes ----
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

            # ---- source correction on held-out source nodes ----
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
            if corrupt_weights:
                r_vals = torch.ones_like(r_vals)

            kappa_dir = (T == 1).float() / pi1 - (T == 0).float() / pi0
            corr_dir = r_vals * kappa_dir * resid_obs

            def cell_corr(t, e, piT):
                if corrupt_weights:
                    pe = torch.full_like(source["pi_E"][:, e], (0.6, 0.3, 0.1)[e])
                else:
                    pe = source["pi_E"][:, e].clamp_min(clip_pi_e)
                ind = ((T == t) & (E == e)).float()
                return r_vals * ind / (piT * pe) * (Y - Ps(t, e))
            corr_spill = cell_corr(0, EXP_HIGH, pi0) - cell_corr(0, EXP_LOW, pi0)
            corr_total = cell_corr(1, EXP_HIGH, pi1) - cell_corr(0, EXP_LOW, pi0)
            kcorr = {"dir": corr_dir, "spill": corr_spill, "total": corr_total}
            for R in EFFECTS:
                corr[R].index_copy_(0, s_te_t, kcorr[R][s_te_t])

            # ---- self-normalised cell accumulators on held-out source ----
            sel = s_te_t
            w1 = (r_vals * (T == 1).float() / pi1)[sel]
            w0 = (r_vals * (T == 0).float() / pi0)[sel]
            ro = resid_obs[sel]
            for nm_, w_ in (("T1", w1), ("T0", w0)):
                sw[nm_] += float(w_.sum()); swr[nm_] += float((w_ * ro).sum())
                w2 = w_ * w_
                sw2[nm_] += float(w2.sum()); a1[nm_] += float((w2 * ro).sum())
                a2[nm_] += float((w2 * ro * ro).sum())
            for (t_, e_, nm, piT) in [(0, EXP_LOW, "0lo", pi0), (0, EXP_HIGH, "0hi", pi0),
                                      (1, EXP_HIGH, "1hi", pi1)]:
                pe = source["pi_E"][:, e_].clamp_min(clip_pi_e)
                ind = ((T == t_) & (E == e_)).float()
                wc = (r_vals * ind / (piT * pe))[sel]
                rc = (Y - Ps(t_, e_))[sel]
                sw[nm] += float(wc.sum()); swr[nm] += float((wc * rc).sum())
                wc2 = wc * wc
                sw2[nm] += float(wc2.sum()); a1[nm] += float((wc2 * rc).sum())
                a2[nm] += float((wc2 * rc * rc).sum())

    # ---- aggregate ----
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
        js = max(0.0, 1.0 - var_src / (c_sn * c_sn + 1e-12))          # current (raw-scale var)
        out[f"tau_{R}_snshr"] = plug_in + c_sn * js
        js2 = max(0.0, 1.0 - var_csn[R] / (c_sn * c_sn + 1e-12))      # fixed (Hajek-scale var)
        out[f"tau_{R}_snshr2"] = plug_in + c_sn * js2
        # ---- shrinkage diagnostics (report-only; tau values above are untouched) ----
        # js is built from the raw HT-scale var_src while it multiplies the
        # Hajek-scale c_sn, so js <= js2 by construction whenever the raw weights
        # are noisier than their self-normalised counterpart. Logging both lets a
        # run show how much of the correction each variant keeps.
        out[f"corrsn_{R}"] = c_sn
        out[f"js_{R}"] = js
        out[f"js2_{R}"] = js2
        out[f"varsrc_{R}"] = var_src
        out[f"varcsn_{R}"] = var_csn[R]
        # ---- Wald CI for the reported (snshr) estimator ----
        # V_hat* = (1/n*^2)[ sum_target (g - gbar)^2 + sum_source corr^2 ]
        # (Sec. 4.5 / Algorithm 1). New keys only; no change to existing behaviour.
        var_tgt = float(((g[R] - g[R].mean()) ** 2).sum()) / (n_t ** 2)
        se = (var_tgt + var_src) ** 0.5
        out[f"se_{R}"] = se
        out[f"ci_low_{R}"] = out[f"tau_{R}_snshr"] - 1.96 * se
        out[f"ci_high_{R}"] = out[f"tau_{R}_snshr"] + 1.96 * se
        out[f"half_{R}"] = 1.96 * se
    return out
