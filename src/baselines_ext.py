"""External competitors: IGL (invariant graph learning) and Hoshino-style
network-unobserved transfer.

Neither ships integrated source here, so these are faithful-in-spirit
reimplementations of the published mechanism, clearly labelled as such in the
paper. Both expose the same dict interface as baselines.tarnet_estimate:
returns {tau_{R}_dr, tau_{R}_plug} so run.py can score |bias| identically.

IGL (Sui et al. 2024): the mechanism is an outcome representation made INVARIANT
across environments, so a single predictor is stable under graph shift, then
applied zero-shot to the target with NO transport reweighting (invariance is
meant to absorb the shift). We build environments from source degree terciles
(structural environments, the natural axis of graph OOD) and train the
single-stream outcome model with a V-REx penalty (Krueger et al. 2021): the
variance of the per-environment risks is penalised so the risk-minimiser is the
same across environments. Effects are read off as plug-in contrasts on the
target, exactly like our plug-in but with the invariant outcome model.

Hoshino (2025): transfers a networked-intervention effect when the TARGET
NETWORK IS UNOBSERVED, which yields partial identification. Operationalised
faithfully: the estimator may use the target covariate marginal but NOT the
target structural features (F_str, Z_bar) or exposure E, because the target
graph is unseen. It therefore transports source contrasts reweighted by a
COVARIATE-ONLY density ratio and evaluated at the SOURCE structural/exposure
context (it cannot adapt structure to the target). We report its point estimate
(the analogue of the partial-ID interval midpoint) for a |bias| comparison.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

from .baselines import SingleStreamMu
from .data import EXP_LOW, EXP_HIGH


def _contrasts_from_mu(mu, dom) -> Dict[str, float]:
    """Plug-in dir/spill/total contrasts of an outcome model on a domain."""
    n = dom["Z"].size(0)
    dev = dom["Z"].device
    def ev(t, e):
        t_vec = torch.full((n,), float(t), device=dev)
        e_vec = dom["E"] if e is None else torch.full((n,), int(e), dtype=torch.long, device=dev)
        return mu(t_vec, e_vec, dom["Z"], dom["F_str"], dom["Z_bar"])
    with torch.no_grad():
        dir_c = (ev(1, None) - ev(0, None)).mean().item()
        spill_c = (ev(0, EXP_HIGH) - ev(0, EXP_LOW)).mean().item()
        total_c = (ev(1, EXP_HIGH) - ev(0, EXP_LOW)).mean().item()
    return {"dir": dir_c, "spill": spill_c, "total": total_c}


# ----------------------------------------------------------------------------
# IGL: invariant-risk outcome model across structural environments
# ----------------------------------------------------------------------------
def igl_estimate(source, target, *, epochs: int = 300, lr: float = 1e-3,
                 weight_decay: float = 1e-4, hidden: int = 64, vrex_beta: float = 10.0,
                 n_env: int = 3, device: str = "cpu", seed: int = 0) -> Dict[str, float]:
    dev = torch.device(device)
    src = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in source.items()}
    tgt = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in target.items()}
    torch.manual_seed(seed)

    d_z, d_f, d_zb = src["Z"].size(1), src["F_str"].size(1), src["Z_bar"].size(1)
    mu = SingleStreamMu(d_z, d_f, d_zb, hidden=hidden).to(dev)
    opt = Adam(mu.parameters(), lr=lr, weight_decay=weight_decay)

    # environments = source degree terciles (structural OOD axis)
    deg = src["F_str"][:, 0]
    q1, q2 = torch.quantile(deg, 1 / 3.), torch.quantile(deg, 2 / 3.)
    env = torch.zeros_like(deg, dtype=torch.long)
    env[deg >= q1] = 1
    env[deg >= q2] = 2

    mu.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = mu(src["T"], src["E"], src["Z"], src["F_str"], src["Z_bar"])
        se = (pred - src["Y"]) ** 2
        risks = []
        for e in range(n_env):
            m = env == e
            if m.any():
                risks.append(se[m].mean())
        risks = torch.stack(risks)
        loss = risks.mean() + vrex_beta * risks.var()   # V-REx invariance penalty
        loss.backward()
        opt.step()
    mu.eval()

    c = _contrasts_from_mu(mu, tgt)   # zero-shot plug-in on target, no reweighting
    out = {"method": "igl"}
    for R in ("dir", "spill", "total"):
        out[f"tau_{R}_dr"] = c[R]
        out[f"tau_{R}_plug"] = c[R]
    return out


# ----------------------------------------------------------------------------
# Hoshino: transfer with the target network UNOBSERVED (covariate-only transport)
# ----------------------------------------------------------------------------
def hoshino_estimate(source, target, *, epochs: int = 200, lr: float = 1e-3,
                     weight_decay: float = 1e-4, hidden: int = 64,
                     clip_r=(0.05, 20.0), device: str = "cpu", seed: int = 0) -> Dict[str, float]:
    dev = torch.device(device)
    src = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in source.items()}
    tgt = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in target.items()}
    torch.manual_seed(seed)

    d_z, d_f, d_zb = src["Z"].size(1), src["F_str"].size(1), src["Z_bar"].size(1)
    mu = SingleStreamMu(d_z, d_f, d_zb, hidden=hidden).to(dev)
    opt = Adam(mu.parameters(), lr=lr, weight_decay=weight_decay)
    mu.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = mu(src["T"], src["E"], src["Z"], src["F_str"], src["Z_bar"])
        loss = nn.functional.mse_loss(pred, src["Y"])
        loss.backward(); opt.step()
    mu.eval()

    # Target network UNOBSERVED: reweight source units by a COVARIATE-ONLY
    # density ratio (logistic of domain on Z alone), then evaluate source
    # contrasts at the SOURCE structural/exposure context (cannot use target
    # F_str, Z_bar, E). This is the network-unobserved transport.
    clf = nn.Linear(d_z, 1).to(dev)
    copt = Adam(clf.parameters(), lr=1e-2, weight_decay=1e-3)
    Zc = torch.cat([src["Z"], tgt["Z"]], 0)
    yc = torch.cat([torch.ones(src["Z"].size(0), device=dev),
                    torch.zeros(tgt["Z"].size(0), device=dev)])
    for _ in range(300):
        copt.zero_grad()
        p = torch.sigmoid(clf(Zc).squeeze(-1)).clamp(1e-4, 1 - 1e-4)
        nn.functional.binary_cross_entropy(p, yc).backward(); copt.step()
    with torch.no_grad():
        ps = torch.sigmoid(clf(src["Z"]).squeeze(-1)).clamp(0.05, 0.95)
        w = ((1 - ps) / ps).clamp(*clip_r)
        w = w / w.mean()                                  # self-normalise

    n = src["Z"].size(0)
    def ev(t, e):
        t_vec = torch.full((n,), float(t), device=dev)
        e_vec = src["E"] if e is None else torch.full((n,), int(e), dtype=torch.long, device=dev)
        return mu(t_vec, e_vec, src["Z"], src["F_str"], src["Z_bar"])
    with torch.no_grad():
        dir_c = (w * (ev(1, None) - ev(0, None))).mean().item()
        spill_c = (w * (ev(0, EXP_HIGH) - ev(0, EXP_LOW))).mean().item()
        total_c = (w * (ev(1, EXP_HIGH) - ev(0, EXP_LOW))).mean().item()
    out = {"method": "hoshino"}
    for R, c in (("dir", dir_c), ("spill", spill_c), ("total", total_c)):
        out[f"tau_{R}_dr"] = c
        out[f"tau_{R}_plug"] = c
    return out


# ----------------------------------------------------------------------------
# NetEst: GNN outcome model, source-trained, applied zero-shot (no transport)
# ----------------------------------------------------------------------------
def netest_estimate(source, target, *, epochs: int = 200, lr: float = 1e-3,
                    weight_decay: float = 1e-4, hidden: int = 64,
                    device: str = "cpu", seed: int = 0) -> Dict[str, float]:
    """NetEst-style network causal estimator (Jiang and Sun 2022): a graph
    convolutional encoder over node covariates builds a neighbourhood
    representation, an MLP head predicts the outcome from (own treatment,
    exposure, representation), trained on the source and applied zero-shot to the
    target with NO transport correction. Faithful-in-spirit reimplementation. The
    GNN message-passes on the actual source/target graph, so it sees more of the
    neighbourhood than the hand-crafted w, but it has no density-ratio correction
    for the source-to-target shift."""
    import torch.nn as nn
    from torch_geometric.nn import GCNConv
    from .data import N_EXP_LEVELS
    dev = torch.device(device)
    torch.manual_seed(seed)
    d_z = source["Z"].size(1)

    class GNNMu(nn.Module):
        def __init__(self):
            super().__init__()
            self.g1 = GCNConv(d_z, hidden)
            self.g2 = GCNConv(hidden, hidden)
            self.head = nn.Sequential(
                nn.Linear(1 + N_EXP_LEVELS + hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, 1))

        def embed(self, z, ei):
            h = torch.relu(self.g1(z, ei))
            return torch.relu(self.g2(h, ei))

        def pred(self, t, e, h):
            t_in = t.float().unsqueeze(-1)
            e_oh = torch.nn.functional.one_hot(e.long(), N_EXP_LEVELS).float()
            return self.head(torch.cat([t_in, e_oh, h], dim=-1)).squeeze(-1)

    m = GNNMu().to(dev)
    opt = Adam(m.parameters(), lr=lr, weight_decay=weight_decay)
    zs, eis = source["Z"].to(dev), source["edge_index"].to(dev)
    ts, es, ys = source["T"].to(dev), source["E"].to(dev), source["Y"].to(dev)
    m.train()
    for _ in range(epochs):
        opt.zero_grad()
        h = m.embed(zs, eis)
        nn.functional.mse_loss(m.pred(ts, es, h), ys).backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        ht = m.embed(target["Z"].to(dev), target["edge_index"].to(dev))
        n = ht.size(0)
        Enat = target["E"].to(dev)

        def P(t, e):
            tv = torch.full((n,), float(t), device=dev)
            ev = Enat if e is None else torch.full((n,), int(e), dtype=torch.long, device=dev)
            return m.pred(tv, ev, ht)
        dir_c = (P(1, None) - P(0, None)).mean().item()
        spill_c = (P(0, EXP_HIGH) - P(0, EXP_LOW)).mean().item()
        total_c = (P(1, EXP_HIGH) - P(0, EXP_LOW)).mean().item()
    out = {"method": "netest"}
    for R, c in (("dir", dir_c), ("spill", spill_c), ("total", total_c)):
        out[f"tau_{R}_dr"] = c
        out[f"tau_{R}_plug"] = c
    return out


# ----------------------------------------------------------------------------
# Pure IPW / Horvitz-Thompson transport: no outcome model, reweighting only
# ----------------------------------------------------------------------------
def ipw_estimate(source, target, *, epochs: int = 300, lr: float = 1e-2,
                 weight_decay: float = 1e-3, clip_r=(0.05, 20.0),
                 clip_pi_e: float = 0.02, pi_t: float = 0.5,
                 device: str = "cpu", seed: int = 0) -> Dict[str, float]:
    """Horvitz-Thompson transport with NO outcome model: the target effect is a
    pure inverse-propensity-weighted average of source outcomes, with the
    source-to-target density ratio times the known treatment/exposure propensity.
    High variance; included to show the outcome model is necessary."""
    import torch.nn as nn
    dev = torch.device(device)
    torch.manual_seed(seed)
    d_w = source["w"].size(1)
    clf = nn.Linear(d_w, 1).to(dev)
    opt = Adam(clf.parameters(), lr=lr, weight_decay=weight_decay)
    wc = torch.cat([source["w"], target["w"]], 0).to(dev)
    yc = torch.cat([torch.ones(source["w"].size(0)),
                    torch.zeros(target["w"].size(0))]).to(dev)
    for _ in range(epochs):
        opt.zero_grad()
        p = torch.sigmoid(clf(wc).squeeze(-1)).clamp(1e-4, 1 - 1e-4)
        nn.functional.binary_cross_entropy(p, yc).backward()
        opt.step()
    with torch.no_grad():
        ps = torch.sigmoid(clf(source["w"].to(dev)).squeeze(-1)).clamp(0.05, 0.95)
        r = ((1 - ps) / ps).clamp(*clip_r)
    n_t = target["Z"].size(0)
    T, E, Y = source["T"].to(dev), source["E"].to(dev), source["Y"].to(dev)
    pi_E = source["pi_E"].to(dev)
    pi1, pi0 = pi_t, 1.0 - pi_t

    def cell(t, e, piT):
        pe = pi_E[:, e].clamp_min(clip_pi_e)
        ind = ((T == t) & (E == e)).float()
        return float((r * ind / (piT * pe) * Y).sum()) / n_t
    dir_c = float((r * ((T == 1).float() / pi1 - (T == 0).float() / pi0) * Y).sum()) / n_t
    spill_c = cell(0, EXP_HIGH, pi0) - cell(0, EXP_LOW, pi0)
    total_c = cell(1, EXP_HIGH, pi1) - cell(0, EXP_LOW, pi0)
    out = {"method": "ipw"}
    for R, c in (("dir", dir_c), ("spill", spill_c), ("total", total_c)):
        out[f"tau_{R}_dr"] = c
        out[f"tau_{R}_plug"] = c
    return out


# ----------------------------------------------------------------------------
# NetEst (full): GCN + adversarial treatment-balancing, author-style config
# ----------------------------------------------------------------------------
class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lambd * g, None


def netest_full_estimate(source, target, *, epochs: int = 200, hidden: int = 128,
                         lr: float = 1e-3, weight_decay: float = 1e-4, adv: float = 1.0,
                         device: str = "cpu", seed: int = 0) -> Dict[str, float]:
    """Faithful NetEst (Jiang and Sun 2022): GCN representation + ADVERSARIAL
    treatment balancing (a discriminator predicts T from the representation, the
    encoder is trained against it via a gradient-reversal layer) + outcome head,
    with the authors' wider default (hidden 128). Source-trained, applied
    zero-shot to the target, no transport correction."""
    import torch.nn as nn
    from torch_geometric.nn import GCNConv
    from .data import N_EXP_LEVELS
    dev = torch.device(device)
    torch.manual_seed(seed)
    d_z = source["Z"].size(1)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.g1 = GCNConv(d_z, hidden)
            self.g2 = GCNConv(hidden, hidden)
            self.head = nn.Sequential(nn.Linear(1 + N_EXP_LEVELS + hidden, hidden),
                                      nn.ReLU(), nn.Linear(hidden, 1))
            self.disc = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                      nn.Linear(hidden, 1))   # predicts T from rep

        def embed(self, z, ei):
            h = torch.relu(self.g1(z, ei))
            return torch.relu(self.g2(h, ei))

        def pred(self, t, e, h):
            t_in = t.float().unsqueeze(-1)
            e_oh = torch.nn.functional.one_hot(e.long(), N_EXP_LEVELS).float()
            return self.head(torch.cat([t_in, e_oh, h], dim=-1)).squeeze(-1)

    m = Net().to(dev)
    opt = Adam(m.parameters(), lr=lr, weight_decay=weight_decay)
    zs, eis = source["Z"].to(dev), source["edge_index"].to(dev)
    ts, es, ys = source["T"].to(dev), source["E"].to(dev), source["Y"].to(dev)
    m.train()
    for _ in range(epochs):
        opt.zero_grad()
        h = m.embed(zs, eis)
        out_loss = nn.functional.mse_loss(m.pred(ts, es, h), ys)
        # adversarial treatment balancing via gradient reversal
        t_logit = m.disc(_GRL.apply(h, adv)).squeeze(-1)
        bal_loss = nn.functional.binary_cross_entropy_with_logits(t_logit, ts.float())
        (out_loss + bal_loss).backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        ht = m.embed(target["Z"].to(dev), target["edge_index"].to(dev))
        n = ht.size(0)
        Enat = target["E"].to(dev)

        def P(t, e):
            tv = torch.full((n,), float(t), device=dev)
            ev = Enat if e is None else torch.full((n,), int(e), dtype=torch.long, device=dev)
            return m.pred(tv, ev, ht)
        dir_c = (P(1, None) - P(0, None)).mean().item()
        spill_c = (P(0, EXP_HIGH) - P(0, EXP_LOW)).mean().item()
        total_c = (P(1, EXP_HIGH) - P(0, EXP_LOW)).mean().item()
    out = {"method": "netest_full"}
    for R, c in (("dir", dir_c), ("spill", spill_c), ("total", total_c)):
        out[f"tau_{R}_dr"] = c
        out[f"tau_{R}_plug"] = c
    return out
