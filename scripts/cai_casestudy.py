"""Leave-region-out cross-network transport case study on the Cai, de Janvry &
Sadoulet (2015) weather-insurance field experiment. FULLY REAL: no simulated
outcomes anywhere. The outcome Y=takeup_survey and the direct treatment
T=intensive (a randomized information-session-intensity arm) come straight from
the survey; peer exposure is the treated-friend share on the real friendship
graph.

What this validates
-------------------
Our paper claims a cross-network transport estimator can carry a direct effect
and a peer-spillover effect estimated on SOURCE networks to a TARGET network,
using only the target's covariate/exposure distribution and NOT the target's
treatment->outcome relationship. Cai et al. randomized within THREE
geographically separate regions. So we can rotate a held-out region B, transport
from the other two regions to B, and check the transported effects against B's
OWN within-experiment (randomized) estimate -- an honest gold standard, because
region B was itself an RCT.

Causal design (see the module-level constants and functions):
  * Graph: undirected friendship graph restricted to surveyed (in-sample) nodes;
    edges to non-surveyed friends are dropped. Degree and treated-friend share
    are computed on this in-sample graph.
  * T = intensive (randomized, ~50/50 in every region -> known propensity 0.5).
  * Exposure E = treated-friend share binned into finite levels via terciles
    frozen on the SOURCE regions (paper's finite-exposure map). Isolated nodes
    (in-sample degree 0) have no exposure and are excluded from spillover.
  * DIRECT  = E_target[ mu(1,E,w) - mu(0,E,w) ]  (own T flipped, exposure fixed).
  * SPILL   = E_target[ mu(T, E=high, w) - mu(T, E=low, w) ] (own T fixed).
  * Estimator = tabular AIPW transport (Dahabreh et al. style): plug-in
    g-computation over the TARGET covariates + a density-ratio-reweighted
    residual correction over the SOURCE. Treatment propensity is KNOWN = 0.5
    (randomization). Exposure propensity for the spillover contrast is estimated
    (share is as-good-as-random given degree, which is in w). Density ratio via
    a source-vs-target logistic/boosted selection model on pre-exposure w only.
  * Gold standard (within B, valid because B was randomized): DIRECT = simple
    difference in means Y|T=1 - Y|T=0 on B; SPILL = degree-adjusted saturated OLS
    contrast high-vs-low on B (share randomized only given degree).
  * CI: village-cluster bootstrap over the SOURCE pool and the TARGET, refitting
    every nuisance each replicate. We report whether the transport CI covers the
    gold-standard point.

Run:
  CUDA_VISIBLE_DEVICES=8 python cai_casestudy.py            # torch not needed; CPU fine
  N_BOOT=200 python cai_casestudy.py                        # heavier CI
"""
from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "cai_insurance")
SEED = 20260704
N_BOOT = int(os.environ.get("N_BOOT", "150"))
REGIONS = (1, 2, 3)

COVS = ["age", "agpop", "educ", "ricearea_2010", "risk_averse",
        "literacy", "male", "disaster_prob"]
CENT = ["eigenvector", "indegree", "path_in_ind", "path_out_ind"]
# pre-exposure covariate block w used for the transport (selection) reweighting
W_COLS = COVS + CENT + ["degree"]
# full outcome-model feature block
X_COLS = ["intensive", "Ebin"] + W_COLS


# ----------------------------------------------------------------------------- data
def load_nodes() -> Tuple[pd.DataFrame, Dict[int, List[int]]]:
    """Return the surveyed node table (with in-sample degree + treated-friend
    share) and the in-sample adjacency list."""
    sv = pd.read_stata(os.path.join(DATA, "0422survey.dta"), convert_categoricals=False)
    st = pd.read_stata(os.path.join(DATA, "0422structure_all.dta"), convert_categoricals=False)
    net = pd.read_stata(os.path.join(DATA, "0422allinforawnet.dta"), convert_categoricals=False)

    sv = sv[["id", "region", "intensive", "takeup_survey", "village"] + COVS].copy()
    sv["id"] = sv["id"].astype("int64")
    sv = sv.merge(st, on="id", how="left")  # centralities; NaN if node absent

    ids = set(sv["id"].tolist())
    reg = dict(zip(sv["id"].astype("int64"), sv["region"].astype(int)))
    e = net.dropna(subset=["network_id"])[["id", "network_id"]].astype("int64")
    # restrict to in-sample nodes on BOTH ends, drop self-loops, make undirected+unique
    e = e[(e["id"].isin(ids)) & (e["network_id"].isin(ids)) & (e["id"] != e["network_id"])]
    pairs = set()
    for a, b in zip(e["id"].to_numpy(), e["network_id"].to_numpy()):
        # drop the few cross-region edges so leave-region-out isolation is exact
        if reg.get(a) != reg.get(b):
            continue
        pairs.add((a, b) if a < b else (b, a))
    adj: Dict[int, List[int]] = {i: [] for i in ids}
    for a, b in pairs:
        adj[a].append(b)
        adj[b].append(a)

    intensive = dict(zip(sv["id"], sv["intensive"].astype(float)))
    deg = np.array([len(adj[i]) for i in sv["id"]], dtype=float)
    share = np.array([
        (np.mean([intensive[f] for f in adj[i]]) if adj[i] else np.nan)
        for i in sv["id"]
    ], dtype=float)
    sv["degree"] = deg
    sv["treated_friend_share"] = share
    return sv, adj


def freeze_exposure_bins(source_share: np.ndarray) -> np.ndarray:
    """Two internal cut points (terciles) frozen on SOURCE non-isolated shares.
    Bin 0 = low, 1 = mid, 2 = high."""
    s = source_share[~np.isnan(source_share)]
    return np.quantile(s, [1.0 / 3, 2.0 / 3])


def assign_bins(share: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Map a share to {0,1,2}; NaN (isolated) stays NaN."""
    out = np.full_like(share, np.nan, dtype=float)
    ok = ~np.isnan(share)
    out[ok] = np.digitize(share[ok], cuts)  # 0,1,2
    return out


# ------------------------------------------------------------------- nuisance models
def fit_mu(df: pd.DataFrame, seed: int) -> HistGradientBoostingRegressor:
    X = df[X_COLS].to_numpy(dtype=float)
    y = df["takeup_survey"].to_numpy(dtype=float)
    m = HistGradientBoostingRegressor(max_iter=120, max_depth=3, learning_rate=0.08,
                                      min_samples_leaf=25, random_state=seed)
    return m.fit(X, y)


def mu_at(mu, df: pd.DataFrame, t_val, e_val) -> np.ndarray:
    """Predict mu at a counterfactual own-T and exposure bin (None = keep own)."""
    d = df[X_COLS].copy()
    if t_val is not None:
        d["intensive"] = float(t_val)
    if e_val is not None:
        d["Ebin"] = float(e_val)
    return mu.predict(d.to_numpy(dtype=float))


def fit_selection(src: pd.DataFrame, tgt: pd.DataFrame, seed: int):
    """P(source | w) on pre-exposure covariates; density ratio p_t/p_s uses odds."""
    Xs = src[W_COLS].to_numpy(dtype=float)
    Xt = tgt[W_COLS].to_numpy(dtype=float)
    X = np.vstack([Xs, Xt])
    y = np.r_[np.ones(len(Xs)), np.zeros(len(Xt))]  # 1 = source
    clf = HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.08,
                                         min_samples_leaf=25, random_state=seed).fit(X, y)
    return clf


def density_ratio_on_source(clf, src: pd.DataFrame,
                            n_src: int, n_tgt: int,
                            clip=(0.02, 50.0)) -> np.ndarray:
    """Transport weight on source rows = odds P(tgt|w)/P(src|w).

    The classifier is fit on the pooled sample, so the odds already carries the
    empirical n_tgt/n_src prior. With the /n_tgt-normalized correction this odds
    equals the density-ratio-weighted source average, matching the crossfit
    convention. Do NOT rescale by n_src/n_tgt (that double-counts the prior)."""
    p_src = clf.predict_proba(src[W_COLS].to_numpy(dtype=float))[:, 1]
    p_src = np.clip(p_src, 0.02, 0.98)
    r = (1.0 - p_src) / p_src
    return np.clip(r, *clip)


# ---------------------------------------------------------------- transport estimators
def transport_direct(src: pd.DataFrame, tgt: pd.DataFrame, seed: int,
                     pi_t: float = 0.5) -> float:
    """AIPW transport of the DIRECT effect. Own T flipped, exposure held at each
    node's own bin. Treatment propensity KNOWN (randomized)."""
    mu = fit_mu(src, seed)
    n_t = len(tgt)
    # plug-in g-computation over TARGET covariates (own exposure kept)
    plug = mu_at(mu, tgt, 1.0, None) - mu_at(mu, tgt, 0.0, None)
    plug_in = float(plug.mean())
    # density-ratio reweighted residual correction over SOURCE
    clf = fit_selection(src, tgt, seed)
    r = density_ratio_on_source(clf, src, len(src), n_t)
    mu_obs = mu_at(mu, src, None, None)
    resid = src["takeup_survey"].to_numpy(dtype=float) - mu_obs
    T = src["intensive"].to_numpy(dtype=float)
    corr = r * (T / pi_t - (1 - T) / (1 - pi_t)) * resid
    return plug_in + float(corr.sum()) / n_t


def transport_spillover(src: pd.DataFrame, tgt: pd.DataFrame, seed: int) -> float:
    """AIPW transport of the SPILLOVER effect (E=high vs E=low, own T fixed).
    Exposure propensity ESTIMATED on source (share as-good-as-random given
    degree, which is in w). Restricted to non-isolated nodes in {low,high}."""
    s2 = src[src["Ebin"].isin([0.0, 2.0])].copy()
    mu = fit_mu(src, seed)  # mu fit on all source (uses full exposure range)
    t2 = tgt[~tgt["Ebin"].isna()].copy()
    n_t = len(t2)
    # plug-in contrast over TARGET at each node's own T
    plug = mu_at(mu, t2, None, 2.0) - mu_at(mu, t2, None, 0.0)
    plug_in = float(plug.mean())
    # exposure propensity p(E=high | w) among source {low,high}
    Xh = s2[W_COLS].to_numpy(dtype=float)
    yh = (s2["Ebin"].to_numpy(dtype=float) == 2.0).astype(float)
    if yh.min() == yh.max():
        return plug_in
    pe_clf = HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.08,
                                            min_samples_leaf=25, random_state=seed).fit(Xh, yh)
    pe = np.clip(pe_clf.predict_proba(Xh)[:, 1], 0.05, 0.95)
    # density ratio for transport, on the {low,high} source subset
    clf = fit_selection(s2, t2, seed)
    r = density_ratio_on_source(clf, s2, len(s2), n_t)
    mu_obs = mu_at(mu, s2, None, None)
    resid = s2["takeup_survey"].to_numpy(dtype=float) - mu_obs
    Ehi = yh
    corr = r * (Ehi / pe - (1 - Ehi) / (1 - pe)) * resid
    return plug_in + float(corr.sum()) / n_t


# --------------------------------------------------------------------- gold standard
def gold_direct(B: pd.DataFrame) -> float:
    """Within-B randomized diff in means for the direct effect."""
    y = B["takeup_survey"].to_numpy(dtype=float)
    t = B["intensive"].to_numpy(dtype=float)
    return float(y[t == 1].mean() - y[t == 0].mean())


def gold_spillover(B: pd.DataFrame) -> float:
    """Within-B degree-adjusted saturated OLS contrast high-vs-low (share
    randomized only given degree). Restricted to non-isolated {low,high}."""
    b = B[B["Ebin"].isin([0.0, 2.0])].copy()
    ehi = (b["Ebin"].to_numpy(dtype=float) == 2.0).astype(float)
    y = b["takeup_survey"].to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(b)), ehi,
                         b["intensive"].to_numpy(dtype=float),
                         b["degree"].to_numpy(dtype=float)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(coef[1])  # coefficient on 1{E=high}


# --------------------------------------------------------------------- bootstrap CI
def cluster_resample(df: pd.DataFrame, rng: np.random.RandomState) -> pd.DataFrame:
    """Village-cluster bootstrap: resample villages with replacement."""
    key = df["region"].astype(int).astype(str) + "_" + df["village"].astype(int).astype(str)
    villages = key.unique()
    drawn = rng.choice(villages, size=len(villages), replace=True)
    groups = {v: df[key == v] for v in villages}
    return pd.concat([groups[v] for v in drawn], ignore_index=True)


def bootstrap_ci(src: pd.DataFrame, tgt: pd.DataFrame, kind: str,
                 n_boot: int, seed: int) -> Tuple[float, float, np.ndarray]:
    rng = np.random.RandomState(seed)
    fn = transport_direct if kind == "direct" else transport_spillover
    vals = []
    for b in range(n_boot):
        sb = cluster_resample(src, rng)
        tb = cluster_resample(tgt, rng)
        try:
            vals.append(fn(sb, tb, seed + b + 1))
        except Exception:
            continue
    arr = np.asarray(vals, dtype=float)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return float(lo), float(hi), arr


# --------------------------------------------------------------------------- driver
def main():
    np.random.seed(SEED)
    nodes, _ = load_nodes()

    print("=" * 84)
    print("Cai et al. (2015) weather-insurance -- leave-region-out cross-network transport")
    print("FULLY REAL outcomes (takeup_survey). T = intensive (randomized, pi=0.5).")
    print("=" * 84)
    print("\nRegion balance (surveyed nodes):")
    for R in REGIONS:
        d = nodes[nodes.region == R]
        iso = int((d.degree == 0).sum())
        print(f"  region {R}: n={len(d):4d}  intensive_mean={d.intensive.mean():.3f}  "
              f"takeup_mean={d.takeup_survey.mean():.3f}  mean_deg={d.degree.mean():.2f}  "
              f"isolated={iso}")
    tot_edges = int(nodes.degree.sum() // 2)
    print(f"  in-sample undirected edges: {tot_edges}")

    rows = []
    for B in REGIONS:
        src_raw = nodes[nodes.region != B].copy()
        tgt_raw = nodes[nodes.region == B].copy()

        # freeze exposure bins on SOURCE, apply to both
        cuts = freeze_exposure_bins(src_raw["treated_friend_share"].to_numpy())
        for d in (src_raw, tgt_raw):
            d["Ebin"] = assign_bins(d["treated_friend_share"].to_numpy(), cuts)

        for kind, tfn, gfn in (("direct", transport_direct, gold_direct),
                               ("spill", transport_spillover, gold_spillover)):
            trans = tfn(src_raw, tgt_raw, SEED)
            gold = gfn(tgt_raw)
            lo, hi, _ = bootstrap_ci(src_raw, tgt_raw, kind, N_BOOT, SEED + B)
            covered = int(lo <= gold <= hi)
            rows.append({"held_out_B": B, "effect": kind, "transported": trans,
                         "gold": gold, "abs_agree": abs(trans - gold),
                         "ci_lo": lo, "ci_hi": hi, "covers_gold": covered})

    print("\n" + "=" * 84)
    print("TRANSPORTED vs WITHIN-RCT GOLD STANDARD  (95% village-cluster bootstrap CI)")
    print("=" * 84)
    hdr = f"{'B':>2} {'effect':>6} {'transported':>12} {'gold':>9} {'|agree|':>9} " \
          f"{'CI_lo':>8} {'CI_hi':>8} {'covers':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['held_out_B']:>2} {r['effect']:>6} {r['transported']:>12.4f} "
              f"{r['gold']:>9.4f} {r['abs_agree']:>9.4f} {r['ci_lo']:>8.4f} "
              f"{r['ci_hi']:>8.4f} {r['covers_gold']:>7d}")

    dd = [r for r in rows if r["effect"] == "direct"]
    ss = [r for r in rows if r["effect"] == "spill"]
    print("-" * len(hdr))
    print(f"DIRECT: mean|agree|={np.mean([r['abs_agree'] for r in dd]):.4f}  "
          f"coverage={sum(r['covers_gold'] for r in dd)}/3")
    print(f"SPILL : mean|agree|={np.mean([r['abs_agree'] for r in ss]):.4f}  "
          f"coverage={sum(r['covers_gold'] for r in ss)}/3")
    return rows


if __name__ == "__main__":
    main()
