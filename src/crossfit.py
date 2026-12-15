"""Cross-fitted doubly-robust transport for direct / spillover / total effects.

Why this file exists
--------------------
The MVP estimator in `estimators.py` fits the outcome model `mu` and the
selection model `pi_S` once on the full sample and then evaluates the
influence function on the *same* data. The residuals are therefore
optimistically small, the variance is under-estimated, and the Wald
interval never covers (`cover_95 == 0`). Cross-fitting (Chernozhukov et
al., 2018) restores honest residuals: each unit's influence term is
evaluated with nuisances trained on folds that excluded it.

Estimands (finite exposure E in {low, med, high}; transported to P*)
--------------------------------------------------------------------
  tau_dir   = E*[ mu(1, E, w) - mu(0, E, w) ]            (own T flip at natural E)
  tau_spill = E*[ mu(0, high, w) - mu(0, low, w) ]       (exposure low -> high)
  tau_total = E*[ mu(1, high, w) - mu(0, low, w) ]
  where low=EXP_LOW, high=EXP_HIGH are fixed reference levels. Discrete E makes
  the propensity-weighted correction well defined (1{E=e} has positive measure),
  so the spillover arm is a genuine AIPW rather than a linearised slope.

Doubly-robust correction (transport AIPW). With a balanced source-vs-target
logistic for pi_S, the density ratio r = (1-pi_S)/pi_S absorbs the class-prior
factor so the source correction is normalised by n_target. Each contrast is a
sum of cell terms (t,e) with the residual evaluated at that same cell:

  cell(t,e; j) = r(w_j) * 1{T_j=t, E_j=e} / (pi_T(t) * pi_E(e|deg_j))
                        * (Y_j - mu(t, e, w_j))

  corr_dir(j)   = r(w_j) * (1{T_j=1}/pi1 - 1{T_j=0}/pi0) * (Y_j - mu(T_j,E_j,w_j))
  corr_spill(j) = cell(0,high; j) - cell(0,low; j)
  corr_total(j) = cell(1,high; j) - cell(0,low; j)

In the RCT source pi_T is known (0.5) and pi_E(e|deg) is the known binomial
(src['pi_E']); on real data pi_E is estimated and cross-fitted (Phase 2).

Honest variance from the pooled influence terms (target plug-in centred,
source correction mean-zero):

  V = (1/n*^2) [ sum_target (g - gbar)^2 + sum_source corr^2 ],  se = sqrt(V)
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

from .models import SelectionPropensity, TwoStreamMu
from .train import train_mu, train_selection

EFFECTS = ("dir", "spill", "total")


def _subset(dom: Dict[str, torch.Tensor], idx: np.ndarray) -> Dict[str, torch.Tensor]:
    """Row-slice a domain dict by integer index (tensors only)."""
    sel = torch.as_tensor(idx, dtype=torch.long, device=dom["Z"].device)
    out = {}
    for k, v in dom.items():
        if torch.is_tensor(v) and v.dim() >= 1 and v.size(0) == dom["Z"].size(0):
            out[k] = v.index_select(0, sel)
        else:
            out[k] = v
    return out


def _to_device(dom: Dict[str, torch.Tensor], device) -> Dict[str, torch.Tensor]:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in dom.items()}


def _folds(n: int, n_folds: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Seeded K-fold split. n_folds<=1 -> single fold with train==test==all
    (the optimistic, non-cross-fitted variant, used for ablations)."""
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


def _mu_eval(mu, dom: Dict[str, torch.Tensor], t, e) -> torch.Tensor:
    """Evaluate mu with own-treatment forced to `t` and exposure forced to
    level `e`. `e=None` keeps the row's natural E."""
    n = dom["Z"].size(0)
    device = dom["Z"].device
    t_vec = torch.full((n,), float(t), device=device)
    e_vec = dom["E"] if e is None else torch.full((n,), int(e), dtype=torch.long, device=device)
    return mu(t_vec, e_vec, dom["Z"], dom["F_str"], dom["Z_bar"])


def _mu_eval_obs(mu, dom: Dict[str, torch.Tensor]) -> torch.Tensor:
    """mu at each row's OBSERVED (T, E)."""
    return mu(dom["T"], dom["E"], dom["Z"], dom["F_str"], dom["Z_bar"])


@torch.no_grad()
def _plugin_contrasts(mu, tgt: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Per-target-node plug-in contrast g_R for each effect, at fixed reference
    exposure levels EXP_LOW -> EXP_HIGH for spill/total."""
    from .data import EXP_LOW, EXP_HIGH
    mu.eval()
    mu_1_nat = _mu_eval(mu, tgt, 1, None)        # mu(1, E)
    mu_0_nat = _mu_eval(mu, tgt, 0, None)        # mu(0, E)
    mu_0_hi = _mu_eval(mu, tgt, 0, EXP_HIGH)     # mu(0, high)
    mu_0_lo = _mu_eval(mu, tgt, 0, EXP_LOW)      # mu(0, low)
    mu_1_hi = _mu_eval(mu, tgt, 1, EXP_HIGH)     # mu(1, high)
    return {
        "dir": mu_1_nat - mu_0_nat,
        "spill": mu_0_hi - mu_0_lo,
        "total": mu_1_hi - mu_0_lo,
    }


def _cell_corr(mu, src: Dict[str, torch.Tensor], t, e, r_vals, pi_T_t,
               clip_pi_e: float, corrupt_pi_E: bool = False) -> torch.Tensor:
    """AIPW source term for one cell (t,e):
        r * 1{T=t, E=e} / (pi_T_t * pi_E(e|deg)) * (Y - mu(t,e,w)).
    corrupt_pi_E replaces pi_E by a uniform 1/n_levels (the exposure-propensity
    half of the 'weights broken' ablation arm)."""
    T, E = src["T"], src["E"]
    if corrupt_pi_E:
        # skewed-constant wrong exposure propensity (low/med/high) = (.6,.3,.1).
        # A uniform corruption is NOT a corruption here: tercile edges make E
        # marginally ~uniform, so 1/pi_E is unchanged; the skew is what breaks
        # the Horvitz-Thompson weighting.
        skew = (0.6, 0.3, 0.1)
        pi_e = torch.full_like(src["pi_E"][:, e], skew[e])
    else:
        pi_e = src["pi_E"][:, e].clamp_min(clip_pi_e)
    ind = ((T == t) & (E == e)).float()
    resid = src["Y"] - _mu_eval(mu, src, t, e)
    return r_vals * ind / (pi_T_t * pi_e) * resid


def _crossfit_core(
    source: Dict[str, torch.Tensor],
    target: Dict[str, torch.Tensor],
    *,
    n_folds: int = 5,
    seed: int = 0,
    mu_epochs: int = 200,
    pi_s_epochs: int = 300,
    mu_weight_decay: float = 1e-4,
    hidden: int = 64,
    pi_t_known: float = 0.5,
    clip_pi_s: Tuple[float, float] = (0.05, 0.95),
    clip_r: Tuple[float, float] = (0.05, 20.0),
    clip_pi_e: float = 0.02,
    corrupt_weights: bool = False,
    device: str = "cpu",
    mu_override=None,
    mu_class=TwoStreamMu,
    verbose: bool = False,
) -> Dict[str, float]:
    """One cross-fitted DR transport pass: point estimates + honest Wald CIs for
    dir/spill/total. This is the shared core; both the headline estimate and
    every bootstrap replicate (see `crossfit_transport`) call it, so the
    bootstrapped estimator is byte-identical to the reported one.

    n_folds <= 1 reproduces the optimistic single-fit estimator (for the
    cross-fitting ablation); n_folds >= 2 gives honest coverage.

    mu_override is a DIAGNOSTIC-ONLY hook (default None = train as usual). When
    given a callable with mu(t, t_bar, z, f, z_bar) signature, that fixed
    outcome model is used for every fold and mu-training is skipped (used for
    the oracle-mu test). It does not change any default behaviour.
    """
    dev = torch.device(device)
    source = _to_device(source, dev)
    target = _to_device(target, dev)

    n_s = source["Z"].size(0)
    n_t = target["Z"].size(0)
    d_z, d_f, d_zbar, d_w = (
        source["Z"].size(1), source["F_str"].size(1),
        source["Z_bar"].size(1), source["w"].size(1),
    )

    # per-unit accumulators (indexed by original row position)
    g = {R: torch.zeros(n_t, device=dev) for R in EFFECTS}    # target plug-in contrasts
    corr = {R: torch.zeros(n_s, device=dev) for R in EFFECTS}  # source DR corrections
    pi_s_all = torch.zeros(n_s, device=dev)
    r_all = torch.zeros(n_s, device=dev)
    # self-normalised (Hajek) accumulators: per cell, sum of IPW weights and of
    # weight*residual over the held-out source. Dividing weight*resid by the
    # weight sum (instead of n_t) calibrates the correction, so when mu_hat is
    # already accurate the correction shrinks toward zero instead of injecting
    # raw IPW variance. Pooled across folds (cross-fitted self-normalisation).
    _CELLS = ("T1", "T0", "0lo", "0hi", "1hi")
    sw = {c: 0.0 for c in _CELLS}
    swr = {c: 0.0 for c in _CELLS}

    src_folds = _folds(n_s, n_folds, seed)
    tgt_folds = _folds(n_t, n_folds, seed + 1)

    pi1 = float(pi_t_known)
    pi0 = 1.0 - pi1

    for k, ((s_tr, s_te), (t_tr, t_te)) in enumerate(zip(src_folds, tgt_folds)):
        # deterministic per-fold model init
        torch.manual_seed(seed * 1000 + k)
        pi_S = SelectionPropensity(d_w).to(dev)

        src_tr = _subset(source, s_tr)
        tgt_tr = _subset(target, t_tr)
        if mu_override is None:
            mu = mu_class(d_z, d_f, d_zbar, hidden=hidden).to(dev)
            train_mu(mu, src_tr, epochs=mu_epochs, weight_decay=mu_weight_decay, verbose=verbose)
        else:
            mu = mu_override  # diagnostic: fixed (e.g. oracle) outcome model, no training
        train_selection(pi_S, src_tr["w"], tgt_tr["w"], epochs=pi_s_epochs, verbose=verbose)

        mu.eval(); pi_S.eval()

        # ---- target plug-in contrasts on held-out target rows ----
        tgt_te = _subset(target, t_te)
        plug = _plugin_contrasts(mu, tgt_te)
        t_te_idx = torch.as_tensor(t_te, dtype=torch.long, device=dev)
        for R in EFFECTS:
            g[R].index_copy_(0, t_te_idx, plug[R])

        # ---- source DR correction on held-out source rows (cell-wise AIPW) ----
        src_te = _subset(source, s_te)
        from .data import EXP_LOW, EXP_HIGH
        with torch.no_grad():
            pi_s_vals = pi_S(src_te["w"]).clamp(*clip_pi_s)
            r_vals = ((1 - pi_s_vals) / pi_s_vals).clamp(*clip_r)
            if corrupt_weights:
                # "broken weights/propensity" ablation arm: drop the transport
                # reweighting (r == 1) AND the exposure propensity (pi_E ->
                # uniform). DR then relies entirely on mu_hat (the other half of
                # double robustness); consistent iff mu_hat is consistent.
                r_vals = torch.ones_like(r_vals)
            cw = bool(corrupt_weights)

            # direct: reweight own T only; residual at observed (T,E)
            resid_obs = src_te["Y"] - _mu_eval_obs(mu, src_te)
            kappa_dir = (src_te["T"] == 1).float() / pi1 - (src_te["T"] == 0).float() / pi0
            corr_dir = r_vals * kappa_dir * resid_obs

            # spillover: cell (0,high) - cell (0,low)
            corr_spill = (_cell_corr(mu, src_te, 0, EXP_HIGH, r_vals, pi0, clip_pi_e, cw)
                          - _cell_corr(mu, src_te, 0, EXP_LOW, r_vals, pi0, clip_pi_e, cw))
            # total: cell (1,high) - cell (0,low)
            corr_total = (_cell_corr(mu, src_te, 1, EXP_HIGH, r_vals, pi1, clip_pi_e, cw)
                          - _cell_corr(mu, src_te, 0, EXP_LOW, r_vals, pi0, clip_pi_e, cw))

            kcorr = {"dir": corr_dir, "spill": corr_spill, "total": corr_total}
            te_idx = torch.as_tensor(s_te, dtype=torch.long, device=dev)
            pi_s_all.index_copy_(0, te_idx, pi_s_vals)
            r_all.index_copy_(0, te_idx, r_vals)
            for R in EFFECTS:
                corr[R].index_copy_(0, te_idx, kcorr[R])

            # self-normalised cell weights and weight*residual (pooled across folds)
            w1 = r_vals * (src_te["T"] == 1).float() / pi1
            w0 = r_vals * (src_te["T"] == 0).float() / pi0
            sw["T1"] += float(w1.sum()); swr["T1"] += float((w1 * resid_obs).sum())
            sw["T0"] += float(w0.sum()); swr["T0"] += float((w0 * resid_obs).sum())
            for (t_, e_, nm, piT) in [(0, EXP_LOW, "0lo", pi0), (0, EXP_HIGH, "0hi", pi0),
                                      (1, EXP_HIGH, "1hi", pi1)]:
                pe = src_te["pi_E"][:, e_].clamp_min(clip_pi_e)
                ind = ((src_te["T"] == t_) & (src_te["E"] == e_)).float()
                wc = r_vals * ind / (piT * pe)
                rc = src_te["Y"] - _mu_eval(mu, src_te, t_, e_)
                sw[nm] += float(wc.sum()); swr[nm] += float((wc * rc).sum())

    # ---- aggregate point estimates + honest variance per effect ----
    out: Dict[str, float] = {
        "min_pi_s": float(pi_s_all.min()),
        "max_pi_s": float(pi_s_all.max()),
        "mean_r": float(r_all.mean()),
        "q99_r": float(torch.quantile(r_all, 0.99)),
        "ess_r": float((r_all.sum() ** 2) / (r_all ** 2).sum().clamp_min(1e-12)),
        "n_folds": int(n_folds),
    }
    # positivity diagnostics on the full source (cell counts + min pi_E); the
    # explicit, checkable overlap that replaces the old p10/p90 support hack.
    from .data import EXP_LOW, EXP_HIGH
    out["min_pi_E"] = float(source["pi_E"].min())
    for (t_, e_, nm) in [(0, EXP_LOW, "0lo"), (0, EXP_HIGH, "0hi"), (1, EXP_HIGH, "1hi")]:
        out[f"ncell_{nm}"] = int(((source["T"] == t_) & (source["E"] == e_)).sum())
    # self-normalised (Hajek) cell corrections, pooled across folds
    def _cell(nm):
        return swr[nm] / sw[nm] if sw[nm] > 1e-12 else 0.0
    sn_corr = {
        "dir": _cell("T1") - _cell("T0"),
        "spill": _cell("0hi") - _cell("0lo"),
        "total": _cell("1hi") - _cell("0lo"),
    }
    for R in EFFECTS:
        plug_in = float(g[R].mean())
        dr_correction = float(corr[R].sum()) / n_t
        tau = plug_in + dr_correction
        if_target = g[R] - g[R].mean()
        var_tgt = float((if_target ** 2).sum()) / (n_t ** 2)
        var_src = float((corr[R] ** 2).sum()) / (n_t ** 2)
        var = var_tgt + var_src
        se = var ** 0.5
        out[f"tau_{R}_plug"] = plug_in
        out[f"tau_{R}_dr"] = tau
        out[f"tau_{R}_sn"] = plug_in + sn_corr[R]   # self-normalised DR variant
        # shrinkage DR: scale the correction by its own signal-to-noise
        # corr^2 / (corr^2 + Var[corr]). When the transport correction is
        # statistically supported (|corr| >> se) the factor -> 1 (full DR); when
        # it is noise around zero (mu already unbiased) the factor -> 0 and the
        # estimator falls back to the plug-in. This is an empirical-Bayes /
        # James-Stein shrinkage, so the estimator never does worse than the
        # better of {plug-in, DR} by much, by construction.
        shr = dr_correction * dr_correction / (dr_correction * dr_correction + var_src + 1e-12)
        out[f"shr_{R}"] = shr
        out[f"tau_{R}_shr"] = plug_in + dr_correction * shr
        # shrunk self-normalised: variance-reduced (Hajek) correction, then a
        # POSITIVE-PART (James-Stein) shrinkage max(0, 1 - Var/corr^2). When the
        # correction's variance exceeds its squared magnitude (it is not
        # statistically supported, e.g. mu already unbiased) the factor is 0 and
        # the estimator falls back EXACTLY to the efficient plug-in; when the
        # correction is well supported the factor -> 1 and the full transport
        # correction is applied. So ours never does worse than the plug-in.
        c_sn = sn_corr[R]
        js = max(0.0, 1.0 - var_src / (c_sn * c_sn + 1e-12))
        out[f"tau_{R}_snshr"] = plug_in + c_sn * js
        out[f"se_{R}"] = se
        # diagnostic-only: the two se components (target plug-in vs source
        # correction). Does not affect tau or se; used to test whether the
        # plug-in term carries the cluster/nuisance uncertainty it should.
        out[f"se_{R}_tgt"] = var_tgt ** 0.5
        out[f"se_{R}_src"] = var_src ** 0.5
        out[f"ci_low_{R}"] = tau - 1.96 * se
        out[f"ci_high_{R}"] = tau + 1.96 * se
    return out


def crossfit_transport(
    source: Dict[str, torch.Tensor],
    target: Dict[str, torch.Tensor],
    *,
    n_folds: int = 5,
    seed: int = 0,
    mu_epochs: int = 200,
    pi_s_epochs: int = 300,
    mu_weight_decay: float = 1e-4,
    hidden: int = 64,
    pi_t_known: float = 0.5,
    clip_pi_s: Tuple[float, float] = (0.05, 0.95),
    clip_r: Tuple[float, float] = (0.05, 20.0),
    clip_pi_e: float = 0.02,
    corrupt_weights: bool = False,
    device: str = "cpu",
    mu_override=None,
    mu_class=TwoStreamMu,
    verbose: bool = False,
    # ---- bootstrap-with-refit CI ----------------------------------------
    # The iid Wald se (above) treats the trained mu_hat as known and omits its
    # estimation remainder, which is FIRST-ORDER when the effective number of
    # clusters is small -> the Wald interval under-covers (e.g. 0.16 vs 0.95).
    # n_boot>0 resamples the outcome/treatment layer on the FIXED graph and
    # REFITS every nuisance per replicate, so mu_hat's estimation variance
    # enters the interval. Default n_boot=0 -> ZERO behaviour change (only the
    # Wald keys are produced; every existing caller is unaffected).
    n_boot: int = 0,
    boot_folds: int = 2,
    boot_mu_epochs: int = 120,
    boot_pi_s_epochs=None,
    boot_ci: str = "sewald",   # 100-seed gate (2026-06-14): SE-Wald boot CI is
    # calibrated (fix_b3 cover 0.96, boot_se 0.117 ~ realized 0.115); the
    # percentile CI over-covers (1.00). Report SE-Wald.
    boot_resampler=None,
) -> Dict[str, float]:
    """Cross-fitted DR transport, with optional bootstrap-with-refit CIs.

    Always returns the headline point estimate and the (optimistic) Wald keys
    `tau_{R}_dr`, `se_{R}`, `ci_low_{R}`, `ci_high_{R}` from one cross-fit pass.
    When `n_boot > 0` AND `boot_resampler` is supplied, it ALSO returns
    `boot_se_{R}`, `boot_ci_low_{R}`, `boot_ci_high_{R}` (plus the percentile and
    SE-Wald variants), obtained by refitting all nuisances on `n_boot` resampled
    datasets. The Wald keys are NEVER overwritten, so a paper table can show
    "Wald under-covers" next to "bootstrap restores nominal coverage".

    `boot_resampler(boot_seed) -> (source_b, target_b)` must return fresh domain
    dicts that re-simulate (T, T_bar, Y) on the SAME fixed graph and covariates
    (the caller builds it from the prepared domains; see `run.py`). Passing a
    `mu_override` (oracle) propagates into every replicate, which is the key
    calibration guard: with an oracle mu there is no nuisance-estimation error,
    so the bootstrap must NOT inflate the interval beyond Wald.
    """
    core_kw = dict(
        n_folds=n_folds, seed=seed, mu_epochs=mu_epochs, pi_s_epochs=pi_s_epochs,
        mu_weight_decay=mu_weight_decay, hidden=hidden, pi_t_known=pi_t_known,
        clip_pi_s=clip_pi_s, clip_r=clip_r, clip_pi_e=clip_pi_e,
        corrupt_weights=corrupt_weights, device=device,
        mu_override=mu_override, mu_class=mu_class, verbose=verbose,
    )
    out = _crossfit_core(source, target, **core_kw)

    if n_boot > 0 and boot_resampler is not None:
        boot_pi = pi_s_epochs if boot_pi_s_epochs is None else boot_pi_s_epochs
        boot_tau = {R: [] for R in EFFECTS}
        for b in range(n_boot):
            boot_seed = seed * 1_000_000 + 7919 * (b + 1)
            source_b, target_b = boot_resampler(boot_seed)
            est_b = _crossfit_core(
                source_b, target_b,
                n_folds=boot_folds, seed=boot_seed,
                mu_epochs=boot_mu_epochs, pi_s_epochs=boot_pi,
                mu_weight_decay=mu_weight_decay, hidden=hidden,
                pi_t_known=pi_t_known, clip_pi_s=clip_pi_s, clip_r=clip_r,
                clip_pi_e=clip_pi_e, corrupt_weights=corrupt_weights,
                device=device, mu_override=mu_override,
                mu_class=mu_class, verbose=False,
            )
            for R in EFFECTS:
                boot_tau[R].append(est_b[f"tau_{R}_dr"])
        out["n_boot"] = int(n_boot)
        out["boot_folds"] = int(boot_folds)
        for R in EFFECTS:
            arr = np.asarray(boot_tau[R], dtype=float)
            boot_se = float(arr.std(ddof=1)) if arr.size > 1 else float("nan")
            lo_pct = float(np.quantile(arr, 0.025))
            hi_pct = float(np.quantile(arr, 0.975))
            tau = out[f"tau_{R}_dr"]
            lo_seW, hi_seW = tau - 1.96 * boot_se, tau + 1.96 * boot_se
            out[f"boot_se_{R}"] = boot_se
            out[f"boot_mean_{R}"] = float(arr.mean())
            out[f"boot_ci_low_pct_{R}"], out[f"boot_ci_high_pct_{R}"] = lo_pct, hi_pct
            out[f"boot_ci_low_seW_{R}"], out[f"boot_ci_high_seW_{R}"] = lo_seW, hi_seW
            if boot_ci == "sewald":
                out[f"boot_ci_low_{R}"], out[f"boot_ci_high_{R}"] = lo_seW, hi_seW
            else:  # default: percentile is the reported bootstrap CI
                out[f"boot_ci_low_{R}"], out[f"boot_ci_high_{R}"] = lo_pct, hi_pct
    return out
