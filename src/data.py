"""Twitch-Explicit loader, structural features, and outcome simulator.

The contract of this module:
- `load_twitch(name)` returns a dict with Z (node covariates) and edge_index.
- `make_context(Z, edge_index)` returns the pre-treatment context w = (Z, F^str, Z_bar).
- `simulate_outcomes(...)` produces (T, T_bar, Y) and ground-truth tau_dir/spill/total.

All tensors are float CPU unless explicitly moved to GPU by the caller.
"""
from __future__ import annotations

import os
from typing import Dict

import numpy as np
import torch
from torch_geometric.utils import degree

TWITCH_LANGS = ('DE', 'EN', 'ES', 'FR', 'PT', 'RU', 'TW')


def sbm_cache_path(name: str, seed: int, root: str = './data/cache') -> str:
    """Deterministic on-disk path for a generated SBM graph, keyed by
    (name, seed) so graphs are reused across runs rather than regenerated."""
    return os.path.join(root, f'sbm_{name}_seed{seed}.pt')


def load_twitch(name: str, root: str = './data/twitch') -> Dict[str, torch.Tensor]:
    """Load one Twitch regional graph via PyG. The upstream URL has been
    unstable for older PyG releases (HTTP 404 on graphmining.ai). If the
    auto-download fails, see data/DATA.md for
    a manual SNAP-based loader, or use `make_sbm_graph` for smoke tests.
    """
    from torch_geometric.datasets import Twitch
    if name not in TWITCH_LANGS:
        raise ValueError(f'name must be one of {TWITCH_LANGS}, got {name!r}')
    dataset = Twitch(root=f'{root}/{name}', name=name)
    data = dataset[0]
    return {
        'Z': data.x.float(),                  # [n, d_z]
        'edge_index': data.edge_index.long(),  # [2, |E|]
        'n': data.num_nodes,
        'name': name,
    }


def make_sbm_graph(
    n: int,
    *,
    n_blocks: int = 3,
    p_in: float = 0.05,
    p_out: float = 0.005,
    d_z: int = 16,
    seed: int = 0,
    name: str = 'sbm',
) -> Dict[str, torch.Tensor]:
    """Generate a synthetic SBM graph with random covariates Z.

    Used as a reliable fallback when external dataset downloads fail.
    Use different (n, p_in, p_out, seed) for source and target to
    create genuinely distinct graphs.
    """
    rng = np.random.default_rng(seed)

    # Assign nodes to blocks (roughly balanced)
    block_sizes = [n // n_blocks] * n_blocks
    for i in range(n - sum(block_sizes)):
        block_sizes[i] += 1
    block_id = np.concatenate([np.full(s, b) for b, s in enumerate(block_sizes)])

    # Sample edges (upper triangle, then symmetrize)
    iu, ju = np.triu_indices(n, k=1)
    same = block_id[iu] == block_id[ju]
    probs = np.where(same, p_in, p_out)
    mask = rng.random(len(iu)) < probs
    src = iu[mask]
    dst = ju[mask]
    edge_src = np.concatenate([src, dst])
    edge_dst = np.concatenate([dst, src])
    edge_index = torch.from_numpy(np.stack([edge_src, edge_dst], axis=0)).long()

    # Covariates: block-conditional Gaussian
    Z = np.zeros((n, d_z), dtype=np.float32)
    for b in range(n_blocks):
        block_mean = rng.standard_normal(d_z) * 0.5
        mask_b = block_id == b
        Z[mask_b] = block_mean + 0.3 * rng.standard_normal((mask_b.sum(), d_z))
    Z = torch.from_numpy(Z)

    return {
        'Z': Z,
        'edge_index': edge_index,
        'n': n,
        'name': name,
    }


def neighbor_mean(features: torch.Tensor, edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Mean of neighbor features for each node.

    Input  : [n, d] or [n] (1d treated as d=1, still returned as 1d).
    Output : same shape as input.
    """
    was_1d = features.dim() == 1
    if was_1d:
        features = features.unsqueeze(1)
    row, col = edge_index
    out = torch.zeros(num_nodes, features.size(1), dtype=features.dtype, device=features.device)
    out.index_add_(0, row, features[col])
    deg = degree(row, num_nodes=num_nodes).clamp_min(1).float().unsqueeze(1)
    avg = out / deg
    return avg.squeeze(1) if was_1d else avg


# ---- finite exposure map E = b(T_bar, deg) -------------------------------
# N_EXP_LEVELS is env-overridable ONLY for the bin-granularity ablation; every
# mainline run uses the default 3 (low/med/high) and the k=3 code path below is
# bit-identical to the previous hard-coded implementation.
N_EXP_LEVELS = int(os.environ.get("N_EXP_LEVELS", "3"))
EXP_LOW, EXP_HIGH = 0, N_EXP_LEVELS - 1  # reference levels for spill/total
EXP_LEVEL_VALUE = tuple(i / (N_EXP_LEVELS - 1) for i in range(N_EXP_LEVELS))


def exposure_edges(t_bar: torch.Tensor) -> tuple:
    """K-quantile cut points (default terciles) of the (source)
    neighbour-fraction T_bar. Computed ONCE on the source and reused for
    target + every bootstrap so the level 'high' means the same numeric thing
    in both domains and the estimand stays fixed across replicates."""
    return tuple(float(torch.quantile(t_bar, (i + 1) / N_EXP_LEVELS))
                 for i in range(N_EXP_LEVELS - 1))


def bin_exposure(t_bar: torch.Tensor, edges: tuple) -> torch.Tensor:
    """E = b(T_bar) in {0..len(edges)}: counts how many cut points T_bar
    reaches, so for the default tercile edges (c1, c2) this is exactly
    0=low (T_bar<c1), 1=med (c1<=T_bar<c2), 2=high (>=c2)."""
    E = torch.zeros_like(t_bar, dtype=torch.long)
    for c in edges:
        E = E + (t_bar >= c).long()
    return E


def known_pi_E(deg: torch.Tensor, edges: tuple, p: float,
               n_levels: int = N_EXP_LEVELS) -> torch.Tensor:
    """Closed-form P(E=e | degree) for an RCT source where each neighbour is
    treated iid Bernoulli(p): #treated ~ Binomial(deg, p), T_bar=#treated/deg,
    E=bin(T_bar). Returns [n, n_levels]. deg=0 -> T_bar=0 -> E=low w.p. 1.
    Valid only for the interventional source (target T is not iid Bernoulli)."""
    from scipy.stats import binom
    deg_np = deg.long().cpu().numpy()
    out = np.zeros((len(deg_np), n_levels), dtype=np.float64)
    for d in np.unique(deg_np):
        probs = np.zeros(n_levels)
        if d == 0:
            probs[0] = 1.0
        else:
            ks = np.arange(d + 1)
            pmf = binom.pmf(ks, int(d), p)
            # Bin k/d with the EXACT same fn + float32 precision as the DGP's E.
            # Using numpy float64 + np.where would disagree with the float32
            # neighbor_mean on a tercile boundary that lands on a k/d value,
            # mis-assigning a whole degree's pi_E and breaking the IPW scaling.
            frac = torch.arange(d + 1, dtype=torch.float32) / float(d)
            lvl = bin_exposure(frac, edges).numpy()
            for e in range(n_levels):
                probs[e] = pmf[lvl == e].sum()
        out[deg_np == d] = probs
    return torch.from_numpy(out).float()


def structural_features(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """F^str per node = [degree, normalized_degree, log1p(degree)].

    Three is the minimal set used in the paper's Theorem 1 conditioning set.
    Extend if your selection diagram requires more (e.g., clustering coeff).
    """
    deg = degree(edge_index[0], num_nodes=num_nodes).float()
    norm_deg = deg / deg.mean().clamp_min(1.0)
    return torch.stack([deg, norm_deg, torch.log1p(deg)], dim=1)


def make_context(Z: torch.Tensor, edge_index: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Build (Z, F^str, Z_bar) and the concatenated w."""
    n = Z.size(0)
    F_str = structural_features(edge_index, n)
    Z_bar = neighbor_mean(Z, edge_index, n)
    if Z_bar.dim() == 1:
        Z_bar = Z_bar.unsqueeze(1)
    w = torch.cat([Z, F_str, Z_bar], dim=1)
    return {'Z': Z, 'F_str': F_str, 'Z_bar': Z_bar, 'w': w}


def simulate_outcomes(
    ctx: Dict[str, torch.Tensor],
    edge_index: torch.Tensor,
    *,
    seed: int = 0,
    alpha_dir: float = 0.5,
    alpha_het: float = 0.1,
    beta_spill: float = 0.3,
    beta_het: float = 0.1,
    treatment_prob: float = 0.5,
    latent_eta: float = 0.0,
    interventional: bool = True,
    noise_sigma: float = 0.5,
    exp_edges: tuple | None = None,
    beta_str: float = 0.0,
    deg_ref: tuple | None = None,
    gamma_hidden: float = 0.0,
    gamma_int: float = 0.0,
    gen_exp_edges: tuple | None = None,
    beta_curv: float = 0.0,
    curv_scale: float = 2.0,
    z0_knot: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Simulate (T, T_bar, E, Y) and per-unit ground-truth contrasts.

    Outcome model (depends on the finite exposure E, NOT raw T_bar, so
    stratified interference w.r.t. E holds by construction):
        Y_i = (alpha_dir + alpha_het * z0_i) * T_i
            + (beta_spill + beta_het * z0_i) * value(E_i)
            + 0.5 * Z_i.mean()
            + 0.3 * Z_bar_i.mean()
            + latent_eta * U_i
            + eps_i,   eps_i ~ N(0, noise_sigma^2)

    where z0_i = Z[i, 0], T_bar_i = mean of neighbors' T,
    E_i = bin(T_bar_i, exp_edges) in {low, med, high}, value(E_i) its
    representative neighbour-fraction (EXP_LEVEL_VALUE), and
    U_i = standardized node degree (proxy for community when latent_eta > 0).

    exp_edges: the two tercile cut points. If None they are computed from this
    domain's own T_bar; callers pass the SOURCE edges to the target (and to
    every bootstrap replicate) so the level 'high' is the same in both domains.

    beta_str * norm_deg_i additionally enters the spillover coefficient
    (0 by default; the Q2 structural stress sets 0.1), where norm_deg is the
    degree standardized by deg_ref = the SOURCE's (mean, std), frozen and
    shared exactly like exp_edges.

    Source domain: interventional=True, T ~ Bernoulli(treatment_prob).
    Target domain: interventional=False, T ~ Bernoulli(sigmoid(0.5 * z0_i)).
    """
    Z = ctx['Z']
    Z_bar = ctx['Z_bar']
    n = Z.size(0)

    rng_t = torch.Generator()
    rng_t.manual_seed(seed)

    z0 = Z[:, 0]
    if interventional:
        T = torch.bernoulli(torch.full((n,), float(treatment_prob)), generator=rng_t)
    else:
        logits = 0.5 * z0
        probs = torch.sigmoid(logits)
        T = torch.bernoulli(probs, generator=rng_t)

    T_bar = neighbor_mean(T, edge_index, n)
    deg = degree(edge_index[0], num_nodes=n).float()

    # Structural sensitivity of the spillover pathway: degree standardized by
    # the SOURCE's (mean, std) (deg_ref), frozen and shared to target +
    # bootstrap like exp_edges, so the truth is comparable across domains.
    if deg_ref is None:
        deg_ref = (float(deg.mean()), float(deg.std().clamp_min(1.0)))
    norm_deg = (deg - deg_ref[0]) / deg_ref[1]

    # ---- finite exposure map: bin T_bar into {low, med, high} ----
    edges = exposure_edges(T_bar) if exp_edges is None else exp_edges
    E = bin_exposure(T_bar, edges)                             # [n] in {0,1,2}
    level_value = torch.tensor(EXP_LEVEL_VALUE, dtype=T_bar.dtype)
    exposure_value = level_value[E]                            # representative fraction
    # Exposure-map misspecification (experiment C-ii): the outcome is generated
    # from a DIFFERENT binning b' (gen_exp_edges), while the estimator's E, pi_E
    # and exp_edges keep the standard map b. The real effect (truth below) is
    # unchanged; the estimator's wrong map induces attenuation bias.
    gen_value = (exposure_value if gen_exp_edges is None
                 else level_value[bin_exposure(T_bar, gen_exp_edges)])

    if latent_eta > 0.0:
        U = (deg - deg.mean()) / deg.std().clamp_min(1.0)
        latent_term = latent_eta * U
    else:
        latent_term = torch.zeros(n)

    rng_eps = torch.Generator()
    rng_eps.manual_seed(seed + 10_000)
    eps = torch.randn(n, generator=rng_eps) * noise_sigma

    coef_dir = alpha_dir + alpha_het * z0
    coef_spill = beta_spill + beta_het * z0 + beta_str * norm_deg
    # Saturating (nonlinear) heterogeneity of the spillover coefficient in the
    # own covariate z0. With a target z0-shift (applied in prepare_domain so Z,
    # Z_bar and w all move together), the target sits on the plateau of this
    # tanh while the source samples mostly the rising part, so a smooth source-
    # fit mu_hat under-fits the plateau and the no-transport plug-in is biased
    # there; the DR/AIPW correction repairs it. beta_curv=0 -> original DGP.
    if beta_curv != 0.0:
        coef_spill = coef_spill + beta_curv * torch.tanh(curv_scale * (z0 - z0_knot))

    # Hidden STRUCTURAL confounder for the misspecification experiment: the
    # neighbour-mean degree is a structural quantity NOT in w = (Z, F_str,
    # Z_bar, E), so adding it to Y violates S-admissibility. It is a confounder
    # of E and Y (degree drives both the exposure law and this term), not an
    # effect modifier, so the do(t,e)-contrast truth below is invariant to it.
    if gamma_hidden != 0.0:
        nbr_deg = neighbor_mean(deg, edge_index, n)
        h = (nbr_deg - nbr_deg.mean()) / nbr_deg.std().clamp_min(1.0)
        hidden_term = gamma_hidden * h
    else:
        hidden_term = torch.zeros(n)

    # Outcome depends on E (via its representative value), NOT raw T_bar, so
    # stratified interference w.r.t. E holds by construction (no binning bias).
    Y = (
        coef_dir * T
        + coef_spill * gen_value
        + gamma_int * T * gen_value
        + 0.5 * Z.mean(dim=1)
        + 0.3 * Z_bar.mean(dim=1)
        + latent_term
        + hidden_term
        + eps
    )

    # ---- ground-truth contrasts under the finite-exposure estimand ----
    v_low, v_high = EXP_LEVEL_VALUE[EXP_LOW], EXP_LEVEL_VALUE[EXP_HIGH]
    tau_dir = (coef_dir + gamma_int * gen_value).detach().clone()   # flip own T at natural E
    tau_spill = (coef_spill * (v_high - v_low)).detach().clone()     # E: low -> high
    tau_total = (coef_dir + coef_spill * (v_high - v_low)
                 + gamma_int * v_high).detach().clone()  # interaction breaks additivity

    # Known finite-exposure propensity (closed-form for the RCT source).
    pi_E = known_pi_E(deg, edges, treatment_prob)             # [n, 3]

    return {
        'T': T,
        'T_bar': T_bar,
        'E': E,
        'exposure_value': exposure_value,
        'pi_E': pi_E,
        'exp_edges': edges,
        'deg_ref': deg_ref,
        'Y': Y,
        'tau_dir': tau_dir,
        'tau_spill': tau_spill,
        'tau_total': tau_total,
        'ate_dir_true': float(tau_dir.mean()),
        'ate_spill_true': float(tau_spill.mean()),
        'ate_total_true': float(tau_total.mean()),
    }
