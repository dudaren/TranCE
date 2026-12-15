"""End-to-end experiment runner.

Usage:
    PYTHONPATH=. python -m src.run --smoke
    PYTHONPATH=. python -m src.run --source DE --targets ES FR PT \
        --seeds 0 1 2 3 4 --output results/twitch_main.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List

import torch

from .baselines import MuNoExposure, SingleStreamMu, tarnet_estimate
from .crossfit import crossfit_transport
from .data import (
    load_twitch, make_context, make_sbm_graph, sbm_cache_path, simulate_outcomes,
)
from .models import TwoStreamMu
from .models_v2 import AdditiveTwoStreamMu, AdditiveTwoStreamNoZ, TwoStreamZ
from .repro import seed_everything
from .twitch_loader import TWITCH_LANGS, load_twitch_csv
from .fb100_loader import FB100_SCHOOLS, load_fb100
from .microfinance_loader import MF_VILLAGES, load_microfinance
from .deezer_loader import DEEZER_COUNTRIES, load_deezer

MU_MODELS = {'two_stream': TwoStreamMu, 'single_stream': SingleStreamMu,
             'no_exposure': MuNoExposure,
             # bake-off candidates (2026-06-15): additive head and/or z fed to
             # the spillover stream, to beat single-stream on the main table.
             'additive': AdditiveTwoStreamMu,        # additive head + z in spill (primary)
             'additive_noz': AdditiveTwoStreamNoZ,    # additive head, no z in spill
             'two_stream_z': TwoStreamZ}              # nonlinear head, z in spill


SBM_PRESETS = {
    'sbm-A': dict(n=1500, n_blocks=3, p_in=0.05,  p_out=0.005),  # dense
    'sbm-B': dict(n=1500, n_blocks=4, p_in=0.03,  p_out=0.008),  # mixed
    'sbm-C': dict(n=1500, n_blocks=2, p_in=0.10,  p_out=0.002),  # very clustered
    # small presets for fast cross-fitting tests / CI (n=300)
    'sbm-As': dict(n=300,  n_blocks=3, p_in=0.08,  p_out=0.010),
    'sbm-Bs': dict(n=300,  n_blocks=4, p_in=0.05,  p_out=0.015),
    # Q2 structural-gap ladder: target degree climbs ~30 -> 42 -> 60 -> 84
    # (sbm-gap0 = a fresh draw of sbm-A's parameters; gap from density only).
    'sbm-gap0': dict(n=1500, n_blocks=3, p_in=0.05, p_out=0.005),
    'sbm-gap1': dict(n=1500, n_blocks=3, p_in=0.07, p_out=0.007),
    'sbm-gap2': dict(n=1500, n_blocks=3, p_in=0.10, p_out=0.010),
    'sbm-gap3': dict(n=1500, n_blocks=3, p_in=0.14, p_out=0.014),
    # n_source sweep at MATCHED mean degree (~30): density scales ~1/n so
    # sample size is not confounded with a degree shift.
    'sbm-A300':  dict(n=300,  n_blocks=3, p_in=0.25,  p_out=0.025),
    'sbm-A600':  dict(n=600,  n_blocks=3, p_in=0.125, p_out=0.0125),
    'sbm-A3000': dict(n=3000, n_blocks=3, p_in=0.025, p_out=0.0025),
}

# Explicit, hash-free seed offsets so each SBM preset is a stable function
# of (name, seed). Previously `hash(name)` salted the seed per process,
# making the generated graph non-reproducible across runs.
SBM_SEED_OFFSET = {
    'sbm-A': 1000, 'sbm-B': 2000, 'sbm-C': 3000,
    'sbm-As': 1500, 'sbm-Bs': 2500,
    'sbm-gap0': 4000, 'sbm-gap1': 4100, 'sbm-gap2': 4200, 'sbm-gap3': 4300,
    'sbm-A300': 5300, 'sbm-A600': 5600, 'sbm-A3000': 5900,
}


def prepare_domain(
    name: str,
    *,
    seed: int,
    interventional: bool,
    latent_eta: float = 0.0,
    exp_edges: tuple = None,
    beta_str: float = 0.0,
    deg_ref: tuple = None,
    gamma_hidden: float = 0.0,
    gamma_int: float = 0.0,
    gen_exp_edges: tuple = None,
    z0_shift: float = 0.0,
    beta_curv: float = 0.0,
    curv_scale: float = 2.0,
    z0_knot: float = 0.0,
    root: str = './data/twitch',
) -> Dict[str, torch.Tensor]:
    """Load a graph (Twitch or SBM preset), build context, simulate outcomes.

    SBM graphs are generated once and cached to disk keyed by (name, seed),
    then reused on subsequent runs (reproducibility convention: never
    regenerate a graph that already exists for a seed)."""
    if name in SBM_PRESETS:
        graph_seed = seed + SBM_SEED_OFFSET[name]
        cache = sbm_cache_path(name, seed)
        if os.path.exists(cache):
            raw = torch.load(cache)
        else:
            raw = make_sbm_graph(seed=graph_seed, **SBM_PRESETS[name], name=name)
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            # Atomic write: parallel cells share (name, seed) caches, and a
            # plain torch.save lets a concurrent reader hit a half-written
            # file (EOFError, observed 2026-06-13). tmp + os.replace is
            # atomic on POSIX; racing writers produce identical content
            # (graph is deterministic in (name, seed)).
            tmp = f"{cache}.tmp{os.getpid()}"
            torch.save(raw, tmp)
            os.replace(tmp, cache)
    elif name in TWITCH_LANGS:
        raw = load_twitch_csv(name)            # MUSAE CSV/json (PyG auto-download is 404)
    elif name in FB100_SCHOOLS:
        raw = load_fb100(name)                 # Facebook-100 .mat (CUAI repo)
    elif name in MF_VILLAGES:
        raw = load_microfinance(name)          # Banerjee microfinance villages
    elif name in DEEZER_COUNTRIES:
        raw = load_deezer(name)                # GEMSEC Deezer HR/HU/RO
    else:
        raw = load_twitch(name, root=root)
    # Target covariate shift: shift the z0 channel BEFORE building the context,
    # so Z, the neighbour aggregate Z_bar, and the estimator input w all move
    # together (a genuine covariate shift, no information asymmetry between the
    # plug-in and the DR correction).
    Z_raw = raw['Z']
    if z0_shift != 0.0:
        Z_raw = Z_raw.clone()
        Z_raw[:, 0] = Z_raw[:, 0] + z0_shift
    ctx = make_context(Z_raw, raw['edge_index'])
    sim = simulate_outcomes(
        ctx, raw['edge_index'],
        seed=seed,
        interventional=interventional,
        latent_eta=latent_eta,
        exp_edges=exp_edges,
        beta_str=beta_str,
        deg_ref=deg_ref,
        gamma_hidden=gamma_hidden, gamma_int=gamma_int,
        gen_exp_edges=gen_exp_edges,
        beta_curv=beta_curv,
        curv_scale=curv_scale,
        z0_knot=z0_knot,
    )
    return {**ctx, **sim, 'name': name, 'n': raw['n'], 'edge_index': raw['edge_index']}


def run_one(
    source_name: str,
    target_name: str,
    seed: int,
    *,
    crossfit: bool = True,
    n_folds: int = 5,
    latent_eta: float = 0.0,
    beta_str: float = 0.0,
    gamma_hidden: float = 0.0,
    gamma_int: float = 0.0,
    gen_exp_edges: tuple = None,
    z0_shift: float = 0.0,
    beta_curv: float = 0.0,
    curv_scale: float = 2.0,
    z0_knot: float = 0.0,
    mu_epochs: int = 200,
    pi_s_epochs: int = 300,
    mu_weight_decay: float = 1e-4,
    hidden: int = 64,
    n_boot: int = 0,
    boot_folds: int = 2,
    boot_mu_epochs: int = 120,
    mu_model: str = 'two_stream',
    method: str = 'dr',
    corrupt_weights: bool = False,
    device: str = None,
    verbose: bool = False,
) -> Dict[str, float]:
    """Train (cross-fitted), transport, evaluate dir/spill/total. One result row.

    crossfit=False (n_folds collapses to 1) reproduces the optimistic
    single-fit estimator for the cross-fitting ablation. The latent_eta
    knob injects the community confounder used in the Q3 stress test (it
    is applied to the *target* domain, whose outcomes drive the truth)."""
    seed_everything(seed)

    source = prepare_domain(source_name, seed=seed, interventional=True,
                            beta_str=beta_str, gamma_hidden=gamma_hidden, gamma_int=gamma_int,
                            gen_exp_edges=gen_exp_edges,
                            beta_curv=beta_curv, curv_scale=curv_scale,
                            z0_knot=z0_knot)  # source is unshifted (z0_shift=0)
    exp_edges = source['exp_edges']            # source-T_bar terciles, frozen
    deg_ref = source['deg_ref']                # source degree (mean, std), frozen
    target = prepare_domain(target_name, seed=seed + 7919,
                            interventional=False, latent_eta=latent_eta,
                            exp_edges=exp_edges, beta_str=beta_str,
                            deg_ref=deg_ref, gamma_hidden=gamma_hidden, gamma_int=gamma_int,
                            gen_exp_edges=gen_exp_edges,
                            z0_shift=z0_shift, beta_curv=beta_curv,
                            curv_scale=curv_scale, z0_knot=z0_knot)

    assert target['w'].size(1) == source['w'].size(1), 'source/target w dims must match'

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    folds = n_folds if crossfit else 1

    # Bootstrap-with-refit resampler: re-simulate (T, E, Y) on the FIXED graph
    # each replicate with the SAME frozen exposure edges (source interventional,
    # target observational with the same latent_eta), so the estimand is
    # bootstrap-stable and refitting nuisances propagates mu_hat variance.
    def _resample(boot_seed):
        s_sim = simulate_outcomes(source, source['edge_index'],
                                  seed=boot_seed, interventional=True,
                                  exp_edges=exp_edges, beta_str=beta_str,
                                  deg_ref=deg_ref, gamma_hidden=gamma_hidden, gamma_int=gamma_int,
                                  gen_exp_edges=gen_exp_edges,
                                  beta_curv=beta_curv, curv_scale=curv_scale,
                                  z0_knot=z0_knot)
        t_sim = simulate_outcomes(target, target['edge_index'],
                                  seed=boot_seed + 1, interventional=False,
                                  latent_eta=latent_eta, exp_edges=exp_edges,
                                  beta_str=beta_str, deg_ref=deg_ref,
                                  gamma_hidden=gamma_hidden, gamma_int=gamma_int,
                                  gen_exp_edges=gen_exp_edges,
                                  beta_curv=beta_curv, curv_scale=curv_scale,
                                  z0_knot=z0_knot)
        return {**source, **s_sim}, {**target, **t_sim}

    t0 = time.time()
    if method == 'tarnet':
        # TARNet plug-in baseline: ignores network + transport; no DR/CI/bootstrap.
        est = tarnet_estimate(source, target, device=device, seed=seed)
    else:
        est = crossfit_transport(
            source, target,
            n_folds=folds, seed=seed,
            mu_epochs=mu_epochs, pi_s_epochs=pi_s_epochs,
            mu_weight_decay=mu_weight_decay, hidden=hidden,
            pi_t_known=0.5,  # source is an RCT
            corrupt_weights=corrupt_weights,
            device=device,
            mu_class=MU_MODELS[mu_model],
            verbose=verbose,
            n_boot=n_boot, boot_folds=boot_folds, boot_mu_epochs=boot_mu_epochs,
            boot_resampler=(_resample if n_boot > 0 else None),
        )
    train_time = time.time() - t0

    nan = float('nan')
    row: Dict[str, float] = {
        'source': source_name,
        'target': target_name,
        'seed': seed,
        'method': method if method == 'tarnet' else mu_model,
        'crossfit': int(bool(crossfit)),
        'n_folds': int(folds),
        'latent_eta': float(latent_eta),
        'beta_str': float(beta_str),
        'gamma_hidden': float(gamma_hidden),
        'gamma_int': float(gamma_int),
        'gen_exp_b1': float(gen_exp_edges[0]) if gen_exp_edges else nan,
        'gen_exp_b2': float(gen_exp_edges[1]) if gen_exp_edges else nan,
        'corrupt_weights': int(bool(corrupt_weights)),
        'n_source': int(source['n']),
        'n_target': int(target['n']),
        'min_pi_s': est.get('min_pi_s', nan),
        'max_pi_s': est.get('max_pi_s', nan),
        'mean_r': est.get('mean_r', nan),
        'min_pi_E': est.get('min_pi_E', nan),
        'q99_r': est.get('q99_r', nan),
        'ess_r': est.get('ess_r', nan),
        'train_time_s': train_time,
    }
    for R in ('dir', 'spill', 'total'):
        true = float(target[f'tau_{R}'].mean())
        dr = est[f'tau_{R}_dr']
        plug = est[f'tau_{R}_plug']
        row[f'tau_{R}_true'] = true
        row[f'tau_{R}_dr'] = dr
        row[f'tau_{R}_plug'] = plug
        row[f'bias_{R}'] = dr - true
        row[f'bias_{R}_plug'] = plug - true
        if f'tau_{R}_sn' in est:
            row[f'tau_{R}_sn'] = est[f'tau_{R}_sn']
            row[f'bias_{R}_sn'] = est[f'tau_{R}_sn'] - true
        if f'tau_{R}_shr' in est:
            row[f'tau_{R}_shr'] = est[f'tau_{R}_shr']
            row[f'bias_{R}_shr'] = est[f'tau_{R}_shr'] - true
        if f'tau_{R}_snshr' in est:
            row[f'tau_{R}_snshr'] = est[f'tau_{R}_snshr']
            row[f'bias_{R}_snshr'] = est[f'tau_{R}_snshr'] - true
        row[f'se_{R}'] = est.get(f'se_{R}', nan)
        lo, hi = est.get(f'ci_low_{R}', nan), est.get(f'ci_high_{R}', nan)
        row[f'ci_low_{R}'] = lo
        row[f'ci_high_{R}'] = hi
        row[f'cover_{R}'] = float(lo <= true <= hi) if lo == lo else nan  # nan-safe
        # bootstrap-with-refit CI columns (only when n_boot>0), side by side with
        # the Wald cover so the table shows Wald-undercovers vs bootstrap-fixes.
        if n_boot > 0 and f'boot_ci_low_{R}' in est:
            row[f'boot_se_{R}'] = est[f'boot_se_{R}']
            row[f'boot_ci_low_{R}'] = est[f'boot_ci_low_{R}']
            row[f'boot_ci_high_{R}'] = est[f'boot_ci_high_{R}']
            row[f'boot_cover_{R}'] = float(est[f'boot_ci_low_{R}'] <= true <= est[f'boot_ci_high_{R}'])
    return row


def smoke_test(use_synthetic: bool = True) -> None:
    """Quickest possible sanity check: one seed, 50 epochs.

    Uses synthetic SBM graphs by default (no network download required).
    Pass use_synthetic=False to attempt Twitch DE -> ES.
    """
    if use_synthetic:
        print('[smoke] Using synthetic SBM graphs (sbm-A source -> sbm-B target).')
        src, tgt = 'sbm-A', 'sbm-B'
    else:
        print('[smoke] Loading Twitch-DE (source) and Twitch-ES (target) ...')
        src, tgt = 'DE', 'ES'
    row = run_one(src, tgt, seed=0, mu_epochs=80, pi_s_epochs=150, verbose=True)
    print('\n[smoke] Result:')
    for k, v in row.items():
        if isinstance(v, float):
            print(f'  {k:>18}: {v:+.4f}')
        else:
            print(f'  {k:>18}: {v}')
    print('\n[smoke] If tau_dir_dr is closer to tau_dir_true than tau_dir_plug,'
          ' and cover_dir == 1, the pipeline is working.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true', help='synthetic SBM smoke test (no download)')
    p.add_argument('--smoke-twitch', action='store_true', help='smoke test using real Twitch data')
    p.add_argument('--source', type=str, default='DE')
    p.add_argument('--targets', nargs='+', default=['ES', 'FR', 'PT'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--no_crossfit', action='store_true', help='ablation: single-fit (no cross-fitting)')
    p.add_argument('--n_folds', type=int, default=5)
    p.add_argument('--latent_eta', type=float, default=0.0, help='Q3 latent-confounder strength')
    p.add_argument('--beta_str', type=float, default=0.0,
                   help='structural sensitivity of spillover coef (Q2 stress: 0.1)')
    p.add_argument('--gamma_hidden', type=float, default=0.0,
                   help='hidden structural confounder strength (misspec experiment C)')
    p.add_argument('--gamma_int', type=float, default=0.0,
                   help='treatment-exposure interaction strength (total != dir+spill)')
    p.add_argument('--gen_exp_edges', type=float, nargs=2, default=None,
                   metavar=('C1', 'C2'),
                   help='outcome-generating exposure map b\' (estimator keeps b); misspec C-ii')
    p.add_argument('--mu_epochs', type=int, default=200)
    p.add_argument('--pi_s_epochs', type=int, default=300)
    p.add_argument('--n_boot', type=int, default=0,
                   help='bootstrap-with-refit replicates for honest CI (0=Wald only)')
    p.add_argument('--boot_folds', type=int, default=2, help='cross-fit folds inside each bootstrap replicate')
    p.add_argument('--boot_mu_epochs', type=int, default=120, help='mu epochs per bootstrap replicate')
    p.add_argument('--mu_model',
                   choices=['two_stream', 'single_stream', 'no_exposure',
                            'additive', 'additive_noz', 'two_stream_z'],
                   default='two_stream',
                   help='outcome model: two_stream (orig), single_stream (AIPW ablation), '
                        'no_exposure (misspecified mu), additive/additive_noz/two_stream_z '
                        '(bake-off candidates)')
    p.add_argument('--corrupt_weights', action='store_true',
                   help='ablation: drop transport reweighting (r=1), break the weights nuisance')
    p.add_argument('--method', choices=['dr', 'tarnet'], default='dr',
                   help='estimator: dr (our DR transport) or tarnet (plug-in baseline)')
    p.add_argument('--output', type=str, default='results/twitch_main.csv')
    p.add_argument('--verbose', action='store_true')
    args = p.parse_args()

    if args.smoke:
        smoke_test(use_synthetic=True)
        return
    if args.smoke_twitch:
        smoke_test(use_synthetic=False)
        return

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    _dump_provenance(args)
    rows: List[Dict] = []
    print(f'[run] source={args.source}  targets={args.targets}  seeds={args.seeds}'
          f'  crossfit={not args.no_crossfit}  eta={args.latent_eta}')
    for tgt in args.targets:
        for seed in args.seeds:
            print(f'\n[run] ---- {args.source} -> {tgt}, seed={seed} ----')
            row = run_one(args.source, tgt, seed,
                          crossfit=not args.no_crossfit,
                          n_folds=args.n_folds,
                          latent_eta=args.latent_eta,
                          beta_str=args.beta_str,
                          gamma_hidden=args.gamma_hidden, gamma_int=args.gamma_int,
                          gen_exp_edges=(tuple(args.gen_exp_edges)
                                         if args.gen_exp_edges else None),
                          mu_epochs=args.mu_epochs,
                          pi_s_epochs=args.pi_s_epochs,
                          n_boot=args.n_boot,
                          boot_folds=args.boot_folds,
                          boot_mu_epochs=args.boot_mu_epochs,
                          mu_model=args.mu_model,
                          method=args.method,
                          corrupt_weights=args.corrupt_weights,
                          verbose=args.verbose)
            rows.append(row)
            cv = lambda c: '-' if c != c else int(c)   # nan-safe (tarnet has no CI)
            print(f'  dir:  true={row["tau_dir_true"]:+.4f}'
                  f'  plug={row["tau_dir_plug"]:+.4f} (b={row["bias_dir_plug"]:+.4f})'
                  f'  DR={row["tau_dir_dr"]:+.4f} (b={row["bias_dir"]:+.4f})'
                  f'  cover={cv(row["cover_dir"])}')
            print(f'  spill true={row["tau_spill_true"]:+.4f}'
                  f'  DR={row["tau_spill_dr"]:+.4f} cover={cv(row["cover_spill"])}'
                  f'   | total true={row["tau_total_true"]:+.4f}'
                  f'  DR={row["tau_total_dr"]:+.4f} cover={cv(row["cover_total"])}')

    with open(args.output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f'\n[run] wrote {len(rows)} rows to {args.output}')


def _dump_provenance(args) -> None:
    """Archive config + environment + git commit next to the output CSV,
    so every result is reproducible (no `latest` overwrite: keyed by output
    file stem)."""
    import subprocess
    stem = os.path.splitext(args.output)[0]
    with open(stem + '.config.json', 'w') as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                         stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        commit = 'unknown'
    with open(stem + '.commit', 'w') as f:
        f.write(commit + '\n')
    try:
        import sys
        env = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'],
                                      stderr=subprocess.DEVNULL).decode()
    except Exception:  # noqa: BLE001
        env = 'dependency listing unavailable'
    with open(stem + '.env.txt', 'w') as f:
        f.write(env)


if __name__ == '__main__':
    main()
