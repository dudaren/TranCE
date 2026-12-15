"""Estimator ablations with the MAIN model (two-head GNN, deterministic) on
the main strong-shift setting (DE -> ES/FR/PTBR, z0_shift=1.2, beta_curv=1.0).
MODE env selects the ablation:
  adjset : drop the structural features F_str from the adjustment set w
           (selection propensity sees only Z and Z_bar)
  nocf   : no cross-fitting (n_folds=1, train == evaluate)
  bins2  : 2-level exposure map   (driver must export N_EXP_LEVELS=2)
  bins5  : 5-level exposure map   (driver must export N_EXP_LEVELS=5)
The 3-bin cross-fitted full-w reference is the gamma_int=0 slice of
results/interact_twohead (same protocol, same seeds). Each bins mode is scored
against its own DGP truth, generated under the same k-level map.

Sharded:   MODE=m SHARD=k NSHARD=n CUDA_VISIBLE_DEVICES=g python ablations_twohead.py
Aggregate: AGG=1 python ablations_twohead.py   (all modes it can find)
"""
from __future__ import annotations
import os, csv
import numpy as np
import torch

EFFECTS = ("dir", "spill", "total")
TARGETS = ("ES", "FR", "PTBR")
SEEDS = list(range(10))
STRONG = 1.2
MODES = ("adjset", "nocf", "bins2", "bins5")
BASEDIR = "results/ablations_twohead"
EP = int(os.environ.get("EP", "200"))


def _all_tasks():
    return [(tg, s) for tg in TARGETS for s in SEEDS]


def _strip_fstr(dom):
    dom = dict(dom)
    dom["w"] = torch.cat([dom["Z"], dom["Z_bar"]], dim=1)
    return dom


def _run(mode, target, seed, dev):
    from src.determinism import set_global_determinism, seed_everything
    set_global_determinism(); seed_everything(seed)
    from src.run import prepare_domain
    from src.data import N_EXP_LEVELS
    from src.crossfit_gnn import gnn_crossfit_transport
    if mode == "bins2":
        assert N_EXP_LEVELS == 2, "driver must export N_EXP_LEVELS=2"
    if mode == "bins5":
        assert N_EXP_LEVELS == 5, "driver must export N_EXP_LEVELS=5"
    s = prepare_domain("DE", seed=seed, interventional=True, beta_curv=1.0)
    t = prepare_domain(target, seed=seed + 7919, interventional=False,
                       exp_edges=s["exp_edges"], deg_ref=s["deg_ref"],
                       z0_shift=STRONG, beta_curv=1.0)
    if mode == "adjset":
        s, t = _strip_fstr(s), _strip_fstr(t)
    true = {R: float(t[f"tau_{R}"].mean()) for R in EFFECTS}
    e = gnn_crossfit_transport(s, t, device=dev, gnn_epochs=EP,
                               n_folds=1 if mode == "nocf" else 5,
                               seed=seed, mu_kind="twohead")
    row = {"mode": mode, "n_levels": N_EXP_LEVELS, "target": target, "seed": seed}
    for R in EFFECTS:
        row[f"true_{R}"] = true[R]
        row[f"snshr_{R}"] = e[f"tau_{R}_snshr"]
        row[f"plug_{R}"] = e[f"tau_{R}_plug"]
    return row


def run_shard():
    torch.set_num_threads(4)
    from src.determinism import set_global_determinism
    set_global_determinism()
    mode = os.environ["MODE"]
    assert mode in MODES
    outdir = os.path.join(BASEDIR, mode)
    shard, nshard = int(os.environ.get("SHARD", "0")), int(os.environ.get("NSHARD", "1"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"shard{shard}.csv")
    done = set()
    if os.environ.get("RESUME") and os.path.exists(path):
        for r in csv.DictReader(open(path)):
            done.add((r["target"], int(r["seed"])))
    tasks = [t for i, t in enumerate(_all_tasks()) if i % nshard == shard
             and t not in done]
    rows = [dict(r) for r in csv.DictReader(open(path))] if done else []
    for j, (tg, sd) in enumerate(tasks):
        rows.append(_run(mode, tg, sd, dev))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[{mode}:shard{shard}] {j+1}/{len(tasks)} ({tg},seed{sd})", flush=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[{mode}:shard{shard}] done", flush=True)


def aggregate():
    print("=== ablations, two-head GNN, strong-shift DE->{ES,FR,PTBR}, |bias| mean+-sd ===")
    for mode in MODES:
        outdir = os.path.join(BASEDIR, mode)
        if not os.path.isdir(outdir):
            continue
        rows = []
        for fn in sorted(os.listdir(outdir)):
            if fn.startswith("shard") and fn.endswith(".csv"):
                rows += list(csv.DictReader(open(os.path.join(outdir, fn))))
        cells = []
        for R in EFFECTS:
            b = [abs(float(r[f"snshr_{R}"]) - float(r[f"true_{R}"])) for r in rows]
            cells.append(f"{np.mean(b):.3f}+-{np.std(b, ddof=1):.3f}" if b else "NA")
        print(f"  {mode:7s}", cells, f"(n={len(rows)})")


if __name__ == "__main__":
    if os.environ.get("AGG"):
        aggregate()
    else:
        run_shard()
