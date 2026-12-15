"""Compare plug-in, DR, self-normalized and shrinkage estimates on the Twitch grid.

The snshr and snshr2 outputs use different variance scales for shrinkage.
Use NSEED, EP, Z0_SHIFT and N_FOLDS to configure a run. Set AGG=1 to
summarize completed shards in results/dr_grid_variants. This driver uses CUDA."""
from __future__ import annotations
import os, csv, json, subprocess, time
import numpy as np

EFFECTS = ("dir", "spill", "total")
SOURCE, TARGETS = "DE", ("ES", "FR", "PTBR")
SEEDS = list(range(int(os.environ.get("NSEED", "30"))))
EP = int(os.environ.get("EP", "200"))
STRONG = float(os.environ.get("Z0_SHIFT", "1.2"))
N_FOLDS = int(os.environ.get("N_FOLDS", "5"))
OUTDIR = os.environ.get("OUTDIR", "results/dr_grid_variants")

# every estimator variant crossfit_gnn returns, plus the shrinkage diagnostics
VARIANTS = ("plug", "dr", "sn", "snshr", "snshr2")
DIAGS = ("corrsn", "js", "js2", "varsrc", "varcsn")

# (cell name, mu_kind, corrupt_weights) -- identical to dr_grid_twitch.py
CELLS = [
    ("mu_ok__pi_ok",  "twohead",       False),
    ("mu_bad_pi_ok",  "twohead_noexp", False),
    ("mu_ok__pi_bad", "twohead",       True),
    ("mu_bad_pi_bad", "twohead_noexp", True),
]


def _all_tasks():
    return [(c, tg, s) for c in CELLS for tg in TARGETS for s in SEEDS]


def _run(cell, target, seed, dev):
    from src.run import prepare_domain
    from src.crossfit_gnn import gnn_crossfit_transport
    name, mu_kind, corrupt = cell
    s = prepare_domain(SOURCE, seed=seed, interventional=True, beta_curv=1.0)
    t = prepare_domain(target, seed=seed + 7919, interventional=False,
                       exp_edges=s["exp_edges"], deg_ref=s["deg_ref"],
                       z0_shift=STRONG, beta_curv=1.0)
    true = {R: float(t[f"tau_{R}"].mean()) for R in EFFECTS}
    e = gnn_crossfit_transport(s, t, device=dev, gnn_epochs=EP, n_folds=N_FOLDS,
                               seed=seed, mu_kind=mu_kind, corrupt_weights=corrupt)
    row = {"cell": name, "mu": mu_kind, "pi_bad": int(corrupt),
           "target": target, "seed": seed}
    for R in EFFECTS:
        row[f"true_{R}"] = true[R]
        for v in VARIANTS:
            row[f"{v}_{R}"] = abs(e[f"tau_{R}_{v}"] - true[R])
            row[f"tau_{v}_{R}"] = e[f"tau_{R}_{v}"]
        for d in DIAGS:
            row[f"{d}_{R}"] = e[f"{d}_{R}"]
    return row


def _run_record(path_prefix):
    """seed set, config, git commit next to the raw csv (reproducibility rule)."""
    cfg = {"source": SOURCE, "targets": list(TARGETS), "seeds": SEEDS,
           "epochs": EP, "z0_shift": STRONG, "n_folds": N_FOLDS,
           "cells": [list(c) for c in CELLS], "variants": list(VARIANTS)}
    with open(path_prefix + ".config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        sha = "unknown"
    with open(path_prefix + ".commit", "w") as f:
        f.write(sha + "\n")


def run_shard():
    import torch
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. This grid is a GPU experiment; refusing to "
            "fall back to CPU silently (that would be ~50x slower and usually "
            "signals a broken environment). Fix the environment or set the "
            "device explicitly if a CPU run is really intended.")
    dev = "cuda"
    print(f"[device] {dev} :: {torch.cuda.get_device_name(0)}", flush=True)
    shard, nshard = int(os.environ.get("SHARD", "0")), int(os.environ.get("NSHARD", "1"))
    tasks = [t for i, t in enumerate(_all_tasks()) if i % nshard == shard]
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, f"shard{shard}.csv")
    _run_record(os.path.join(OUTDIR, f"shard{shard}"))
    rows, t0 = [], time.time()
    for j, (c, tg, sd) in enumerate(tasks):
        rows.append(_run(c, tg, sd, dev))
        el = time.time() - t0
        print(f"[shard{shard}] {j+1}/{len(tasks)} {c[0]} ({tg},seed{sd}) "
              f"{el:.0f}s elapsed, {el/(j+1):.1f}s/task", flush=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[shard{shard}] done in {time.time()-t0:.0f}s", flush=True)


def aggregate():
    rows = []
    for fn in sorted(os.listdir(OUTDIR)):
        if fn.startswith("shard") and fn.endswith(".csv"):
            rows += list(csv.DictReader(open(os.path.join(OUTDIR, fn))))
    print(f"=== estimator variants on the DR 2x2 grid, Twitch DE->{{ES,FR,PTBR}} "
          f"({len(rows)} runs, mean |bias| +- sd over seeds) ===\n")
    for R in EFFECTS:
        print(f"--- {R} ---")
        print(f"  {'cell':14s} " + " ".join(f"{v:>16s}" for v in VARIANTS)
              + f" {'js':>7s} {'js2':>7s}")
        for (name, mu, corrupt) in CELLS:
            cr = [r for r in rows if r["cell"] == name]
            if not cr:
                continue
            line = f"  {name:14s} "
            for v in VARIANTS:
                a = np.array([float(r[f"{v}_{R}"]) for r in cr])
                line += f"{a.mean():10.3f}+-{a.std():.3f}"
            for d in ("js", "js2"):
                a = np.array([float(r[f"{d}_{R}"]) for r in cr])
                line += f" {a.mean():7.3f}"
            print(line)
        print()


if __name__ == "__main__":
    if os.environ.get("AGG"):
        aggregate()
    else:
        run_shard()
