"""Vary the strength of the hidden confounder on DE to ES, FR and PTBR.
Set Z0_SHIFT=0 for the sensitivity analysis in the paper. Set AGG=1 to
summarize completed shards. Both runs must use the same OUTDIR."""
from __future__ import annotations
import os, csv
from math import sqrt
import numpy as np

EFFECTS = ("dir", "spill", "total")
GAMMAS = (0.0, 0.5, 1.0, 2.0)
TARGETS = ("ES", "FR", "PTBR")
SEEDS = list(range(int(os.environ.get("SEED_START", "0")), int(os.environ.get("SEED_END", "10"))))
Z0_SHIFT = float(os.environ.get("Z0_SHIFT", "1.2"))
BETA_CURV = float(os.environ.get("BETA_CURV", "1.0"))
BETA_STR = float(os.environ.get("BETA_STR", "0.0"))
OUTDIR = os.environ.get("OUTDIR", "results/hidden_twohead")
EP = int(os.environ.get("EP", "200"))
N_BOOT = int(os.environ.get("N_BOOT", "20"))
BOOT_FOLDS = int(os.environ.get("BOOT_FOLDS", "2"))
BOOT_EP = int(os.environ.get("BOOT_EP", "120"))
Z = 1.96


def _all_tasks():
    return [(g, tg, s) for g in GAMMAS for tg in TARGETS for s in SEEDS]


def _run(gh, target, seed, dev):
    from src.determinism import set_global_determinism, seed_everything
    set_global_determinism(); seed_everything(seed)
    from src.run import prepare_domain
    from src.data import simulate_outcomes
    from src.crossfit_gnn import gnn_crossfit_transport
    s = prepare_domain("DE", seed=seed, interventional=True, beta_curv=BETA_CURV,
                       beta_str=BETA_STR, gamma_hidden=gh)
    t = prepare_domain(target, seed=seed + 7919, interventional=False,
                       exp_edges=s["exp_edges"], deg_ref=s["deg_ref"],
                       z0_shift=Z0_SHIFT, beta_curv=BETA_CURV,
                       beta_str=BETA_STR, gamma_hidden=gh)
    true = {R: float(t[f"tau_{R}"].mean()) for R in EFFECTS}
    pt = gnn_crossfit_transport(s, t, device=dev, gnn_epochs=EP, n_folds=5,
                                seed=seed, mu_kind="twohead")

    def resample(bseed):
        s_sim = simulate_outcomes(s, s["edge_index"], seed=bseed,
                                  interventional=True, exp_edges=s["exp_edges"],
                                  deg_ref=s["deg_ref"], beta_curv=BETA_CURV,
                                  beta_str=BETA_STR, gamma_hidden=gh)
        t_sim = simulate_outcomes(t, t["edge_index"], seed=bseed + 1,
                                  interventional=False, exp_edges=s["exp_edges"],
                                  deg_ref=s["deg_ref"], beta_curv=BETA_CURV,
                                  beta_str=BETA_STR, gamma_hidden=gh)
        return {**s, **s_sim}, {**t, **t_sim}

    boot = {R: [] for R in EFFECTS}
    for b in range(N_BOOT):
        bseed = seed * 1_000_000 + 7919 * (b + 1)
        s_b, t_b = resample(bseed)
        est_b = gnn_crossfit_transport(s_b, t_b, device=dev, gnn_epochs=BOOT_EP,
                                       n_folds=BOOT_FOLDS, seed=bseed,
                                       mu_kind="twohead")
        for R in EFFECTS:
            boot[R].append(est_b[f"tau_{R}_snshr"])

    row = {"gamma_hidden": gh, "target": target, "seed": seed}
    for R in EFFECTS:
        arr = np.asarray(boot[R], dtype=float)
        se = float(arr.std(ddof=1))
        point = pt[f"tau_{R}_snshr"]
        lo, hi = point - Z * se, point + Z * se
        row.update({f"true_{R}": true[R], f"snshr_{R}": point,
                    f"plug_{R}": pt[f"tau_{R}_plug"], f"se_{R}": se,
                    f"lo_{R}": lo, f"hi_{R}": hi,
                    f"cov_{R}": int(lo <= true[R] <= hi)})
    return row


def run_shard():
    import torch
    torch.set_num_threads(4)
    from src.determinism import set_global_determinism
    set_global_determinism()
    shard, nshard = int(os.environ.get("SHARD", "0")), int(os.environ.get("NSHARD", "1"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, f"shard{shard}.csv")
    done = set()
    if os.environ.get("RESUME") and os.path.exists(path):
        for r in csv.DictReader(open(path)):
            done.add((float(r["gamma_hidden"]), r["target"], int(r["seed"])))
    tasks = [t for i, t in enumerate(_all_tasks()) if i % nshard == shard
             and t not in done]
    rows = [dict(r) for r in csv.DictReader(open(path))] if done else []
    for j, (gh, tg, sd) in enumerate(tasks):
        rows.append(_run(gh, tg, sd, dev))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[shard{shard}] {j+1}/{len(tasks)} gh{gh} ({tg},seed{sd})", flush=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[shard{shard}] done", flush=True)


def aggregate():
    rows = []
    for fn in sorted(os.listdir(OUTDIR)):
        if fn.startswith("shard") and fn.endswith(".csv"):
            rows += list(csv.DictReader(open(os.path.join(OUTDIR, fn))))
    print(f"n={len(rows)}  (expect {len(_all_tasks())})")
    print("=== fig:hidden re-run, two-head GNN, strong-shift DE->{ES,FR,PTBR} ===")
    print(f"{'gamma':>6} | |bias| TranCE / OM (dir, spill, total) | coverage (dir, spill, total)")
    for g in GAMMAS:
        rs = [r for r in rows if float(r["gamma_hidden"]) == g]
        if not rs:
            continue
        parts, covs = [], []
        for R in EFFECTS:
            bt = np.mean([abs(float(r[f"snshr_{R}"]) - float(r[f"true_{R}"])) for r in rs])
            bo = np.mean([abs(float(r[f"plug_{R}"]) - float(r[f"true_{R}"])) for r in rs])
            parts.append(f"{bt:.3f}/{bo:.3f}")
            covs.append(f"{np.mean([int(r[f'cov_{R}']) for r in rs]):.2f}")
        print(f"{g:>6} | {'  '.join(parts)} | {'  '.join(covs)}  (n={len(rs)})")


if __name__ == "__main__":
    if os.environ.get("AGG"):
        aggregate()
    else:
        run_shard()
