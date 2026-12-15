"""fig:multisource bias panels re-run with the MAIN model (two-head GNN,
deterministic). Structural-gap protocol: z0_shift=0, beta_str=0.1, every
within-family ordered pair, 5 seeds. The Delta_G panels are estimator-free and
are reused from results/{twitch,fb100}_heatmap/delta_g.csv.

Sharded:   SHARD=k NSHARD=n CUDA_VISIBLE_DEVICES=g python heatmap_twohead.py
Aggregate: AGG=1 python heatmap_twohead.py
"""
from __future__ import annotations
import os, csv, itertools
import numpy as np

EFFECTS = ("dir", "spill", "total")
TWITCH = ("DE", "ENGB", "ES", "FR", "PTBR")
FB100 = ("Amherst41", "Cornell5", "Johns Hopkins55", "Reed98")
FAMILIES = {"twitch": TWITCH, "fb100": FB100}
BETA = 0.1
SEEDS = list(range(5))
OUTDIR = os.environ.get("OUTDIR", "results/heatmap_twohead")
BETA_CURV = float(os.environ.get("BETA_CURV", "1.0"))
EP = int(os.environ.get("EP", "200"))


def _all_tasks():
    tasks = []
    for fam, regions in FAMILIES.items():
        for (a, b) in itertools.product(regions, regions):
            if a != b:
                for s in SEEDS:
                    tasks.append((fam, a, b, s))
    return tasks


def _run(fam, src, target, seed, dev):
    from src.determinism import set_global_determinism, seed_everything
    set_global_determinism(); seed_everything(seed)
    from src.run import prepare_domain
    from src.crossfit_gnn import gnn_crossfit_transport
    s = prepare_domain(src, seed=seed, interventional=True,
                       beta_str=BETA, beta_curv=BETA_CURV)
    t = prepare_domain(target, seed=seed + 7919, interventional=False,
                       exp_edges=s["exp_edges"], deg_ref=s["deg_ref"],
                       beta_str=BETA, z0_shift=0.0, beta_curv=BETA_CURV)
    true = {R: float(t[f"tau_{R}"].mean()) for R in EFFECTS}
    e = gnn_crossfit_transport(s, t, device=dev, gnn_epochs=EP, n_folds=5,
                               seed=seed, mu_kind="twohead")
    return {"fam": fam, "src": src, "tgt": target, "seed": seed,
            **{f"ab_{R}": abs(e[f"tau_{R}_snshr"] - true[R]) for R in EFFECTS}}


def run_shard():
    import torch
    torch.set_num_threads(4)
    from src.determinism import set_global_determinism
    set_global_determinism()
    shard, nshard = int(os.environ.get("SHARD", "0")), int(os.environ.get("NSHARD", "1"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, f"bias_shard{shard}.csv")
    done = set()
    if os.environ.get("RESUME") and os.path.exists(path):
        for r in csv.DictReader(open(path)):
            done.add((r["fam"], r["src"], r["tgt"], int(r["seed"])))
    tasks = [t for i, t in enumerate(_all_tasks()) if i % nshard == shard
             and t not in done]
    rows = [dict(r) for r in csv.DictReader(open(path))] if done else []
    for j, (fm, sr, tg, sd) in enumerate(tasks):
        rows.append(_run(fm, sr, tg, sd, dev))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[shard{shard}] {j+1}/{len(tasks)} {fm} ({sr}->{tg},seed{sd})", flush=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[shard{shard}] done", flush=True)


def aggregate():
    rows = []
    for fn in sorted(os.listdir(OUTDIR)):
        if fn.startswith("bias_shard") and fn.endswith(".csv"):
            rows += list(csv.DictReader(open(os.path.join(OUTDIR, fn))))
    print(f"n={len(rows)} (expect {len(_all_tasks())})")
    for fam, order in FAMILIES.items():
        print(f"=== {fam} spillover |bias| per pair (mean over seeds) ===")
        for si in order:
            line = []
            for sj in order:
                rs = [r for r in rows if r["fam"] == fam and r["src"] == si and r["tgt"] == sj]
                line.append(f"{np.mean([float(r['ab_spill']) for r in rs]):.3f}" if rs else "  -  ")
            print(f"  {si:16s}", " ".join(f"{c:>6s}" for c in line))


if __name__ == "__main__":
    if os.environ.get("AGG"):
        aggregate()
    else:
        run_shard()
