"""Measure absolute bias on the Twitch misspecification grid (Table 3).

DE is the source and ES, FR and PTBR are the targets. Each run varies the
outcome model and the weighting configuration. Set NSEED and EP to choose
the number of seeds and epochs. Set AGG=1 to summarize completed shards."""
from __future__ import annotations
import os, csv
import numpy as np

EFFECTS = ("dir", "spill", "total")
SOURCE, TARGETS = "DE", ("ES", "FR", "PTBR")
SEEDS = list(range(int(os.environ.get("NSEED", "30"))))
EP = int(os.environ.get("EP", "200"))
STRONG = float(os.environ.get("Z0_SHIFT", "1.2"))   # match ablations/main table
OUTDIR = os.environ.get("OUTDIR", "results/dr_grid_twitch")

# (cell name, mu_kind, corrupt_weights)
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
    e = gnn_crossfit_transport(s, t, device=dev, gnn_epochs=EP, n_folds=5, seed=seed,
                               mu_kind=mu_kind, corrupt_weights=corrupt)
    row = {"cell": name, "mu": mu_kind, "pi_bad": int(corrupt),
           "target": target, "seed": seed}
    for R in EFFECTS:
        row[f"dr_{R}"] = abs(e[f"tau_{R}_snshr"] - true[R])
        row[f"plug_{R}"] = abs(e[f"tau_{R}_plug"] - true[R])
    return row


def run_shard():
    import torch
    torch.set_num_threads(4)
    shard, nshard = int(os.environ.get("SHARD", "0")), int(os.environ.get("NSHARD", "1"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tasks = [t for i, t in enumerate(_all_tasks()) if i % nshard == shard]
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, f"shard{shard}.csv")
    rows = []
    for j, (c, tg, sd) in enumerate(tasks):
        rows.append(_run(c, tg, sd, dev))
        print(f"[shard{shard}] {j+1}/{len(tasks)} {c[0]} ({tg},seed{sd})", flush=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[shard{shard}] done", flush=True)


def aggregate():
    rows = []
    for fn in sorted(os.listdir(OUTDIR)):
        if fn.startswith("shard") and fn.endswith(".csv"):
            rows += list(csv.DictReader(open(os.path.join(OUTDIR, fn))))
    print(f"=== DR 2x2 misspecification grid on Twitch DE->{{ES,FR,PTBR}} "
          f"({len(rows)} runs) ===")
    print(f"  {'cell':14s} {'':>6s} " + " ".join(f"{R:>14s}" for R in EFFECTS))
    for (name, mu, corrupt) in CELLS:
        cr = [r for r in rows if r["cell"] == name]
        if not cr:
            continue
        drline = f"  {name:14s} {'DR':>6s} "
        plline = f"  {'':14s} {'plug':>6s} "
        for R in EFFECTS:
            dr = np.mean([float(r[f"dr_{R}"]) for r in cr])
            pl = np.mean([float(r[f"plug_{R}"]) for r in cr])
            drline += f"{dr:14.3f}"
            plline += f"{pl:14.3f}"
        print(drline)
        print(plline)


if __name__ == "__main__":
    if os.environ.get("AGG"):
        aggregate()
    else:
        run_shard()
