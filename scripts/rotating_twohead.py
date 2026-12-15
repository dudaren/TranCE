"""Evaluate the two-head GNN on all ordered pairs within each network family
(Table 1). Each pair uses five seeds. Set AGG=1 to summarize the runs."""
from __future__ import annotations
import os, csv, itertools
import numpy as np

EFFECTS = ("dir", "spill", "total")
TWITCH = ("DE", "ENGB", "ES", "FR", "PTBR")
FB100 = ("Amherst41", "Cornell5", "Johns Hopkins55", "Reed98")
FAMILIES = {"twitch": TWITCH, "fb100": FB100}
STRONG = 1.2
SEEDS = list(range(5))
OUTDIR = "results/rotating_twohead"
EP = int(os.environ.get("EP", "200"))


def _pairs(regions):
    return [(a, b) for a, b in itertools.product(regions, regions) if a != b]


def _all_tasks():
    tasks = []
    for fam, regions in FAMILIES.items():
        for (src, tg) in _pairs(regions):
            for s in SEEDS:
                tasks.append((fam, src, tg, s))
    return tasks


def _run(fam, src, target, seed, dev):
    from src.determinism import set_global_determinism, seed_everything
    set_global_determinism(); seed_everything(seed)
    from src.run import prepare_domain
    from src.crossfit_gnn import gnn_crossfit_transport
    s = prepare_domain(src, seed=seed, interventional=True, beta_curv=1.0)
    t = prepare_domain(target, seed=seed + 7919, interventional=False,
                       exp_edges=s["exp_edges"], deg_ref=s["deg_ref"],
                       z0_shift=STRONG, beta_curv=1.0)
    true = {R: float(t[f"tau_{R}"].mean()) for R in EFFECTS}
    e = gnn_crossfit_transport(s, t, device=dev, gnn_epochs=EP, n_folds=5, seed=seed,
                               mu_kind="twohead")
    return {"fam": fam, "method": "twohead", "src": src, "target": target, "seed": seed,
            **{f"ab_{R}": abs(e[f"tau_{R}_snshr"] - true[R]) for R in EFFECTS},
            **{f"ab_plug_{R}": abs(e[f"tau_{R}_plug"] - true[R]) for R in EFFECTS}}


def run_shard():
    import torch
    torch.set_num_threads(4)
    from src.determinism import set_global_determinism
    set_global_determinism()
    shard, nshard = int(os.environ.get("SHARD", "0")), int(os.environ.get("NSHARD", "1"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    done = set()
    snap = os.path.join(OUTDIR, "done_snapshot.csv")
    if os.environ.get("RESUME") and os.path.exists(snap):
        for r in csv.DictReader(open(snap)):
            done.add((r["fam"], r["src"], r["target"], r["seed"]))
    tasks = [t for i, t in enumerate(_all_tasks()) if i % nshard == shard
             and (t[0], t[1], t[2], str(t[3])) not in done]
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, f"shard{shard}.csv")
    rows = []
    for j, (fm, sr, tg, sd) in enumerate(tasks):
        rows.append(_run(fm, sr, tg, sd, dev))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[shard{shard}] {j+1}/{len(tasks)} {fm} ({sr}->{tg},seed{sd})", flush=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[shard{shard}] done", flush=True)


def aggregate():
    raw = []
    files = [f for f in sorted(os.listdir(OUTDIR)) if f.endswith(".csv")
             and (f.startswith("shard") or f == "done_snapshot.csv")]
    for fn in files:
        raw += list(csv.DictReader(open(os.path.join(OUTDIR, fn))))
    seen = {}
    for r in raw:
        seen[(r["fam"], r["src"], r["target"], r["seed"])] = r
    rows = list(seen.values())
    from collections import Counter
    print("coverage:", dict(Counter(r["fam"] for r in rows)), "| unique:", len(rows))
    for fam in ["twitch", "fb100"]:
        rs = [r for r in rows if r["fam"] == fam]
        print(f"=== {fam} rotating two-head, mean +/- sd (n over all pairs) ===")
        cells = []
        for R in EFFECTS:
            v = [float(r[f"ab_{R}"]) for r in rs]
            cells.append(f"{np.mean(v):.3f}+-{np.std(v,ddof=1):.3f}" if v else "NA")
        print("  twohead:", cells, f"(n={len(rs)})")
        pcells = []
        for R in EFFECTS:
            v = [float(r[f"ab_plug_{R}"]) for r in rs
                 if r.get(f"ab_plug_{R}") not in (None, "")]
            pcells.append(f"{np.mean(v):.3f}+-{np.std(v,ddof=1):.3f}" if v else "NA")
        print("  OM(plug):", pcells, f"(n={sum(1 for r in rs if r.get('ab_plug_dir') not in (None, ''))})")


if __name__ == "__main__":
    if os.environ.get("AGG"):
        aggregate()
    else:
        run_shard()
