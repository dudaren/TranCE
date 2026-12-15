"""Compute structural gaps and transport bias across four Facebook-100 networks.
Use MODE=dg for the structural-gap matrix, MODE=bias to estimate bias
and MODE=plot to render the component plots."""
from __future__ import annotations
import os, csv, itertools
import numpy as np

from src.fb100_loader import FB100_SCHOOLS
SCHOOLS = list(FB100_SCHOOLS)
SHORT = {"Amherst41": "Amherst", "Bowdoin47": "Bowdoin", "Cornell5": "Cornell",
         "Hamilton46": "Hamilton", "Johns Hopkins55": "JHopkins",
         "Reed98": "Reed", "Swarthmore42": "Swarth"}
EFF = ("dir", "spill", "total"); BETA = 0.1; SEEDS = list(range(5))
OUTDIR = "results/fb100_heatmap"


def delta_g_matrix():
    import warnings; warnings.filterwarnings("ignore")
    from src.run import prepare_domain
    from src.metrics import mmd_fstr
    ctx = {s: prepare_domain(s, seed=0, interventional=True, beta_str=BETA) for s in SCHOOLS}
    M = np.full((len(SCHOOLS), len(SCHOOLS)), np.nan)
    for i, si in enumerate(SCHOOLS):
        for j, sj in enumerate(SCHOOLS):
            if i == j:
                continue
            tj = prepare_domain(sj, seed=7919, interventional=False,
                                exp_edges=ctx[si]["exp_edges"], deg_ref=ctx[si]["deg_ref"],
                                beta_str=BETA, z0_shift=0.0)
            M[i, j] = float(mmd_fstr(ctx[si]["F_str"], tj["F_str"]))
            print(f"  dG[{SHORT[si]}->{SHORT[sj]}]={M[i,j]:.3f}", flush=True)
    os.makedirs(OUTDIR, exist_ok=True)
    np.savetxt(os.path.join(OUTDIR, "delta_g.csv"), M, delimiter=",")
    print("saved", os.path.join(OUTDIR, "delta_g.csv"))
    return M


def _pairs():
    return [(si, sj) for si, sj in itertools.product(SCHOOLS, SCHOOLS) if si != sj]


def bias_shard():
    import warnings; warnings.filterwarnings("ignore")
    import torch
    from src.run import run_one
    torch.set_num_threads(4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    shard, nshard = int(os.environ.get("SHARD", "0")), int(os.environ.get("NSHARD", "1"))
    tasks = [t for k, t in enumerate(_pairs()) if k % nshard == shard]
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, f"bias_shard{shard}.csv"); rows = []
    for (si, sj) in tasks:
        for s in SEEDS:
            r = run_one(si, sj, s, beta_str=BETA, mu_model="single_stream", method="dr",
                        z0_shift=0.0, n_folds=5, device=dev, mu_epochs=200, pi_s_epochs=300)
            rows.append({"src": si, "tgt": sj, "seed": s,
                         **{f"ab_{R}": abs(r[f"bias_{R}"]) for R in EFF}})
        print(f"[shard{shard}] {SHORT[si]}->{SHORT[sj]} done", flush=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def bias_matrix(effect="spill"):
    rows = []
    for fn in sorted(os.listdir(OUTDIR)):
        if fn.startswith("bias_shard") and fn.endswith(".csv"):
            rows += list(csv.DictReader(open(os.path.join(OUTDIR, fn))))
    M = np.full((len(SCHOOLS), len(SCHOOLS)), np.nan)
    for i, si in enumerate(SCHOOLS):
        for j, sj in enumerate(SCHOOLS):
            rs = [r for r in rows if r["src"] == si and r["tgt"] == sj]
            if rs:
                M[i, j] = np.mean([float(r[f"ab_{effect}"]) for r in rs])
    return M


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labs = [SHORT[s] for s in SCHOOLS]
    figdir = "results/figures"
    os.makedirs(figdir, exist_ok=True)

    def heat(M, title, fname, cmap="RdBu_r", vmax=None):
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        vmax = vmax or np.nanmax(M)
        im = ax.imshow(M, cmap=cmap, vmin=0, vmax=vmax)
        ax.set_xticks(range(len(labs))); ax.set_yticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(labs, fontsize=7)
        ax.set_xlabel("target $\\Pi^{*}$", fontsize=8); ax.set_ylabel("source $\\Pi$", fontsize=8)
        for i in range(len(labs)):
            for j in range(len(labs)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                            fontsize=6, color="black")
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout(); fig.savefig(os.path.join(figdir, fname), bbox_inches="tight")
        print("wrote", os.path.join(figdir, fname))

    dg = np.loadtxt(os.path.join(OUTDIR, "delta_g.csv"), delimiter=",")
    heat(dg, "Structural gap $\\Delta_G$ (FB100, all source--target pairs)",
         "fb100_deltag_heatmap.pdf", cmap="RdBu_r")
    if os.path.exists(os.path.join(OUTDIR, "bias_shard0.csv")):
        heat(bias_matrix("spill"), "Spillover $|$bias$|$ (FB100 transport, all pairs)",
             "fb100_spillbias_heatmap.pdf", cmap="RdBu_r")


if __name__ == "__main__":
    mode = os.environ.get("MODE", "dg")
    if mode == "dg":
        delta_g_matrix()
    elif mode == "bias":
        if os.environ.get("AGG"):
            print(bias_matrix("spill"))
        else:
            bias_shard()
    elif mode == "plot":
        plot()
