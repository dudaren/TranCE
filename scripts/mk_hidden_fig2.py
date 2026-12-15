"""Plot bias and interval coverage from results/hidden_clean."""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

BASE = "results/hidden_clean"
GAMMAS = [0.0, 0.5, 1.0, 2.0]
rows = []
for fn in sorted(os.listdir(BASE)):
    if fn.startswith("shard") and fn.endswith(".csv"):
        rows += list(csv.DictReader(open(os.path.join(BASE, fn))))
rows = [r for r in rows if int(r["seed"]) < 5]

def stat(g, key, absdiff=None):
    rs = [r for r in rows if float(r["gamma_hidden"]) == g]
    if absdiff:
        v = [abs(float(r[key]) - float(r[absdiff])) for r in rs]
    else:
        v = [float(r[key]) for r in rs]
    return np.mean(v), np.std(v, ddof=1) / np.sqrt(len(v))

BLUE, RED, DARK = "#2c5fa8", "#c0392b", "#333333"
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7, "figure.dpi": 200,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.35, 1.55), gridspec_kw=dict(wspace=0.42))

x = np.array(GAMMAS)
series = [("snshr_dir", "true_dir", BLUE, "o", "-", "dir $|$bias$|$"),
          ("snshr_spill", "true_spill", RED, "s", "-", "spill $|$bias$|$"),
          ("snshr_total", "true_total", DARK, "^", "-", "total $|$bias$|$")]
for key, tkey, col, mk, ls, lab in series:
    m, se = zip(*[stat(g, key, tkey) for g in GAMMAS])
    a1.errorbar(x, m, se, color=col, marker=mk, ms=3, lw=1.3, ls=ls,
                capsize=1.5, label=lab)
hw = [1.96 * stat(g, "se_spill")[0] for g in GAMMAS]
a1.plot(x, hw, color="0.45", marker="d", ms=3, lw=1.2, ls=":",
        label="spill CI half-width")
a1.set_xlabel(r"hidden confounder $\gamma$"); a1.set_ylabel("")
a1.set_xticks(GAMMAS); a1.set_ylim(0, 0.62)
a1.legend(frameon=False, fontsize=5.4, handlelength=1.6, labelspacing=0.25,
          borderpad=0.1, loc="upper left")

a2.axhline(0.95, color="0.55", ls=":", lw=0.9)
for R, col, mk in [("dir", BLUE, "o"), ("spill", RED, "s"), ("total", DARK, "^")]:
    cov = [stat(g, f"cov_{R}")[0] for g in GAMMAS]
    a2.plot(x, cov, color=col, marker=mk, ms=3, lw=1.3, label=R)
a2.text(1.02, 0.955, "0.95", color="0.4", fontsize=5.8,
        transform=a2.get_yaxis_transform(), ha="left", va="bottom")
a2.set_xlabel(r"hidden confounder $\gamma$"); a2.set_ylabel("coverage")
a2.set_xticks(GAMMAS); a2.set_ylim(0.6, 1.03)
a2.legend(frameon=False, fontsize=5.4, handlelength=1.4, labelspacing=0.2,
          borderpad=0.1, loc="lower right")

for ax in (a1, a2):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", lw=0.4, alpha=0.35)
    ax.tick_params(length=2.5, labelsize=6.5)

Path("results/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("results/figures/hidden_confounding.pdf", bbox_inches="tight")
fig.savefig("results/figures/hidden_confounding.png", dpi=200, bbox_inches="tight")
print("written")
