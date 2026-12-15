"""Build Figure 2 from the Facebook-100 and Twitch structural-gap matrices
and the two-head bias estimates in results/heatmap_curv0."""
from __future__ import annotations
import os, csv
import numpy as np

FB_LABS = ["Amherst", "Cornell", "JHopkins", "Reed"]
FB_SCH = ["Amherst41", "Cornell5", "Johns Hopkins55", "Reed98"]
TW_LABS = ["DE", "ENGB", "ES", "FR", "PTBR"]
FIGDIR = "results/figures"


def _bias_matrix(outdir, order, effect="spill"):
    rows = []
    for fn in sorted(os.listdir(outdir)):
        if fn.startswith("bias_shard") and fn.endswith(".csv"):
            rows += list(csv.DictReader(open(os.path.join(outdir, fn))))
    M = np.full((len(order), len(order)), np.nan)
    for i, si in enumerate(order):
        for j, sj in enumerate(order):
            rs = [r for r in rows if r["src"] == si and r["tgt"] == sj]
            if rs:
                M[i, j] = np.mean([float(r[f"ab_{effect}"]) for r in rs])
    return M


def main():
    import matplotlib
    matplotlib.use("Agg")
    # AAAI rejects Type 3 fonts, so embed TrueType (Type 42) fonts instead.
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    import matplotlib.pyplot as plt

    fb_dg = np.loadtxt("results/fb100_heatmap/delta_g.csv", delimiter=",")
    tw_dg = np.loadtxt("results/twitch_heatmap/delta_g.csv", delimiter=",")
    fb_b = _bias_matrix("results/heatmap_curv0", FB_SCH)   # two-head main model, beta_curv=0
    tw_b = _bias_matrix("results/heatmap_curv0", TW_LABS)  # two-head main model, beta_curv=0

    panels = [
        (fb_dg, FB_LABS, r"(a) Structural gap $\Delta_G$ (Facebook-100)"),
        (tw_dg, TW_LABS, r"(b) Structural gap $\Delta_G$ (Twitch)"),
        (fb_b, FB_LABS, r"(c) Spillover $|$bias$|$ (Facebook-100)"),
        (tw_b, TW_LABS, r"(d) Spillover $|$bias$|$ (Twitch)"),
    ]

    # Both quantities are magnitudes with a meaningful zero, so each row gets one
    # SEQUENTIAL single-hue ramp (a diverging map would invent a midpoint that
    # means nothing here). The two panels in a row share vmax, otherwise a 0.02
    # cell and a 0.10 cell render the same shade and the panels cannot be
    # compared, which is what a reader needs to do.
    row_max = [max(np.nanmax(panels[0][0]), np.nanmax(panels[1][0])),
               max(np.nanmax(panels[2][0]), np.nanmax(panels[3][0]))]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.2))
    ims = []
    for k, (ax, (M, labs, title)) in enumerate(zip(axes.ravel(), panels)):
        vmax = row_max[k // 2]
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=vmax)
        ims.append(im)
        ax.set_xticks(range(len(labs)))
        ax.set_yticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticklabels(labs, fontsize=7.5)
        ax.set_xlabel(r"target $\Pi^{*}$", fontsize=8.5)
        ax.set_ylabel(r"source $\Pi$", fontsize=8.5)
        for i in range(len(labs)):
            for j in range(len(labs)):
                if not np.isnan(M[i, j]):
                    v = M[i, j]
                    # every cell is direct-labelled, so the exact value is
                    # readable whatever the reader's colour vision
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if v > 0.60 * vmax else "black")
        ax.set_title(title, fontsize=9.5, pad=4)
    fig.tight_layout(w_pad=1.6, h_pad=1.4)
    # one shared colourbar per row, placed to the right of that row
    for r in (0, 1):
        cb = fig.colorbar(ims[2 * r], ax=list(axes[r]), fraction=0.030, pad=0.02)
        cb.ax.tick_params(labelsize=7.5)
        cb.set_label(r"$\Delta_G$" if r == 0 else r"spillover $|$bias$|$", fontsize=8)
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "multisource_heatmaps.pdf")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
