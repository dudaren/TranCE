"""TranCE pipeline flowchart, single-column 2x2+1 grid layout.
Row 1: interventional graph + observational graph (joined by a plus).
Row 2: two-stream outcome model | domain and design weights.
Row 3: cell-wise DR -> three effect chips.
Straight arrows only, labels offset from every line. Writes
results/figures/pipeline_flowchart.pdf + PNG preview.
"""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

# AAAI camera-ready: embed Type 42 (TrueType) fonts, no Type 3.
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

BLUE = (30 / 255, 80 / 255, 200 / 255)
RED = (200 / 255, 40 / 255, 40 / 255)
SRCFILL = (225 / 255, 235 / 255, 252 / 255)
TGTFILL = (238 / 255, 238 / 255, 238 / 255)
GREEN = (0.10, 0.50, 0.30)
GREENFILL = (230 / 255, 245 / 255, 235 / 255)
GREY = (0.38, 0.38, 0.38)
DARK = (0.15, 0.15, 0.15)

FIGW, FIGH, XL, YL = 3.5, 3.54, 47, 47.5
fig, ax = plt.subplots(figsize=(FIGW, FIGH))
ax.set_xlim(0, XL); ax.set_ylim(0, YL)
ax.set_aspect("auto"); ax.axis("off")


def panel(x, y, w, h, fc, ec, title=None, lw=1.0, tfs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.4",
                                fc=fc, ec=ec, lw=lw, zorder=1))
    if title:
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="center",
                fontsize=tfs, weight="bold", color=DARK, zorder=5)


def node(cx, cy, r=0.85, fc="white", ec=GREY, lw=0.9, z=4):
    ax.add_patch(Circle((cx, cy), r, fc=fc, ec=ec, lw=lw, zorder=z))


def graph(cx, cy, s, pos, edges, treated, node_ec):
    P = {k: (cx + s * px, cy + s * py) for k, (px, py) in pos.items()}
    for a, b in edges:
        ax.plot([P[a][0], P[b][0]], [P[a][1], P[b][1]],
                color=(0.62, 0.62, 0.62), lw=0.8, zorder=2)
    for k, (x, y) in P.items():
        node(x, y, r=0.85, fc=BLUE if k in treated else "white",
             ec=BLUE if k in treated else node_ec, lw=0.9)


def arrow(p, q, color=GREY, lw=1.3, z=3, style="-|>", shrinkA=0, shrinkB=0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10,
                                 color=color, lw=lw, shrinkA=shrinkA, shrinkB=shrinkB, zorder=z))


# ============ row 1: the two input graphs, joined by a plus ============
panel(0.7, 34.5, 21.5, 12, SRCFILL, BLUE, title="Interventional $\\Pi$")
pos1 = {0: (-1.6, 0.4), 1: (-0.4, 1.0), 2: (0.9, 0.6), 3: (1.7, -0.3),
        4: (0.3, -0.4), 5: (-1.0, -0.95), 6: (1.0, -1.15)}
edges1 = [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5), (0, 5), (3, 6), (4, 6), (1, 4)]
graph(11.45, 39.2, 2.2, pos1, edges1, {1, 4, 6}, GREY)

ax.text(23.5, 40.5, "$+$", ha="center", va="center", fontsize=11, color=DARK)

panel(24.8, 34.5, 21.5, 12, TGTFILL, GREY, title="Observational $\\Pi^{*}$")
pos2 = {0: (-1.7, -0.2), 1: (-0.6, 0.85), 2: (0.6, 1.1), 3: (1.6, 0.4),
        4: (0.4, -0.2), 5: (-0.6, -1.0), 6: (1.4, -0.95)}
edges2 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 2), (4, 5), (0, 5), (4, 6), (3, 6)]
graph(35.55, 39.2, 2.2, pos2, edges2, set(), GREY)

# ============ row 2: outcome model | weights ============
panel(0.7, 17, 21.5, 12, "white", BLUE, title="Outcome model $\\hat{\\mu}$")
zx, zy = 4.2, 22.3
node(zx, zy, r=0.6, fc="white", ec=DARK, lw=1.0)
ax.text(zx, zy - 1.8, "$\\mathbf{z}_i$", ha="center", fontsize=5.8, color=DARK)
for i, (hy, lab) in enumerate([(24.6, "$h^{1}$"), (20.2, "$h^{0}$")]):
    ax.add_patch(FancyBboxPatch((7.0, hy - 1.1), 3.4, 2.2,
                                boxstyle="round,pad=0.25,rounding_size=0.5",
                                fc=SRCFILL, ec=BLUE, lw=0.95, zorder=3))
    ax.text(8.7, hy, lab, ha="center", va="center", fontsize=6.4, color=BLUE, zorder=4)
    arrow((zx + 0.7, zy + (0.35 if i == 0 else -0.35)), (6.8, hy), color=BLUE, lw=0.9)
ax.text(8.7, 18.1, "direct heads", ha="center", fontsize=5.2, color=BLUE)
mx, my = 17.6, 22.3
for dx, dy, tr in [(-2.0, 1.7, True), (2.0, 1.7, False), (-2.3, -1.4, False), (2.3, -1.4, True)]:
    arrow((mx + dx, my + dy), (mx + dx * 0.25, my + dy * 0.25), color=RED, lw=0.85)
    node(mx + dx, my + dy, r=0.65, fc=BLUE if tr else "white", ec=BLUE if tr else GREY)
node(mx, my, r=0.85, fc="white", ec=RED, lw=1.1)
ax.text(17.6, 18.1, "spillover GCN", ha="center", fontsize=5.2, color=RED)
ax.text(12.9, 22.3, "$+$", ha="center", va="center", fontsize=9, color=DARK)

panel(24.8, 17, 21.5, 12, "white", GREY, title="Domain & design weights", tfs=6.0)
xs = np.linspace(0, 1, 120)
g1 = np.exp(-0.5 * ((xs - 0.38) / 0.15) ** 2)
g2 = np.exp(-0.5 * ((xs - 0.60) / 0.15) ** 2)
X0, XW, Y0, YH = 26.8, 10.5, 19.4, 4.6
ax.fill_between(X0 + xs * XW, Y0, Y0 + g1 * YH, color=BLUE, alpha=0.30, zorder=2)
ax.fill_between(X0 + xs * XW, Y0, Y0 + g2 * YH, color=(0.45, 0.45, 0.45), alpha=0.35, zorder=2)
ax.plot(X0 + xs * XW, Y0 + g1 * YH, color=BLUE, lw=1.0, zorder=3)
ax.plot(X0 + xs * XW, Y0 + g2 * YH, color=(0.35, 0.35, 0.35), lw=1.0, zorder=3)
ax.plot([X0, X0 + XW], [Y0, Y0], color=GREY, lw=0.7)
ax.text(28.9, 24.0, "$\\Pi$", fontsize=6.2, color=BLUE, ha="center")
ax.text(35.55, 24.0, "$\\Pi^{*}$", fontsize=6.2, color=(0.3, 0.3, 0.3), ha="center")
ax.text(42.9, 21.3, "$\\hat{r}=\\frac{1-\\hat{\\pi}_S}{\\hat{\\pi}_S}$", fontsize=6.4,
        color=RED, ha="center")
ax.text(35.55, 18.0, "neighbour treatment propensity $\\pi_E$", fontsize=5.2, color=GREY, ha="center")

# ============ row 3: cell-wise DR -> effect chips ============
panel(12, 0.6, 15.5, 11, GREENFILL, GREEN, title="Cell-wise DR")
ax.text(19.75, 7.4, "$\\Pi^{*}$ substitution", ha="center", fontsize=5.8, color=BLUE)
ax.text(19.75, 5.9, "$+$", ha="center", fontsize=7.0, color=DARK)
ax.text(19.75, 4.4, "stabilised correction", ha="center", fontsize=5.8, color=RED)

chips = [("$\\widehat{\\tau}^{\\,\\mathrm{dir}}$", BLUE, 9.6),
         ("$\\widehat{\\tau}^{\\,\\mathrm{spill}}$", RED, 5.9),
         ("$\\widehat{\\tau}^{\\,\\mathrm{total}}$", DARK, 2.2)]
for lab, col, cy in chips:
    ax.errorbar([31.8], [cy], yerr=[[1.2], [1.2]], fmt="o", ms=3.8,
                color=col, elinewidth=1.0, capsize=1.9, capthick=1.0, zorder=4)
    ax.text(36.3, cy, lab, ha="center", va="center", fontsize=6.8, color=col)
ax.text(40.2, 14.8, "effects in $\\Pi^{*}$ with CI", ha="center", fontsize=5.2, color=GREY)
for cy in (9.6, 5.9, 2.2):  # fan out from ONE point on the DR right edge
    arrow((28.2, 5.9), (30.4, cy), color=GREEN, lw=1.0, shrinkA=2, shrinkB=3)

# ============ flow arrows (straight, labels offset from every line) ============
arrow((11.45, 34.0), (11.45, 29.6), color=BLUE, lw=1.5, shrinkA=2, shrinkB=3)   # train
ax.text(9.6, 31.8, "train", fontsize=5.4, color=BLUE, ha="center")
arrow((35.55, 34.0), (35.55, 29.6), color=GREY, lw=1.0, shrinkA=2, shrinkB=3)   # inputs -> weights
arrow((11.45, 16.5), (17.2, 12.1), color=BLUE, lw=1.5, shrinkA=2, shrinkB=3)    # predict
ax.text(10.9, 13.6, "predict", fontsize=5.4, color=BLUE, ha="center")
arrow((35.55, 16.5), (23.3, 12.1), color=RED, lw=1.5, shrinkA=2, shrinkB=3)     # reweight
ax.text(29.6, 14.85, "reweight", fontsize=5.4, color=RED, ha="center", va="bottom",
        rotation=19.8, rotation_mode="anchor")

Path("results/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("results/figures/pipeline_flowchart.pdf", bbox_inches="tight")
fig.savefig("results/figures/pipeline_flowchart.png", dpi=200, bbox_inches="tight")
print("written")
