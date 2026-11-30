"""Regenerate the documentation figures.

Monochrome by design: the docs use no accent colour, so every line here comes
from the same four-value grayscale ramp.

    python docs/_figures/make_figures.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from imbalanced_spdf import SVRTree

INK = "#111111"
MID = "#5c5c5c"
PALE = "#a3a3a3"
STATIC = os.path.join(os.path.dirname(__file__), "..", "_static")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "DejaVu Sans"],
    "font.size": 9,
    "axes.edgecolor": PALE,
    "axes.linewidth": 0.8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MID,
    "ytick.color": MID,
    "svg.fonttype": "none",
})


def make_data(n=1400, seed=0):
    """Two minority blobs plus a scatter of isolated minority points.

    The isolated points are the whole story: they are perfectly separable, so an
    unpenalized tree carves them out, and each one costs a lot of surface for
    almost no volume.
    """
    rng = np.random.RandomState(seed)
    X = rng.rand(n, 2)
    y = np.zeros(n, dtype=int)

    for cx, cy, r in ((0.28, 0.70, 0.17), (0.72, 0.33, 0.13)):
        inside = np.hypot(X[:, 0] - cx, X[:, 1] - cy) <= r
        y[inside & (rng.rand(n) < 0.92)] = 1

    # isolated singletons in the majority sea
    far = (y == 0) & (rng.rand(n) < 0.018)
    y[far] = 1
    return X, y


def region(model, grid=260):
    g = np.linspace(0, 1, grid)
    xx, yy = np.meshgrid(g, g)
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    return xx, yy, np.asarray(model.predict(pts)).reshape(xx.shape)


def shape_penalty_figure():
    X, y = make_data()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.7))

    ## alpha = 0.008 is the working regime: it clears the slivers and keeps
    ## both true components. By ~0.012 the two merge into one box and
    ## agreement with the truth collapses, so this is the honest illustration
    ## of the penalty doing its job, not its best-looking number.
    for ax, pen in zip(axes, (0.0, 0.008)):
        m = SVRTree(pen=pen, weight=6, max_leaf_nodes=28,
                    random_state=0).fit(X, y)
        xx, yy, zz = region(m)

        ax.contourf(xx, yy, zz, levels=[0.5, 1.5], colors=["#e8e8e8"])
        ax.contour(xx, yy, zz, levels=[0.5], colors=[INK], linewidths=1.4)

        for cx, cy, r in ((0.28, 0.70, 0.17), (0.72, 0.33, 0.13)):
            ax.add_patch(plt.Circle((cx, cy), r, fill=False, ls=(0, (4, 3)),
                                    ec=PALE, lw=1.1))

        ax.plot(X[y == 0, 0], X[y == 0, 1], ".", ms=1.6, color=PALE, zorder=3,
                rasterized=True)
        ax.plot(X[y == 1, 0], X[y == 1, 1], ".", ms=3.4, color=MID, zorder=4,
                rasterized=True)

        sv = m.tree_.sv_ratio_
        ax.set_title(rf"$\alpha$ = {pen:g}      S/V = {sv:.1f}",
                     fontsize=9.5, color=INK, pad=9)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        for s in ax.spines.values():
            s.set_edgecolor(PALE)

    fig.legend(handles=[
        Line2D([], [], color=INK, lw=1.4, label="predicted minority region"),
        Line2D([], [], color=PALE, lw=1.1, ls=(0, (4, 3)), label="true component"),
        Line2D([], [], color=MID, lw=0, marker=".", ms=6, label="minority sample"),
    ], loc="lower center", ncol=3, frameon=False, fontsize=8.5,
        bbox_to_anchor=(0.5, -0.03))

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = os.path.join(STATIC, "shape-penalty.svg")
    fig.savefig(out, format="svg", transparent=True, bbox_inches="tight",
                dpi=200)
    plt.close(fig)
    print("wrote", os.path.relpath(out), f"({os.path.getsize(out)/1024:.0f} KB)")


if __name__ == "__main__":
    os.makedirs(STATIC, exist_ok=True)
    shape_penalty_figure()
