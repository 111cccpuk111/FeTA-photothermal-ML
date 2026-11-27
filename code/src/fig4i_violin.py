# -*- coding: utf-8 -*-
r"""
fig4i_violin.py -- Figure 4i - difference distribution by concentration

Distribution of the two-model difference in five concentration bins.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S
import pred_cache

OUT = ROOT / "out" / "figures"
W_MM, H_MM = S.SIZE_MM["C2"]

BINS = [(0, 1), (1, 5), (5, 20), (20, 100), (100, 1000)]
LABELS = ["<1", "1–5", "5–20", "20–100", ">100"]


def main() -> None:
    S.setup()
    d = pred_cache.get()

    groups, labels, stats = [], [], []
    for (lo, hi), lab in zip(BINS, LABELS):
        m = (d.conc >= lo) & (d.conc < hi)
        if m.sum() >= 3:
            groups.append(d.d[m].to_numpy())
            labels.append(f"{lab}\n(n = {int(m.sum())})")
            stats.append((lab, int(m.sum()), float(d.d[m].mean()),
                          float(np.median(d.d[m]))))

    fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM), dpi=S.DPI)
    ax = fig.add_axes([0.2, 0.2, 0.6, 0.6])

    pos = np.arange(len(groups))
    parts = ax.violinplot(groups, positions=pos, widths=0.78, showextrema=False,
                          showmedians=False, bw_method="scott")
    for body in parts["bodies"]:
        body.set_facecolor("#C6DBE8")
        body.set_edgecolor("#4E9BCE")
        body.set_linewidth(0.8)
        body.set_alpha(0.85)

    # 原始点铺底：哪一组点少，直接看得出来
    rng = np.random.default_rng(0)
    for i, g in enumerate(groups):
        ax.scatter(i + rng.uniform(-0.17, 0.17, g.size), g, s=2.2, color="#0F5FA8",
                   alpha=0.45, edgecolor="none", zorder=3)

    # 四分位 + 中位数
    for i, g in enumerate(groups):
        q1, med, q3 = np.percentile(g, [25, 50, 75])
        ax.vlines(i, q1, q3, color="#08336E", lw=1.5, zorder=4)
        ax.plot([i], [med], marker="o", ms=2.8, mfc="white", mec="#08336E",
                mew=0.8, zorder=5)

    lim = float(np.nanmax(np.abs(np.concatenate(groups)))) * 1.18
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color="#9AAFBE", lw=0.9, zorder=1)

    ax.set_xticks(pos)
    ax.set_xticklabels(labels, fontsize=5.0)
    ax.set_xlim(-0.65, len(groups) - 0.35)
    ax.set_xlabel("Total conc. (mM)", fontsize=5.6, labelpad=3.0)
    ax.set_ylabel("Big − Small (°C)", fontsize=5.6, labelpad=3.0)
    ax.tick_params(axis="x", top=False, length=0, pad=3.0)
    ax.tick_params(axis="y", right=False, length=2.0, width=0.6, pad=1.8, labelsize=5.0)
    ax.grid(axis="y", color=S.FRAME, linewidth=0.55, alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(S.INK)
        sp.set_linewidth(0.8)

    def place(m: dict) -> None:
        ax.set_position([m["left"] / W_MM, m["bottom"] / H_MM,
                         (W_MM - m["left"] - m["right"]) / W_MM,
                         (H_MM - m["bottom"] - m["top"]) / H_MM])

    S.auto_margins(fig, place)

    tw, th = S.save_fixed(
        fig, OUT / "C2_Model_difference.png", W_MM, H_MM,
        editable_svg=OUT / "C2_Model_difference_editable.svg",
        outline_svg=OUT / "C2_Model_difference_outline.svg",
    )
    plt.close(fig)

    print(f"C2  {tw} x {th} px  =  {tw / 600 * 25.4:.2f} x {th / 600 * 25.4:.2f} mm @600dpi")
    for lab, n, mean, med in stats:
        print(f"    {lab:>8s}  n={n:2d}  平均 {mean:+5.1f} °C  中位 {med:+5.1f} °C")


if __name__ == "__main__":
    main()
