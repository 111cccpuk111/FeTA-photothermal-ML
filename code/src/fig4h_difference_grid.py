# -*- coding: utf-8 -*-
r"""
fig4h_difference_grid.py -- Figure 4h - signed difference across the parameter plane

Mean signed difference between the two models on a ratio - concentration grid.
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
W_MM, H_MM = S.SIZE_MM["C2B"]

RB = [0.001, 0.01, 0.1, 1, 10, 100, 400]
CB = [0.01, 0.1, 1, 10, 100, 800]
VMIN = -14.0


def main() -> None:
    S.setup()
    d = pred_cache.get()

    ri = np.digitize(d.ratio.to_numpy(), RB) - 1
    ci = np.digitize(d.conc.to_numpy(), CB) - 1
    grid = np.full((len(CB) - 1, len(RB) - 1), np.nan)
    cnt = np.zeros_like(grid)
    dv = d.d.to_numpy()
    for i in range(len(CB) - 1):
        for j in range(len(RB) - 1):
            m = (ci == i) & (ri == j)
            if m.sum() >= 3:
                grid[i, j] = dv[m].mean()
                cnt[i, j] = m.sum()

    fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM), dpi=S.DPI)
    ax = fig.add_axes([0.15, 0.15, 0.7, 0.7])
    # 空网格（n<3）单独给浅灰；savefig(transparent=True) 会把 axes 底色抹掉，所以走 cmp.set_bad
    cax = fig.add_axes([0.85, 0.15, 0.03, 0.7])

    from matplotlib.colors import Normalize
    norm = Normalize(vmin=VMIN, vmax=-VMIN)
    cmap_c = S.cmap_div_strong()
    cmap_c.set_bad("#EDF1F4")   # 样本数 <3 的格子
    im = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap_c, norm=norm,
                   aspect="auto", origin="lower")

    ax.set_xticks(range(len(RB) - 1))
    ax.set_xticklabels([f"{RB[j]:g}–{RB[j+1]:g}" for j in range(len(RB) - 1)],
                       rotation=30, ha="right", rotation_mode="anchor", fontsize=4.6)
    ax.set_yticks(range(len(CB) - 1))
    ax.set_yticklabels([f"{CB[i]:g}–{CB[i+1]:g}" for i in range(len(CB) - 1)],
                       fontsize=4.8)
    ax.set_xlabel("Fe/TA ratio", fontsize=5.6, labelpad=3.0)
    ax.set_ylabel("Total conc. (mM)", fontsize=5.6, labelpad=3.0)
    ax.tick_params(axis="both", which="major", length=0, pad=2.0)

    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if cnt[i, j] > 0:
                ax.text(j, i, (f"{grid[i, j]:+.1f}".replace("-", "\u2212") + f"\n({int(cnt[i, j])})"),
                        ha="center", va="center", fontsize=4.4,
                        color="white" if abs(grid[i, j]) > 7.0 else S.INK)

    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(S.INK)
        sp.set_linewidth(0.8)

    cb = fig.colorbar(im, cax=cax, ticks=[-14, -7, 0, 7, 14])
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(
        lambda v, _: f"{v:g}".replace("-", "\u2212")))
    cb.ax.tick_params(labelsize=4.8, length=1.8, width=0.6, pad=1.2)
    cb.set_label("Big − Small (°C)", fontsize=5.2, labelpad=3.0)
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor(S.FRAME)

    def place(m: dict) -> None:
        right = max(m["right"], 11.0)
        x0, y0 = m["left"], m["bottom"]
        w = max(1.0, W_MM - x0 - right)
        h = max(1.0, H_MM - y0 - m["top"])
        ax.set_position([x0 / W_MM, y0 / H_MM, w / W_MM, h / H_MM])
        cax.set_position([(x0 + w + 1.6) / W_MM, y0 / H_MM, 2.0 / W_MM, h / H_MM])

    S.auto_margins(fig, place, iters=12)

    tw, th = S.save_fixed(
        fig, OUT / "C2B_Difference_heatmap.png", W_MM, H_MM,
        editable_svg=OUT / "C2B_Difference_heatmap_editable.svg",
        outline_svg=OUT / "C2B_Difference_heatmap_outline.svg",
    )
    plt.close(fig)

    print(f"C2B {tw} x {th} px  =  {tw / 600 * 25.4:.2f} x {th / 600 * 25.4:.2f} mm @600dpi")
    filled = int(np.isfinite(grid).sum())
    print(f"    有效格 {filled} / {grid.size}   取值 {np.nanmin(grid):+.1f} ~ {np.nanmax(grid):+.1f} °C")
    for i in range(grid.shape[0]):
        row = "  ".join(f"{grid[i, j]:+5.1f}({int(cnt[i, j])})" if cnt[i, j] > 0 else "    —    "
                        for j in range(grid.shape[1]))
        print(f"    conc {CB[i]:>5g}–{CB[i+1]:<5g} | {row}")


if __name__ == "__main__":
    main()
