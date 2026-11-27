# -*- coding: utf-8 -*-
r"""
fig4g_agreement.py -- Figure 4g - agreement between the two models

Bland-Altman analysis of the general-model and experimental-model predictions for the same 168 conditions.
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
W_MM, H_MM = S.SIZE_MM["C1"]


def main() -> None:
    S.setup()
    d = pred_cache.get()
    bias = float(d.d.mean())
    sd = float(d.d.std(ddof=1))
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd

    fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM), dpi=S.DPI)
    ax = fig.add_axes([0.2, 0.2, 0.6, 0.6])

    ax.axhline(0, color="#9AAFBE", lw=0.8, zorder=1)
    ax.axhline(bias, color="#08336E", lw=1.1, ls=(0, (5, 2)), zorder=2)
    for v in (lo, hi):
        ax.axhline(v, color="#4E9BCE", lw=0.9, ls=(0, (2, 2)), zorder=2)

    ax.scatter(d.p_small, d.d, s=6.5, color="#2A7FBE", alpha=0.75,
               edgecolor="none", zorder=3)

    ax.set_xlim(0, 60)
    ax.set_ylim(min(lo, d.d.min()) - 3, max(hi, d.d.max()) + 3)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("Small-model prediction, GPR grouped CV (°C)", fontsize=5.4, labelpad=3.0)
    ax.set_ylabel("Big − Small (°C)", fontsize=5.4, labelpad=3.0)
    ax.tick_params(axis="both", which="major", labelsize=5.2,
                   length=2.0, width=0.6, pad=1.8)
    ax.grid(color=S.FRAME, linewidth=0.5, alpha=0.40)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(S.INK)
        sp.set_linewidth(0.8)

    # 右侧贴着线写数值，比图例省地方；垫一层白底，免得字压在虚线上看不清
    xr = 59.0
    txt_kw = dict(va="bottom", ha="right", fontsize=4.6, zorder=5,
                  bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.0))
    ax.text(xr, bias, f"bias {bias:+.1f}".replace("-", "\u2212"),
            color="#08336E", **txt_kw)
    ax.text(xr, hi, f"+1.96σ {hi:+.1f}".replace("-", "\u2212"),
            color="#4E9BCE", **txt_kw)
    ax.text(xr, lo, f"\u22121.96σ {lo:+.1f}".replace("-", "\u2212"),
            color="#4E9BCE", va="top", ha="right", fontsize=4.6, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.0))

    ax.text(0.035, 0.965, f"n = {len(d)}  ·  mean |Δ| = {d.d.abs().mean():.1f} °C",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=5.0, color=S.INK_LIGHT, zorder=5)

    def place(m: dict) -> None:
        ax.set_position([m["left"] / W_MM, m["bottom"] / H_MM,
                         (W_MM - m["left"] - m["right"]) / W_MM,
                         (H_MM - m["bottom"] - m["top"]) / H_MM])

    S.auto_margins(fig, place)

    tw, th = S.save_fixed(
        fig, OUT / "C1_Model_agreement.png", W_MM, H_MM,
        editable_svg=OUT / "C1_Model_agreement_editable.svg",
        outline_svg=OUT / "C1_Model_agreement_outline.svg",
    )
    plt.close(fig)

    print(f"C1  {tw} x {th} px  =  {tw / 600 * 25.4:.2f} x {th / 600 * 25.4:.2f} mm @600dpi")
    print(f"    bias {bias:+.2f} °C   sd {sd:.2f}   LoA {lo:+.1f} ~ {hi:+.1f} °C")
    print(f"    mean|Δ| {d.d.abs().mean():.1f}   最大|Δ| {d.d.abs().max():.1f}   "
          f"超出 LoA 的点 {int((d.d < lo).sum() + (d.d > hi).sum())}")


if __name__ == "__main__":
    main()
