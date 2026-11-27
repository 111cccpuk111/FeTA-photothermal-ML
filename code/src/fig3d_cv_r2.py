# -*- coding: utf-8 -*-
r"""
fig3d_cv_r2.py -- Figure 3d - five-fold cross-validated R2

Cross-validated R2 of the six general-model regressors on the literature set.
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
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S

OUT = ROOT / "out" / "figures"
SRC = DATA / "model_metrics.csv"

NAME = {"XGBoost": "XGB", "CatBoost": "Cat", "RandomForest": "RF",
        "ExtraTrees": "ET", "GPR": "GPR", "Ridge": "Ridge"}

BAR_COLORS = ["#08336E", "#0F5FA8", "#2A7FBE", "#4E9BCE", "#75B6D9"]
W_MM, H_MM = S.SIZE_MM["A2c"]
YMAX = 0.72


def main() -> None:
    S.setup()
    df = pd.read_csv(SRC, encoding="utf-8-sig").sort_values("cv_R2", ascending=False)
    names = [NAME[m] for m in df["model"]]
    vals = df["cv_R2"].to_numpy()

    fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM), dpi=S.DPI)
    ax = fig.add_axes([0.15, 0.15, 0.7, 0.7])

    pos = np.arange(len(vals))
    posv = vals >= 0
    colors = [BAR_COLORS[i] if i < len(BAR_COLORS) else BAR_COLORS[-1]
              for i in range(int(posv.sum()))]

    ax.bar(pos[posv], vals[posv], width=0.60, color=colors,
           edgecolor="none", zorder=3)
    for x, v in zip(pos[posv], vals[posv]):
        ax.annotate(f"{v:.3f}", xy=(x, v), xytext=(0, 1.6), textcoords="offset points",
                    ha="center", va="bottom", fontsize=5.4, color=S.INK, zorder=4)

    neg = ~posv
    if neg.any():
        x = int(pos[neg][0])
        ax.annotate("", xy=(x, 0.002), xytext=(x, 0.044),
                    arrowprops=dict(arrowstyle="-|>", color=S.INK_LIGHT, lw=0.8,
                                    shrinkA=0, shrinkB=0, mutation_scale=5),
                    zorder=4)
        ax.text(x, 0.049, f"{vals[neg][0]:.3f}".replace("-", "\u2212"),
                ha="center", va="bottom", fontsize=5.0, color=S.INK_LIGHT, zorder=4)
        ax.text(x, 0.079, "off-scale", ha="center", va="bottom",
                fontsize=4.6, color=S.INK_LIGHT, style="italic", zorder=4)

    ax.set_xticks(pos)
    ax.set_xticklabels(names, fontsize=5.6)
    ax.set_xlim(-0.62, len(vals) - 0.38)
    ax.set_ylim(0, YMAX)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_yticklabels(["0", "0.2", "0.4", "0.6"], fontsize=5.2)
    ax.set_ylabel("5-fold CV R²", fontsize=5.8, labelpad=3.0)
    ax.tick_params(axis="x", top=False, length=0, pad=3.0)
    ax.tick_params(axis="y", right=False, length=2.0, width=0.6, pad=1.8)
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
        fig, OUT / "A2c_Six_model_own_R2.png", W_MM, H_MM,
        editable_svg=OUT / "A2c_Six_model_own_R2_editable.svg",
        outline_svg=OUT / "A2c_Six_model_own_R2_outline.svg",
    )
    plt.close(fig)

    print(f"A2c  {tw} x {th} px  =  {tw / 600 * 25.4:.2f} x {th / 600 * 25.4:.2f} mm @600dpi")
    for n_, v_ in zip(names, vals):
        print(f"     {n_:>5s}  {v_:+.3f}")
    for p in sorted(OUT.glob("A2c_*")):
        print(f"    -> {p.name}  {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
