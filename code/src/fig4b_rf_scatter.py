# -*- coding: utf-8 -*-
r"""
fig4b_rf_scatter.py -- Figure 4b - random forest predicted versus measured

Batch-grouped five-fold out-of-fold predictions of the random-forest model.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S

warnings.filterwarnings("ignore")

OUT = ROOT / "out" / "figures"
DATA = ROOT / "data"
if not (DATA / "experimental_training_set_168.csv").exists():
    raise SystemExit(
        "Required input not found: data/experimental_training_set_168.csv")

W_MM, H_MM = S.SIZE_MM["B6"]
LIM = (0, 60)
TICKS = [0, 20, 40, 60]
COLOR = "#0F5FA8"          # B1 里 RF 用的那一档蓝


def main() -> None:
    S.setup()
    d = pd.read_csv(DATA / "experimental_training_set_168.csv", encoding="utf-8-sig")
    X = np.column_stack([np.log10(d.metal_ligand_ratio), np.log10(d.total_concentration_mM),
                         np.log10(d.power_density), np.log10(d.time_min),
                         d.ph, d.ambient_temp])
    y, g = d.deltaT_C.values, d.batch_id.values

    rf = RandomForestRegressor(n_estimators=500, max_depth=8, random_state=42, n_jobs=4)
    p = cross_val_predict(rf, X, y, cv=GroupKFold(5), groups=g, n_jobs=1)
    r2 = r2_score(y, p)

    fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM), dpi=S.DPI)
    ax = fig.add_axes([0.2, 0.2, 0.6, 0.6])

    ax.plot(LIM, LIM, ls=(0, (4, 3)), color="#9AAFBE", lw=0.8, zorder=1)
    ax.scatter(y, p, s=6, color=COLOR, alpha=0.80, edgecolor="none", zorder=3)

    ax.set_xlim(*LIM)
    ax.set_ylim(*LIM)
    ax.set_xticks(TICKS)
    ax.set_yticks(TICKS)
    ax.tick_params(axis="both", which="major", labelsize=5.2,
                   length=2.0, width=0.6, pad=1.8)
    ax.set_xlabel("Measured ΔT (°C)", fontsize=5.4, labelpad=3.0)
    ax.set_ylabel("Predicted ΔT (°C)", fontsize=5.4, labelpad=3.0)
    ax.grid(color=S.FRAME, linewidth=0.5, alpha=0.40)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(S.INK)
        sp.set_linewidth(0.8)

    ax.text(0.045, 0.965, "RF", transform=ax.transAxes, ha="left", va="top",
            fontsize=6.2, color=S.INK, zorder=5)
    ax.text(0.045, 0.880, f"R² = {r2:.3f}", transform=ax.transAxes, ha="left",
            va="top", fontsize=5.2, color=S.INK_LIGHT, zorder=5)
    ax.text(0.045, 0.800, f"grouped CV, n = {len(y)}", transform=ax.transAxes,
            ha="left", va="top", fontsize=5.0, color=S.INK_LIGHT, zorder=5)

    def place(m: dict) -> None:
        ax.set_position([m["left"] / W_MM, m["bottom"] / H_MM,
                         (W_MM - m["left"] - m["right"]) / W_MM,
                         (H_MM - m["bottom"] - m["top"]) / H_MM])

    S.auto_margins(fig, place)

    tw, th = S.save_fixed(
        fig, OUT / "B6_RF_grouped_CV.png", W_MM, H_MM,
        editable_svg=OUT / "B6_RF_grouped_CV_editable.svg",
        outline_svg=OUT / "B6_RF_grouped_CV_outline.svg",
    )
    plt.close(fig)

    print(f"B6  {tw} x {th} px  =  {tw / 600 * 25.4:.2f} x {th / 600 * 25.4:.2f} mm @600dpi")
    print(f"    GroupKFold(5)  R² = {r2:.4f}   n = {len(y)}  {d.batch_id.nunique()} 批")
    print(f"    实测 {y.min():.1f}~{y.max():.1f}   预测 {p.min():.1f}~{p.max():.1f}")


if __name__ == "__main__":
    main()
