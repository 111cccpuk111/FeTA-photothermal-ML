# -*- coding: utf-8 -*-
r"""
fig4f_ratio_curves.py -- Figure 4f - ratio response curves

Predicted temperature rise versus Fe/TA ratio at three concentrations with the 90% confidence band and the optimum marked.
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
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S

warnings.filterwarnings("ignore")

OUT = ROOT / "out" / "figures"
DATA = ROOT / "data"
if not (DATA / "experimental_training_set_168.csv").exists():
    raise SystemExit(
        "Required input not found: data/experimental_training_set_168.csv")

W_MM, H_MM = S.SIZE_MM["B3"]
Z90 = 1.6448536269514722

P_REF, T_REF, PH_REF, TAMB = 2.0, 10.0, 7.0, 25.0
CURVES = [(0.5, "#75B6D9"), (8.0, "#2A7FBE"), (43.4, "#08336E")]   # 浓度越高越深，最优（43.4 mM）最醒目


def main() -> None:
    S.setup()
    d = pd.read_csv(DATA / "experimental_training_set_168.csv", encoding="utf-8-sig")
    X = np.column_stack([np.log10(d.metal_ligand_ratio), np.log10(d.total_concentration_mM),
                         np.log10(d.power_density), np.log10(d.time_min),
                         d.ph, d.ambient_temp])
    y = d.deltaT_C.values

    gpr = Pipeline([("sc", StandardScaler()),
                    ("m", GaussianProcessRegressor(
                        kernel=ConstantKernel(1.0) * Matern([1.0] * 6, nu=2.5) + WhiteKernel(0.01),
                        normalize_y=True, n_restarts_optimizer=3, random_state=42))]).fit(X, y)

    grid = np.logspace(np.log10(d.metal_ligand_ratio.min()),
                       np.log10(d.metal_ligand_ratio.max()), 300)

    # 43.4 mM 曲线上的峰值：正文的最优配比就落在这里
    Xg43 = np.column_stack([np.log10(grid), np.full(grid.size, np.log10(43.4)),
                            np.full(grid.size, np.log10(P_REF)),
                            np.full(grid.size, np.log10(T_REF)),
                            np.full(grid.size, PH_REF), np.full(grid.size, TAMB)])
    mu43 = gpr.predict(Xg43)
    k = int(np.argmax(mu43))
    pk_x, pk_y = float(grid[k]), float(mu43[k])

    fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM), dpi=S.DPI)
    ax = fig.add_axes([0.15, 0.15, 0.7, 0.7])

    for conc, col in CURVES:
        Xg = np.column_stack([np.log10(grid), np.full(grid.size, np.log10(conc)),
                              np.full(grid.size, np.log10(P_REF)),
                              np.full(grid.size, np.log10(T_REF)),
                              np.full(grid.size, PH_REF), np.full(grid.size, TAMB)])
        mu, sd = gpr.predict(Xg, return_std=True)
        ax.fill_between(grid, mu - Z90 * sd, mu + Z90 * sd, color=col, alpha=0.15,
                        lw=0, zorder=2)
        ax.plot(grid, mu, color=col, lw=1.6, label=f"{conc:g} mM", zorder=3)

    # 最优点：43.4 mM 曲线的峰顶，星标 + 配比数值
    ax.plot(pk_x, pk_y, "*", ms=7.5, mfc="#08336E", mec="white", mew=0.7, zorder=6)
    ax.annotate(f"{pk_x:.2f}", xy=(pk_x, pk_y), xytext=(9, 1.5),
                textcoords="offset points", ha="left", va="center",
                fontsize=5.0, color="#08336E", zorder=6)

    ax.set_xscale("log")
    ax.set_xlim(grid.min(), grid.max())
    ax.set_ylim(0, 60)
    ax.set_xlabel("Fe/TA ratio", fontsize=5.6, labelpad=3.0)
    ax.set_ylabel("Predicted ΔT (°C)", fontsize=5.6, labelpad=3.0)
    ax.tick_params(axis="both", which="major", labelsize=5.0,
                   length=2.0, width=0.6, pad=1.8)
    ax.tick_params(axis="x", top=False)
    ax.grid(color=S.FRAME, linewidth=0.5, alpha=0.40)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(S.INK)
        sp.set_linewidth(0.8)

    leg = ax.legend(loc="upper right", fontsize=5.0, handlelength=1.6,
                    handletextpad=0.5, labelspacing=0.45, borderaxespad=0.6,
                    title="Total conc.", title_fontsize=4.6)
    leg.get_title().set_color(S.INK_LIGHT)

    ax.text(0.025, 0.965, "P = 2 W/cm²  ·  10 min  ·  pH 7  ·  25 °C",
            transform=ax.transAxes, ha="left", va="top", fontsize=4.4,
            color=S.INK_LIGHT, style="italic", zorder=5)

    def place(m: dict) -> None:
        ax.set_position([m["left"] / W_MM, m["bottom"] / H_MM,
                         (W_MM - m["left"] - m["right"]) / W_MM,
                         (H_MM - m["bottom"] - m["top"]) / H_MM])

    S.auto_margins(fig, place)

    tw, th = S.save_fixed(
        fig, OUT / "B3_Ratio_response_curves.png", W_MM, H_MM,
        editable_svg=OUT / "B3_Ratio_response_curves_editable.svg",
        outline_svg=OUT / "B3_Ratio_response_curves_outline.svg",
    )
    plt.close(fig)

    print(f"B3  {tw} x {th} px  =  {tw / 600 * 25.4:.2f} x {th / 600 * 25.4:.2f} mm @600dpi")
    print(f"    43.4 mM 曲线峰值：配比 {pk_x:.2f}，ΔT {pk_y:.1f} °C（正文 2.12 / 47.6）")
    print(f"    配比扫描范围 {grid.min():.4g} ~ {grid.max():.0f}")


if __name__ == "__main__":
    main()
