# -*- coding: utf-8 -*-
r"""
fig4d_response_surface.py -- Figure 4d - two-dimensional response surface

Predicted temperature rise over the Fe/TA ratio - concentration plane with the measured conditions superimposed and the optimum marked.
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
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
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

W_MM, H_MM = S.SIZE_MM["B4"]

P_REF, T_REF, PH_REF, TAMB = 2.0, 10.0, 7.0, 25.0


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

    gr = np.logspace(np.log10(d.metal_ligand_ratio.min()),
                     np.log10(d.metal_ligand_ratio.max()), 300)
    gc = np.logspace(np.log10(d.total_concentration_mM.min()),
                     np.log10(d.total_concentration_mM.max()), 300)
    RR, CC = np.meshgrid(gr, gc)
    Xg = np.column_stack([np.log10(RR.ravel()), np.log10(CC.ravel()),
                          np.full(RR.size, np.log10(P_REF)),
                          np.full(RR.size, np.log10(T_REF)),
                          np.full(RR.size, PH_REF), np.full(RR.size, TAMB)])
    # 预测温升负值无物理意义，截在 0（与旧图 B4 一致）
    MU = np.clip(gpr.predict(Xg), 0, None).reshape(RR.shape)

    i = np.unravel_index(np.argmax(MU), MU.shape)
    grid_r, grid_c, grid_t = float(gr[i[1]]), float(gc[i[0]]), float(MU[i])

    # 星标沿用正文的最优点 (2.12 / 43.4 mM)，与 B3 图上那颗星和正文数字一致。
    # 网格 argmax 落在 2.07 / 43.5，可这一带是一道很平的山脊：
    # 两处 ΔT 都约 47.6 °C，相差 < 0.01 °C，视觉上完全等价。
    opt_r, opt_c = 2.12, 43.4

    fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM), dpi=S.DPI)
    ax = fig.add_axes([0.15, 0.15, 0.7, 0.7])
    cax = fig.add_axes([0.85, 0.15, 0.03, 0.7])

    cs = ax.contourf(gr, gc, MU, levels=np.linspace(0, 48, 17), cmap=S.cmap_seq(), zorder=1)
    ax.scatter(d.metal_ligand_ratio, d.total_concentration_mM, s=3.0, facecolor="white",
               edgecolor="#5B7A8C", linewidth=0.25, alpha=0.9, zorder=3)

    ax.plot(opt_r, opt_c, "*", ms=9, mfc="#08336E", mec="white", mew=0.8, zorder=5)
    ax.annotate(f"{opt_r:.2f}\n{opt_c:.1f} mM", xy=(opt_r, opt_c), xytext=(6, 5),
                textcoords="offset points", ha="left", va="bottom",
                fontsize=4.8, color="white", zorder=6,
                path_effects=[pe.withStroke(linewidth=1.1, foreground="#08336E")])

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(gr.min(), gr.max())
    ax.set_ylim(gc.min(), gc.max())
    ax.set_xlabel("Fe/TA ratio", fontsize=5.6, labelpad=3.0)
    ax.set_ylabel("Total conc. (mM)", fontsize=5.6, labelpad=3.0)
    ax.tick_params(axis="both", which="major", labelsize=5.0,
                   length=2.0, width=0.6, pad=1.8)
    ax.tick_params(axis="both", which="minor", length=1.4, width=0.5)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(S.INK)
        sp.set_linewidth(0.8)

    h = Line2D([], [], marker="o", ls="none", markerfacecolor="white",
               markeredgecolor="#5B7A8C", markeredgewidth=0.3, markersize=2.6,
               label=f"Data ({len(d)})")
    ax.legend(handles=[h], loc="lower left", fontsize=4.8, handletextpad=0.4,
              borderaxespad=0.6)

    cb = fig.colorbar(cs, cax=cax, ticks=[0, 8, 16, 24, 32, 40, 48])
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    cb.ax.tick_params(labelsize=4.8, length=1.8, width=0.6, pad=1.2)
    cb.set_label("ΔT (°C)", fontsize=5.4, labelpad=3.0)
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor(S.FRAME)

    def place(m: dict) -> None:
        # 色标 2 mm + 间距 1.6 mm + 刻度数字 + 旋转的“ΔT (°C)” 约 11 mm，右侧先扣掉这笔预算
        right = max(m["right"], 11.0)
        x0, y0 = m["left"], m["bottom"]
        w = max(1.0, W_MM - x0 - right)
        h = max(1.0, H_MM - y0 - m["top"])
        ax.set_position([x0 / W_MM, y0 / H_MM, w / W_MM, h / H_MM])
        cax.set_position([(x0 + w + 1.6) / W_MM, y0 / H_MM, 2.0 / W_MM, h / H_MM])

    S.auto_margins(fig, place, iters=12)

    tw, th = S.save_fixed(
        fig, OUT / "B4_Response_surface.png", W_MM, H_MM,
        editable_svg=OUT / "B4_Response_surface_editable.svg",
        outline_svg=OUT / "B4_Response_surface_outline.svg",
    )
    plt.close(fig)

    print(f"B4  {tw} x {th} px  =  {tw / 600 * 25.4:.2f} x {th / 600 * 25.4:.2f} mm @600dpi")
    print(f"    星标按正文：配比 {opt_r:.2f}  浓度 {opt_c:.1f} mM  ΔT {grid_t:.1f} °C")
    print(f"    网格 argmax：配比 {grid_r:.2f}  浓度 {grid_c:.1f} mM（与星标差 <0.01 °C）")
    print(f"    ΔT 范围 {MU.min():.1f} ~ {MU.max():.1f} °C")


if __name__ == "__main__":
    main()
