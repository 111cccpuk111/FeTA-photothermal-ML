# -*- coding: utf-8 -*-
r"""
figs6_optimal_consistency.py -- Figure S6 - optimal ratio across five models

Ratio response curves of the five candidate models with their individual maxima marked, showing that the optimum is not an artefact of the Gaussian process.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data"
if not (DATA / "experimental_training_set_168.csv").exists():
    raise SystemExit(
        "Required input not found: data/experimental_training_set_168.csv")

SRC = DATA / "experimental_training_set_168.csv"
W_MM, H_MM = 1545 / 600 * 25.4, 1150 / 600 * 25.4


def feats(d):
    return np.column_stack([np.log10(d.metal_ligand_ratio), np.log10(d.total_concentration_mM),
                            np.log10(d.power_density), np.log10(d.time_min),
                            d.ph, d.ambient_temp])


def frame(ax):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(S.INK)
        sp.set_linewidth(0.8)


def main():
    S.setup()
    loc = pd.read_csv(SRC, encoding="utf-8-sig")
    X, y = feats(loc), loc.deltaT_C.values

    models = {
        "GPR": Pipeline([("s", StandardScaler()),
                         ("m", GaussianProcessRegressor(
                             kernel=ConstantKernel(1.0) * Matern([1.0] * 6, nu=2.5)
                             + WhiteKernel(0.01),
                             normalize_y=True, n_restarts_optimizer=3, random_state=42))]),
        "RF": RandomForestRegressor(n_estimators=500, max_depth=8, random_state=42, n_jobs=4),
        "XGB": xgb.XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=4,
                                subsample=0.9, colsample_bytree=0.9, random_state=42,
                                n_jobs=4, verbosity=0),
        "SVR": Pipeline([("s", StandardScaler()), ("m", SVR(C=100, gamma="scale"))]),
        "Ridge-Q": Pipeline([("s", StandardScaler()),
                             ("p", PolynomialFeatures(2, include_bias=False)),
                             ("m", Ridge(alpha=1.0))]),
    }

    rs = np.logspace(np.log10(0.01), np.log10(100), 240)
    grid = pd.DataFrame({"total_concentration_mM": 43.4, "power_density": 2.0,
                         "time_min": 10.0, "ph": 7.0, "ambient_temp": 25.0},
                        index=range(len(rs)))
    grid["metal_ligand_ratio"] = rs

    cols = [S.cmap_seq()(0.12 + 0.80 * i / 4) for i in range(5)]
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), dpi=S.DPI)
    ax = fig.add_axes([0.15, 0.15, 0.7, 0.7])

    peaks = []
    for (name, m), col in zip(models.items(), cols):
        m.fit(X, y)
        p = m.predict(feats(grid))
        ax.plot(rs, p, color=col, lw=1.4, zorder=4, label=name)
        i = int(np.argmax(p))
        peaks.append((name, float(rs[i]), float(p[i])))
        ax.plot(rs[i], p[i], "o", ms=3.2, color=col, mec="white", mew=0.6, zorder=6)

    ax.axvspan(1.0, 2.63, color="#EAF3FA", zorder=0)
    ax.axvline(2.12, color="#08336E", lw=1.0, ls=(0, (4, 2)), zorder=3)
    ax.text(2.12, 0.02, "2.12 ", transform=ax.get_xaxis_transform(), fontsize=4.6,
            color=S.INK_LIGHT, va="bottom", ha="right")
    ax.set_xscale("log")
    ax.set_xlim(0.01, 100)
    ax.set_ylim(0, 55)
    leg = ax.legend(frameon=False, fontsize=4.6, loc="upper right", handlelength=1.4,
                    borderaxespad=0.5, labelspacing=0.35)
    for t in leg.get_texts():
        t.set_color(S.INK_LIGHT)
    ax.set_xlabel("Fe / TA ratio (mol/mol)", fontsize=5.2, labelpad=2.5)
    ax.set_ylabel("Predicted ΔT (°C)", fontsize=5.2, labelpad=2.5)
    ax.tick_params(axis="both", length=2.0, width=0.6, pad=1.6, labelsize=4.8)
    ax.grid(color=S.FRAME, lw=0.5, alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    frame(ax)

    def place(m_):
        ax.set_position([m_["left"] / W_MM, m_["bottom"] / H_MM,
                         (W_MM - m_["left"] - m_["right"]) / W_MM,
                         (H_MM - m_["bottom"] - m_["top"]) / H_MM])

    S.auto_margins(fig, place)
    tw, th = S.save_fixed(fig, OUT / "Figure_S6_optimal_ratio.png", W_MM, H_MM,
                          editable_svg=OUT / "Figure_S6_optimal_ratio_editable.svg",
                          outline_svg=OUT / "Figure_S6_optimal_ratio_outline.svg")
    plt.close(fig)
    print(f"  S6 {tw}×{th}px")
    for n, r_, v in peaks:
        print(f"      {n:8s} 峰在配比 {r_:6.2f}   峰值 {v:5.1f} °C")


if __name__ == "__main__":
    main()
