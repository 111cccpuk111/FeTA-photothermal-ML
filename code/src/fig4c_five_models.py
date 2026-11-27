# -*- coding: utf-8 -*-
r"""
fig4c_five_models.py -- Figure 4c - experimental-model comparison

Batch-grouped cross-validated R2 of the five candidate regressors.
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
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S

warnings.filterwarnings("ignore")

OUT = ROOT / "out" / "figures"
DATA = ROOT / "data"
if not (DATA / "experimental_training_set_168.csv").exists():
    raise SystemExit(
        "Required input not found: data/experimental_training_set_168.csv")


NAME = {"GPR": "GPR", "XGBoost": "XGB", "RandomForest": "RF",
        "SVR(RBF)": "SVR", "Ridge(二次)": "Ridge-Q"}
BAR_COLORS = ["#08336E", "#0F5FA8", "#2A7FBE", "#4E9BCE", "#75B6D9"]
W_MM, H_MM = S.SIZE_MM["B1"]
YMAX = 0.90


def zoo() -> dict:
    return {
        "GPR": Pipeline([("sc", StandardScaler()),
                         ("m", GaussianProcessRegressor(
                             kernel=ConstantKernel(1.0) * Matern([1.0] * 6, nu=2.5) + WhiteKernel(0.01),
                             normalize_y=True, n_restarts_optimizer=3, random_state=42))]),
        "Ridge(二次)": Pipeline([("sc", StandardScaler()),
                                 ("p", PolynomialFeatures(2, include_bias=False)),
                                 ("m", Ridge(alpha=1.0))]),
        "RandomForest": RandomForestRegressor(n_estimators=500, max_depth=8,
                                              random_state=42, n_jobs=4),
        "SVR(RBF)": Pipeline([("sc", StandardScaler()),
                              ("m", SVR(kernel="rbf", C=100, gamma="scale"))]),
        "XGBoost": xgb.XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=4,
                                    subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                                    objective="reg:squarederror", random_state=42,
                                    n_jobs=4, verbosity=0),
    }


def main() -> None:
    S.setup()
    d = pd.read_csv(DATA / "experimental_training_set_168.csv", encoding="utf-8-sig")
    X = np.column_stack([np.log10(d.metal_ligand_ratio), np.log10(d.total_concentration_mM),
                         np.log10(d.power_density), np.log10(d.time_min),
                         d.ph, d.ambient_temp])
    y, g = d.deltaT_C.values, d.batch_id.values

    rows = []
    for name, model in zoo().items():
        p = cross_val_predict(model, X, y, cv=GroupKFold(5), groups=g, n_jobs=1)
        rows.append((NAME[name], r2_score(y, p)))
    rows.sort(key=lambda r: r[1], reverse=True)

    names = [r[0] for r in rows]
    vals = np.array([r[1] for r in rows])

    fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM), dpi=S.DPI)
    ax = fig.add_axes([0.15, 0.15, 0.7, 0.7])

    pos = np.arange(len(vals))
    posv = vals >= 0
    colors = [BAR_COLORS[i] if i < len(BAR_COLORS) else BAR_COLORS[-1]
              for i in range(int(posv.sum()))]

    ax.bar(pos[posv], vals[posv], width=0.60, color=colors, edgecolor="none", zorder=3)
    for x, v in zip(pos[posv], vals[posv]):
        ax.annotate(f"{v:.3f}", xy=(x, v), xytext=(0, 1.6), textcoords="offset points",
                    ha="center", va="bottom", fontsize=5.4, color=S.INK, zorder=4)

    neg = ~posv
    if neg.any():
        x = int(pos[neg][0])
        ax.annotate("", xy=(x, 0.002), xytext=(x, 0.088),
                    arrowprops=dict(arrowstyle="-|>", color=S.INK_LIGHT, lw=0.8,
                                    shrinkA=0, shrinkB=0, mutation_scale=5), zorder=4)
        ax.text(x, 0.098, f"{vals[neg][0]:.3f}".replace("-", "\u2212"),
                ha="center", va="bottom", fontsize=5.0, color=S.INK_LIGHT, zorder=4)
        ax.text(x, 0.150, "off-scale", ha="center", va="bottom",
                fontsize=4.6, color=S.INK_LIGHT, style="italic", zorder=4)

    ax.set_xticks(pos)
    ax.set_xticklabels(names, fontsize=5.6)
    ax.set_xlim(-0.62, len(vals) - 0.38)
    ax.set_ylim(0, YMAX)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8"], fontsize=5.2)
    ax.set_ylabel("Grouped-CV R²  (n = 168)", fontsize=5.6, labelpad=3.0)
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
        fig, OUT / "B1_Five_local_models.png", W_MM, H_MM,
        editable_svg=OUT / "B1_Five_local_models_editable.svg",
        outline_svg=OUT / "B1_Five_local_models_outline.svg",
    )
    plt.close(fig)

    print(f"B1  {tw} x {th} px  =  {tw / 600 * 25.4:.2f} x {th / 600 * 25.4:.2f} mm @600dpi")
    print(f"    数据 {len(d)} 行 / {d.batch_id.nunique()} 批  GroupKFold(5)")
    for n_, v_ in rows:
        print(f"    {n_:>8s}  {v_:+.3f}")


if __name__ == "__main__":
    main()
