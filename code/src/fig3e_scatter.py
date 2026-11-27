# -*- coding: utf-8 -*-
r"""
fig3e_scatter.py -- Figure 3e1-e6 - predicted versus measured

Six panels, one per regressor, comparing general-model predictions with the 168 measured Fe-TA temperature rises.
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
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S

warnings.filterwarnings("ignore")

OUT = ROOT / "out" / "figures"
DATA = ROOT / "data"
if not (DATA / "experimental_training_set_168.csv").exists():
    raise SystemExit(
        "Required input not found: data/experimental_training_set_168.csv")


F = ["coordination_number", "ligand_mw", "phenolic_oh_count", "ligand_logp", "ligand_tpsa",
     "metal_valence", "metal_ligand_ratio", "ph", "total_concentration_mM", "power_density",
     "time_min", "ambient_temp", "irradiation_dose_J_cm2", "oh_density_per_MW", "tpsa_per_MW",
     "metal_charge_coord", "donor_capacity_index"]
TA = dict(coordination_number=6.0, ligand_mw=1701.2, phenolic_oh_count=25.0,
          ligand_logp=4.838, ligand_tpsa=777.98, metal_valence=3.0)
COND = ["metal_ligand_ratio", "total_concentration_mM", "ph", "power_density", "time_min",
        "ambient_temp"]

# 顺序沿用旧图的 2×3 排法；颜色深 → 浅
PANELS = [
    ("1", "Ridge",  "Ridge", "#8E99A6", (-50, 150), [-40, 0, 40, 80, 120]),
    ("2", "RF",     "RandomForest", "#0F5FA8", (0, 60), [0, 20, 40, 60]),
    ("3", "ET",     "ExtraTrees", "#5EA8D3", (0, 60), [0, 20, 40, 60]),
    ("4", "GPR",    "GPR", "#2A7FBE", (0, 60), [0, 20, 40, 60]),
    ("5", "XGB",    "XGBoost", "#08336E", (0, 60), [0, 20, 40, 60]),
    ("6", "Cat",    "CatBoost", "#3F8FC7", (0, 60), [0, 20, 40, 60]),
]

W_MM, H_MM = 1545 * 25.4 / 600, 1150 * 25.4 / 600   # 65.41 x 48.68 mm，比 A1 更宽扁


def build_ta(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({c: np.full(len(df), v) for c, v in TA.items()})
    for c in COND:
        out[c] = df[c].values
    out["irradiation_dose_J_cm2"] = out["power_density"] * out["time_min"] * 60
    out["tpsa_per_MW"] = out["ligand_tpsa"] / out["ligand_mw"]
    out["oh_density_per_MW"] = out["phenolic_oh_count"] / out["ligand_mw"]
    out["metal_charge_coord"] = out["metal_valence"] / out["coordination_number"]
    out["donor_capacity_index"] = np.nan
    return out[F]


def make_models() -> dict:
    return {
        "Ridge": Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=10.0))]),
        "RandomForest": RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=4),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=400, random_state=42, n_jobs=4),
        "GPR": Pipeline([("s", StandardScaler()),
                         ("m", GaussianProcessRegressor(
                             kernel=ConstantKernel(1.0) * Matern([1.0] * 17, nu=2.5)
                             + WhiteKernel(1.0),
                             normalize_y=True, n_restarts_optimizer=1, random_state=42))]),
        "XGBoost": XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=5,
                                subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                                objective="reg:squarederror", random_state=42,
                                n_jobs=4, verbosity=0),
        "CatBoost": CatBoostRegressor(iterations=500, learning_rate=0.05, depth=5,
                                      random_seed=42, verbose=False,
                                      allow_writing_files=False),
    }


def build_panel(p, y, short, color, lim, ticks):
    """画一张 pred-vs-obs，返回 (fig, ax, place)，排版留给调用方。"""
    r2 = r2_score(y, p)
    fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM), dpi=S.DPI)
    ax = fig.add_axes([0.2, 0.2, 0.6, 0.6])

    ax.plot(lim, lim, ls=(0, (4, 3)), color="#9AAFBE", lw=0.8, zorder=1)
    ax.scatter(y, p, s=6, color=color, alpha=0.80, edgecolor="none", zorder=3)

    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("auto")
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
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

    # 模型名与 R² 放在画框内（不是图上方的图注）
    ax.text(0.045, 0.965, short, transform=ax.transAxes, ha="left", va="top",
            fontsize=6.2, color=S.INK, zorder=5)
    ax.text(0.045, 0.880, f"R² = {r2:.2f}".replace("-", "\u2212"),
            transform=ax.transAxes, ha="left", va="top",
            fontsize=5.2, color=S.INK_LIGHT, zorder=5)
    ax.text(0.045, 0.800, "n = 168", transform=ax.transAxes, ha="left",
            va="top", fontsize=5.0, color=S.INK_LIGHT, zorder=5)

    def place(m: dict) -> None:
        ax.set_position([m["left"] / W_MM, m["bottom"] / H_MM,
                         (W_MM - m["left"] - m["right"]) / W_MM,
                         (H_MM - m["bottom"] - m["top"]) / H_MM])

    return fig, ax, place, r2


def main() -> None:
    S.setup()
    big = pd.read_csv(DATA / "literature_training_set_476.csv", encoding="utf-8-sig")
    loc = pd.read_csv(DATA / "experimental_training_set_168.csv", encoding="utf-8-sig")
    Xb, yb = big[F].fillna(0), big.deltaT_C
    Xt = build_ta(loc).fillna(0)
    y = loc.deltaT_C.to_numpy()

    models = make_models()
    preds = {}
    for key, model in models.items():
        model.fit(Xb, yb)
        preds[key] = model.predict(Xt)

    # 两遍排版：先各测各的留白，再取最大值统一画框。
    # 六张图要能并排拼起来，画框必须像素级对齐；各测各的会因刻度宽度不同而错位。
    built, margins = [], []
    for tag, short, key, color, lim, ticks in PANELS:
        fig, ax, place, r2 = build_panel(preds[key], y, short, color, lim, ticks)
        margins.append(S.auto_margins(fig, place))
        built.append((tag, short, key, lim, fig, place, r2))

    M = {k: max(mm[k] for mm in margins) for k in ("left", "right", "bottom", "top")}

    for tag, short, key, lim, fig, place, r2 in built:
        place(M)
        name = f"A3_{tag}_{short}_pred_vs_obs"
        tw, th = S.save_fixed(
            fig, OUT / f"{name}.png", W_MM, H_MM,
            editable_svg=OUT / f"{name}_editable.svg",
            outline_svg=OUT / f"{name}_outline.svg",
        )
        plt.close(fig)
        p = preds[key]
        print(f"  {name:32s} R²={r2:+.3f}  {tw}×{th}px  "
              f"pred {p.min():6.1f}~{p.max():5.1f}")
    print("  统一留白 (mm):", {k: round(v, 2) for k, v in M.items()})


if __name__ == "__main__":
    main()
