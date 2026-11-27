# -*- coding: utf-8 -*-
r"""
figs1_s3_shap_residual_ablation.py -- Figures S1-S3 - SHAP, external residuals and feature-set ablation

Global SHAP importance and dependence, residuals of the general model on the experimental set, and a 12- versus 17-feature ablation.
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
from matplotlib.colors import Normalize
from matplotlib.transforms import blended_transform_factory
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
ROOT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data"
if not (DATA / "experimental_training_set_168.csv").exists():
    raise SystemExit(
        "Required input not found: data/experimental_training_set_168.csv")

TRAIN = DATA / "literature_training_set_476.csv"

W_MM, H_MM = 1545 / 600 * 25.4, 1150 / 600 * 25.4      # 65.41 × 48.68 mm

F = ["coordination_number", "ligand_mw", "phenolic_oh_count", "ligand_logp", "ligand_tpsa",
     "metal_valence", "metal_ligand_ratio", "ph", "total_concentration_mM", "power_density",
     "time_min", "ambient_temp", "irradiation_dose_J_cm2", "oh_density_per_MW", "tpsa_per_MW",
     "metal_charge_coord", "donor_capacity_index"]
BASE12 = F[:12]
SHORT = {
    "coordination_number": "Coord", "ligand_mw": "MW", "phenolic_oh_count": "PhOH",
    "ligand_logp": "logP", "ligand_tpsa": "TPSA", "metal_valence": "Val",
    "metal_ligand_ratio": "M/L", "ph": "pH", "total_concentration_mM": "Conc",
    "power_density": "Pwr", "time_min": "Time", "ambient_temp": "Tamb",
    "irradiation_dose_J_cm2": "Dose", "oh_density_per_MW": "OH/MW",
    "tpsa_per_MW": "T/MW", "metal_charge_coord": "V/C", "donor_capacity_index": "Donor",
}
TA = dict(coordination_number=6.0, ligand_mw=1701.2, phenolic_oh_count=25.0,
          ligand_logp=4.838, ligand_tpsa=777.98, metal_valence=3.0)
COND = ["metal_ligand_ratio", "total_concentration_mM", "ph", "power_density", "time_min",
        "ambient_temp"]


def build_ta(df):
    o = pd.DataFrame({c: np.full(len(df), v) for c, v in TA.items()})
    for c in COND:
        o[c] = df[c].values
    o["irradiation_dose_J_cm2"] = o["power_density"] * o["time_min"] * 60
    o["tpsa_per_MW"] = o["ligand_tpsa"] / o["ligand_mw"]
    o["oh_density_per_MW"] = o["phenolic_oh_count"] / o["ligand_mw"]
    o["metal_charge_coord"] = o["metal_valence"] / o["coordination_number"]
    o["donor_capacity_index"] = np.nan
    return o[F]


def xgb_model():
    return xgb.XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=5, subsample=0.9,
                            colsample_bytree=0.9, reg_lambda=1.0, objective="reg:squarederror",
                            random_state=42, n_jobs=4, verbosity=0)


def frame(ax):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(S.INK)
        sp.set_linewidth(0.8)


def style_ax(ax, xlabel=None, ylabel=None, title=None, grid_axis="y"):
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=5.2, labelpad=2.5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=5.2, labelpad=2.5)
    if title:
        ax.set_title(title, fontsize=5.8, pad=4)
    ax.tick_params(axis="both", length=2.0, width=0.6, pad=1.6, labelsize=4.8)
    ax.grid(axis=grid_axis, color=S.FRAME, lw=0.5, alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    frame(ax)


def place_two(ax1, ax2, w1=0.55, gap=3.0, cax=None, cbar_w=2.0):
    def place(m):
        avail_w = W_MM - m["left"] - m["right"]
        avail_h = H_MM - m["bottom"] - m["top"]
        cbar_room = (cbar_w + gap + 4.5) if cax is not None else 0.0
        left_w = (avail_w - cbar_room) * w1
        right_w = (avail_w - cbar_room) - left_w - gap
        ax1.set_position([m["left"] / W_MM, m["bottom"] / H_MM,
                          left_w / W_MM, avail_h / H_MM])
        x2 = m["left"] + left_w + gap
        ax2.set_position([x2 / W_MM, m["bottom"] / H_MM,
                          right_w / W_MM, avail_h / H_MM])
        if cax is not None:
            cax.set_position([(x2 + right_w + gap) / W_MM, m["bottom"] / H_MM,
                              cbar_w / W_MM, avail_h / H_MM])
    return place


# ================================================================ S1 SHAP
def fig_shap(train):
    m = xgb_model().fit(train[F].fillna(0), train.deltaT_C)
    contrib = m.get_booster().predict(xgb.DMatrix(train[F].fillna(0)), pred_contribs=True)
    shap_v = contrib[:, :-1]
    imp = pd.Series(np.abs(shap_v).mean(axis=0), index=F).sort_values()

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), dpi=S.DPI)
    ax1 = fig.add_axes([0.1, 0.1, 0.4, 0.4])
    ax2 = fig.add_axes([0.6, 0.1, 0.3, 0.4])
    cax = fig.add_axes([0.93, 0.1, 0.015, 0.4])

    t = (imp.values - imp.values.min()) / max(imp.values.max() - imp.values.min(), 1e-9)
    ax1.barh([SHORT[k] for k in imp.index], imp.values, height=0.72,
             color=[S.cmap_seq()(0.12 + 0.88 * v) for v in t], edgecolor="none", zorder=3)
    for y, v in enumerate(imp.values):
        ax1.text(v + imp.values.max() * 0.02, y, f"{v:.2f}", va="center", ha="left",
                 fontsize=4.2, color=S.INK_LIGHT, zorder=4)
    ax1.set_xlim(0, imp.values.max() * 1.18)
    ax1.tick_params(axis="y", length=0, pad=1.8)

    top = imp.index[-1]
    tv = np.clip(train[top].to_numpy(), 0.02, None)
    pred = m.predict(train[F].fillna(0))
    norm = Normalize(vmin=float(np.percentile(pred, 2)), vmax=float(np.percentile(pred, 98)))
    sc = ax2.scatter(tv, shap_v[:, F.index(top)], c=pred, cmap=S.cmap_seq(), norm=norm,
                     s=4.5, alpha=0.8, edgecolor="none", zorder=3)
    ax2.set_xscale("log")
    ax2.axhline(0, color="#9AAFBE", lw=0.8, zorder=1)

    style_ax(ax1, "mean |SHAP| (°C)", None, None, "x")
    style_ax(ax2, SHORT[top] + " (mM)", "SHAP value (°C)", None, "both")
    ax1.text(0.97, 0.04, "(a)", transform=ax1.transAxes, ha="right", va="bottom",
             fontsize=5.4, color=S.INK)
    ax2.text(0.03, 0.97, "(b)", transform=ax2.transAxes, ha="left", va="top",
             fontsize=5.4, color=S.INK)

    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("Predicted ΔT (°C)", fontsize=4.6, labelpad=2.5)
    cb.ax.tick_params(labelsize=4.2, length=1.6, width=0.6, pad=1.0)
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor(S.FRAME)

    S.auto_margins(fig, place_two(ax1, ax2, w1=0.52, cax=cax))
    tw, th = S.save_fixed(fig, OUT / "Figure_S1_shap_importance.png", W_MM, H_MM,
                          editable_svg=OUT / "Figure_S1_shap_importance_editable.svg",
                          outline_svg=OUT / "Figure_S1_shap_importance_outline.svg")
    plt.close(fig)
    print(f"  S1 {tw}×{th}px  top5: " + ", ".join(f"{SHORT[k]}={v:.2f}"
                                                 for k, v in imp.tail(5).items()))


# ================================================================ S2 残差
def fig_residual(train, Xt):
    m = xgb_model().fit(train[F].fillna(0), train.deltaT_C)
    p = m.predict(Xt)
    y = pd.read_csv(DATA / "experimental_training_set_168.csv", encoding="utf-8-sig").deltaT_C.to_numpy()
    r = y - p
    rmse, mae, bias = float(np.sqrt((r ** 2).mean())), float(np.abs(r).mean()), float(r.mean())

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), dpi=S.DPI)
    ax1 = fig.add_axes([0.1, 0.1, 0.4, 0.6])
    ax2 = fig.add_axes([0.6, 0.1, 0.3, 0.6])

    ax1.axhline(0, color="#9AAFBE", lw=0.9, zorder=1)
    ax1.scatter(p, r, s=5.5, color="#2A7FBE", alpha=0.75, edgecolor="none", zorder=3)
    ax1.text(0.04, 0.95, f"RMSE {rmse:.1f}\nMAE {mae:.1f}\nbias {bias:+.1f}",
             transform=ax1.transAxes, ha="left", va="top", fontsize=4.8,
             color=S.INK_LIGHT, linespacing=1.35, zorder=5)

    ax2.hist(r, bins=20, color="#AACFE5", edgecolor="white", linewidth=0.4, zorder=3)
    ax2.axvline(0, color="#9AAFBE", lw=0.9, zorder=2)
    ax2.axvline(bias, color="#08336E", lw=1.0, ls=(0, (4, 2)), zorder=4)

    style_ax(ax1, "Predicted ΔT (°C)", "Residual (measured − predicted, °C)", None, "both")
    style_ax(ax2, "Residual (°C)", "Count", None, "y")
    for a_, tag in ((ax1, "(a)"), (ax2, "(b)")):
        a_.text(0.04, 0.97, tag, transform=a_.transAxes, ha="left", va="top",
                fontsize=5.4, color=S.INK)

    S.auto_margins(fig, place_two(ax1, ax2, w1=0.5, gap=8.0))
    tw, th = S.save_fixed(fig, OUT / "Figure_S2_external_residuals.png", W_MM, H_MM,
                          editable_svg=OUT / "Figure_S2_external_residuals_editable.svg",
                          outline_svg=OUT / "Figure_S2_external_residuals_outline.svg")
    plt.close(fig)
    print(f"  S2 {tw}×{th}px  RMSE {rmse:.2f}  MAE {mae:.2f}  bias {bias:+.2f}")


# ================================================================ S3 消融
def fig_ablation(train):
    y = train.deltaT_C.to_numpy()
    res = {}
    for tag, cols in (("12 features\n(descriptors + conditions)", BASE12),
                      ("17 features\n(+ 5 derived)", F)):
        rmses = []
        for tr, te in KFold(5, shuffle=True, random_state=42).split(train):
            mm = xgb_model().fit(train.iloc[tr][cols].fillna(0), y[tr])
            pr = mm.predict(train.iloc[te][cols].fillna(0))
            rmses.append(float(np.sqrt(((y[te] - pr) ** 2).mean())))
        res[tag] = (float(np.mean(rmses)), float(np.std(rmses)))
    base = [float(np.sqrt(((y[te] - y[tr].mean()) ** 2).mean()))
            for tr, te in KFold(5, shuffle=True, random_state=42).split(train)]
    base_m = float(np.mean(base))

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), dpi=S.DPI)
    ax = fig.add_axes([0.2, 0.2, 0.6, 0.6])

    names = list(res)
    means = [res[k][0] for k in names]
    stds = [res[k][1] for k in names]
    ax.bar(range(2), means, yerr=stds, width=0.46, capsize=3,
           color=[S.cmap_seq()(0.32), S.cmap_seq()(0.85)], edgecolor="none",
           error_kw=dict(ecolor=S.INK, lw=0.8, capthick=0.8), zorder=3)
    ax.axhline(base_m, color="#9AAFBE", lw=0.9, ls=(0, (4, 2)), zorder=2)
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(0.035, base_m + 0.30, f"mean baseline {base_m:.1f} °C", va="bottom", ha="left",
            fontsize=4.4, color=S.INK_LIGHT, zorder=4, transform=tr)
    for i, (mn, sd) in enumerate(zip(means, stds)):
        ax.text(i, mn + sd + 0.3, f"{mn:.1f}", ha="center", va="bottom",
                fontsize=5.0, color=S.INK)
    ax.set_xticks(range(2))
    ax.set_xticklabels(names, fontsize=4.6)
    ax.set_ylim(0, max(means + [base_m]) * 1.3)
    ax.tick_params(axis="x", length=0, pad=3.0)

    style_ax(ax, None, "5-fold CV RMSE (°C)", None, "y")

    def place(m):
        ax.set_position([m["left"] / W_MM, m["bottom"] / H_MM,
                         (W_MM - m["left"] - m["right"]) / W_MM,
                         (H_MM - m["bottom"] - m["top"]) / H_MM])

    S.auto_margins(fig, place)
    tw, th = S.save_fixed(fig, OUT / "Figure_S3_feature_ablation.png", W_MM, H_MM,
                          editable_svg=OUT / "Figure_S3_feature_ablation_editable.svg",
                          outline_svg=OUT / "Figure_S3_feature_ablation_outline.svg")
    plt.close(fig)
    print(f"  S3 {tw}×{th}px  12特征 {means[0]:.2f}±{stds[0]:.2f}  "
          f"17特征 {means[1]:.2f}±{stds[1]:.2f}  基线 {base_m:.2f}")


def main():
    S.setup()
    train = pd.read_csv(TRAIN, encoding="utf-8-sig")
    loc = pd.read_csv(DATA / "experimental_training_set_168.csv", encoding="utf-8-sig")
    Xt = build_ta(loc).fillna(0)
    print(f"训练 {len(train)} 行，外部验证 {len(Xt)} 行")
    fig_shap(train)
    fig_residual(train, Xt)
    fig_ablation(train)
    print("完成：", ROOT)


if __name__ == "__main__":
    main()
