# -*- coding: utf-8 -*-
r"""
figs4_s5_residual_curves.py -- Figures S4-S5 - experimental residuals and multi-concentration curves

Out-of-fold residuals of the Gaussian-process model and ratio response curves at five concentrations.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import blended_transform_factory
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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

SRC = DATA / "experimental_training_set_168.csv"

W_MM, H_MM = 1545 / 600 * 25.4, 1150 / 600 * 25.4
COND = ["metal_ligand_ratio", "total_concentration_mM", "power_density", "time_min",
        "ph", "ambient_temp"]


def gpr():
    return Pipeline([
        ("sc", StandardScaler()),
        ("m", GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * Matern([1.0] * 6, nu=2.5) + WhiteKernel(0.01),
            normalize_y=True, n_restarts_optimizer=3, random_state=42)),
    ])


def feats(df):
    return np.column_stack([
        np.log10(df.metal_ligand_ratio), np.log10(df.total_concentration_mM),
        np.log10(df.power_density), np.log10(df.time_min), df.ph, df.ambient_temp])


def frame(ax):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(S.INK)
        sp.set_linewidth(0.8)


def style_ax(ax, xlabel=None, ylabel=None, grid_axis="y"):
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=5.2, labelpad=2.5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=5.2, labelpad=2.5)
    ax.tick_params(axis="both", length=2.0, width=0.6, pad=1.6, labelsize=4.8)
    ax.grid(axis=grid_axis, color=S.FRAME, lw=0.5, alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    frame(ax)


def place_two(ax1, ax2, w1=0.5, gap=8.0):
    def place(m):
        avail_w = W_MM - m["left"] - m["right"]
        avail_h = H_MM - m["bottom"] - m["top"]
        w_left = (avail_w - gap) * w1
        w_right = (avail_w - gap) - w_left
        ax1.set_position([m["left"] / W_MM, m["bottom"] / H_MM, w_left / W_MM, avail_h / H_MM])
        ax2.set_position([(m["left"] + w_left + gap) / W_MM, m["bottom"] / H_MM,
                          w_right / W_MM, avail_h / H_MM])
    return place


def oof_predict(loc):
    X, y = feats(loc), loc.deltaT_C.to_numpy()
    g = loc.batch_id.to_numpy()
    mu = np.zeros(len(y))
    sd = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = gpr().fit(X[tr], y[tr])
        mu[te], sd[te] = m.predict(X[te], return_std=True)
    return mu, sd, y


# ================================================================ S4 残差
def fig_residual(loc):
    mu, sd, y = oof_predict(loc)
    r = y - mu
    rmse, mae = float(np.sqrt((r ** 2).mean())), float(np.abs(r).mean())
    print(f"    OOF R² {r2_score(y, mu):.3f}  RMSE {rmse:.2f}  MAE {mae:.2f}")

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), dpi=S.DPI)
    ax1 = fig.add_axes([0.1, 0.1, 0.4, 0.6])
    ax2 = fig.add_axes([0.6, 0.1, 0.3, 0.6])

    ax1.axhline(0, color="#9AAFBE", lw=0.9, zorder=1)
    ax1.scatter(mu, r, s=5.5, color="#2A7FBE", alpha=0.75, edgecolor="none", zorder=3)
    ax1.text(0.04, 0.95, f"RMSE {rmse:.1f}\nMAE {mae:.1f}\nbias {r.mean():+.1f}",
             transform=ax1.transAxes, ha="left", va="top", fontsize=4.8,
             color=S.INK_LIGHT, linespacing=1.35, zorder=5)

    ax2.hist(r, bins=20, color="#AACFE5", edgecolor="white", linewidth=0.4, zorder=3)
    ax2.axvline(0, color="#9AAFBE", lw=0.9, zorder=2)
    ax2.axvline(float(r.mean()), color="#08336E", lw=1.0, ls=(0, (4, 2)), zorder=4)

    style_ax(ax1, "Predicted ΔT (°C)", "Residual (measured − predicted, °C)", "both")
    style_ax(ax2, "Residual (°C)", "Count", "y")
    ax1.text(0.04, 0.03, "(a)", transform=ax1.transAxes, ha="left", va="bottom",
             fontsize=5.4, color=S.INK)
    ax2.text(0.04, 0.97, "(b)", transform=ax2.transAxes, ha="left", va="top",
             fontsize=5.4, color=S.INK)

    S.auto_margins(fig, place_two(ax1, ax2))
    tw, th = S.save_fixed(fig, OUT / "Figure_S4_model_residuals.png", W_MM, H_MM,
                          editable_svg=OUT / "Figure_S4_model_residuals_editable.svg",
                          outline_svg=OUT / "Figure_S4_model_residuals_outline.svg")
    plt.close(fig)
    print(f"  S4 {tw}×{th}px")


# ================================================================ S5 多浓度曲线
def fig_curves(loc):
    X, y = feats(loc), loc.deltaT_C.to_numpy()
    m = gpr().fit(X, y)
    ratios = np.logspace(np.log10(0.0015), np.log10(300), 220)
    CONCS = [0.5, 2.0, 8.0, 43.4, 120.0]
    cols = [S.cmap_seq()(0.15 + 0.72 * i / (len(CONCS) - 1)) for i in range(len(CONCS))]

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), dpi=S.DPI)
    ax = fig.add_axes([0.15, 0.15, 0.7, 0.7])

    peaks = []
    for c, col in zip(CONCS, cols):
        grid = pd.DataFrame({k: np.full_like(ratios, v) for k, v in
                             dict(power_density=2.0, time_min=10.0, ph=7.0, ambient_temp=25.0).items()})
        grid["metal_ligand_ratio"] = ratios
        grid["total_concentration_mM"] = c
        mu, sd = m.predict(feats(grid), return_std=True)
        ax.fill_between(ratios, mu - 1.645 * sd, mu + 1.645 * sd, color=col, alpha=0.14,
                        linewidth=0, zorder=2)
        ax.plot(ratios, mu, color=col, lw=1.5, zorder=4,
                label=f"{c:g} mM")
        i = int(np.argmax(mu))
        peaks.append((c, ratios[i], mu[i]))
        ax.plot(ratios[i], mu[i], "o", ms=3.0, color=col, mec="white", mew=0.6, zorder=6)

    ax.set_xscale("log")
    ax.set_ylim(0, max(p[2] for p in peaks) * 1.30)
    ax.legend(frameon=False, fontsize=4.6, loc="upper right", handlelength=1.4,
              borderaxespad=0.4, labelspacing=0.35, title="Total concentration",
              title_fontsize=4.6)
    ax.legend_.get_title().set_color(S.INK_LIGHT)
    style_ax(ax, "Fe / TA ratio (mol/mol)", "Predicted ΔT (°C)", "both")

    S.auto_margins(fig, (lambda m_: ax.set_position(
        [m_["left"] / W_MM, m_["bottom"] / H_MM,
         (W_MM - m_["left"] - m_["right"]) / W_MM,
         (H_MM - m_["bottom"] - m_["top"]) / H_MM])))
    tw, th = S.save_fixed(fig, OUT / "Figure_S5_ratio_curves.png", W_MM, H_MM,
                          editable_svg=OUT / "Figure_S5_ratio_curves_editable.svg",
                          outline_svg=OUT / "Figure_S5_ratio_curves_outline.svg")
    plt.close(fig)
    print(f"  S5 {tw}×{th}px")
    for c, r_, v in peaks:
        print(f"      {c:6g} mM -> 峰在配比 {r_:.2f}，{v:.1f} °C")


# ================================================================ S6 不确定度标定
def fig_calibration(loc):
    mu, sd, y = oof_predict(loc)
    z = np.abs(y - mu) / np.maximum(sd, 1e-6)
    cover90 = float(np.mean(z <= 1.645) * 100)
    cover68 = float(np.mean(z <= 1.0) * 100)
    print(f"    68% 覆盖 {cover68:.0f}%   90% 覆盖 {cover90:.0f}%")

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), dpi=S.DPI)
    ax1 = fig.add_axes([0.1, 0.1, 0.4, 0.6])
    ax2 = fig.add_axes([0.6, 0.1, 0.3, 0.6])

    order = np.argsort(mu)
    ax1.errorbar(mu[order], y[order], yerr=1.645 * sd[order], fmt="o", ms=2.2,
                 color="#2A7FBE", ecolor="#AACFE5", elinewidth=0.5, capsize=0,
                 alpha=0.85, zorder=3)
    lim = [0, max(y.max(), mu.max()) * 1.08]
    ax1.plot(lim, lim, ls=(0, (4, 2)), color="#9AAFBE", lw=0.8, zorder=1)
    ax1.set_xlim(lim)
    ax1.set_ylim(lim)
    ax1.text(0.05, 0.95, f"90% coverage {cover90:.0f}%\n68% coverage {cover68:.0f}%",
             transform=ax1.transAxes, ha="left", va="top", fontsize=4.8,
             color=S.INK_LIGHT, linespacing=1.35, zorder=5)

    bins = np.quantile(sd, np.linspace(0, 1, 6))
    bins[-1] += 1e-9
    idx = np.digitize(sd, bins[1:-1])
    cov, mids, ns = [], [], []
    for b in range(5):
        msk = idx == b
        if msk.sum() == 0:
            continue
        cov.append(float(np.mean(z[msk] <= 1.645) * 100))
        mids.append(float(np.median(sd[msk])))
        ns.append(int(msk.sum()))
    ax2.bar(range(len(cov)), cov, width=0.62, color=[S.cmap_seq()(0.25 + 0.6 * i / max(len(cov) - 1, 1))
                                                     for i in range(len(cov))],
            edgecolor="none", zorder=3)
    ax2.axhline(90, color="#08336E", lw=0.9, ls=(0, (4, 2)), zorder=4)
    tr = blended_transform_factory(ax2.transAxes, ax2.transData)
    ax2.text(0.035, 92, "nominal 90%", transform=tr, fontsize=4.4,
             color=S.INK_LIGHT, va="bottom", ha="left", zorder=5)
    ax2.set_xticks(range(len(cov)))
    ax2.set_xticklabels([f"{m:.1f}" for m in mids], fontsize=4.4)
    ax2.set_ylim(0, 118)
    style_ax(ax2, "Median σ per bin (°C)", "Empirical 90% coverage (%)", "y")
    ax2.tick_params(axis="x", length=0, pad=2.5)

    style_ax(ax1, "Predicted ΔT (°C)", "Measured ΔT (°C)", "both")
    ax1.text(0.05, 0.99, "(a)", transform=ax1.transAxes, ha="left", va="top",
             fontsize=5.4, color=S.INK)
    ax2.text(0.04, 0.99, "(b)", transform=ax2.transAxes, ha="left", va="top",
             fontsize=5.4, color=S.INK)

    S.auto_margins(fig, place_two(ax1, ax2))
    tw, th = S.save_fixed(fig, ROOT / "图S6_不确定度标定.png", W_MM, H_MM,
                          editable_svg=ROOT / "图S6_不确定度标定_editable.svg",
                          outline_svg=ROOT / "图S6_不确定度标定_outline.svg")
    plt.close(fig)
    print(f"  S6 {tw}×{th}px")


def main():
    S.setup()
    loc = pd.read_csv(SRC, encoding="utf-8-sig")
    print(f"数据 {len(loc)} 行，{loc.batch_id.nunique()} 批次")
    print("[S4]")
    fig_residual(loc)
    print("[S5]")
    fig_curves(loc)
    print("完成：", ROOT)


if __name__ == "__main__":
    main()
