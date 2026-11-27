# -*- coding: utf-8 -*-
r"""
fig3g_literature_domain.py -- Figure 3g1-g2 - literature positioning and applicability domain

Distribution of dose-normalised temperature rise across the literature and the position of the Fe-TA conditions relative to the training domain.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S

OUT = ROOT / "out" / "figures"
DATA = ROOT / "data"
if not (DATA / "experimental_training_set_168.csv").exists():
    raise SystemExit(
        "Required input not found: data/experimental_training_set_168.csv")

DOM = DATA / "applicability_domain.csv"

W_MM, H_MM = 1545 * 25.4 / 600, 1150 * 25.4 / 600    # 与 A3 相同 65.41 × 48.68 mm
# A5a / A5b 各自定宽：两张要和拼，统一用 1400 px（原 1545 px 右边偏空）
W_A = 1400 * 25.4 / 600
W_B = 1400 * 25.4 / 600

DOM_SHORT = {
    "metal_ligand_ratio": "M/L",
    "total_concentration_mM": "Conc",
    "ph": "pH",
    "power_density": "Pwr",
    "time_min": "Time",
    "ambient_temp": "Tamb",
}


def frame(ax) -> None:
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(S.INK)
        sp.set_linewidth(0.8)


def place_factory(ax, w_mm: float, h_mm: float):
    def place(m: dict) -> None:
        ax.set_position([m["left"] / w_mm, m["bottom"] / h_mm,
                         (w_mm - m["left"] - m["right"]) / w_mm,
                         (h_mm - m["bottom"] - m["top"]) / h_mm])
    return place


# ============================================================ (a) 文献定位
def panel_a() -> None:
    lit = pd.read_csv(DATA / "literature_efficiency_488.csv", encoding="utf-8-sig")
    eff = (lit.deltaT_C / lit.irradiation_dose_J_cm2).to_numpy()

    loc = pd.read_csv(DATA / "experimental_training_set_168.csv", encoding="utf-8-sig")
    fe_med = float(loc.deltaT_C.median() / 600.0)      # 中位温升 / 中位剂量(600 J/cm²)
    lit_med = float(np.median(eff))

    fig = plt.figure(figsize=(W_A * S.MM, H_MM * S.MM), dpi=S.DPI)
    ax = fig.add_axes([0.15, 0.15, 0.7, 0.7])

    bins = np.logspace(np.log10(0.0015), np.log10(1.9), 46)
    ax.hist(eff, bins=bins, color="#AACFE5", edgecolor="white", linewidth=0.3, zorder=3)

    ax.axvline(fe_med, color="#08336E", lw=1.1, zorder=4)
    ax.axvline(lit_med, color="#4885A4", lw=1.0, ls=(0, (4, 2.5)), zorder=4)

    ax.set_xscale("log")
    ax.set_xlim(0.0015, 1.9)
    ax.set_xlabel("ΔT / dose  (°C cm² / J)", fontsize=5.4, labelpad=3.0)
    ax.set_ylabel("Count", fontsize=5.4, labelpad=3.0)
    ax.tick_params(axis="both", which="major", labelsize=5.0,
                   length=2.0, width=0.6, pad=1.8)
    ax.tick_params(axis="x", top=False)
    ax.grid(axis="y", color=S.FRAME, linewidth=0.5, alpha=0.40, zorder=0)
    ax.set_axisbelow(True)
    frame(ax)

    # 两个中位数只差 7%，竖线几乎重合，改用图例并标出数值，比轴上贴字清楚
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], color="#08336E", lw=1.1, label=f"Fe–TA  {fe_med:.3f}"),
        Line2D([], [], color="#4885A4", lw=1.0, ls=(0, (4, 2.5)),
               label=f"Literature  {lit_med:.3f}"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=4.8,
              handlelength=1.5, handletextpad=0.5, labelspacing=0.45,
              borderaxespad=0.6)

    S.auto_margins(fig, place_factory(ax, W_A, H_MM))
    tw, th = S.save_fixed(
        fig, OUT / "A5a_Literature.png", W_A, H_MM,
        editable_svg=OUT / "A5a_Literature_editable.svg",
        outline_svg=OUT / "A5a_Literature_outline.svg",
    )
    plt.close(fig)
    print(f"  A5a  {tw}×{th}px  n={len(eff)}  Fe–TA med {fe_med:.4f}  lit med {lit_med:.4f}")


# ============================================================ (b) 适用域
def panel_b() -> None:
    dom = pd.read_csv(DOM, encoding="utf-8-sig")
    rel = []
    for _, r in dom.iterrows():
        span = r["train_max"] - r["train_min"]
        lo = (r["local_min"] - r["train_min"]) / span
        hi = (r["local_max"] - r["train_min"]) / span
        rel.append((DOM_SHORT.get(r["feature"], r["feature"]), lo, hi))

    fig = plt.figure(figsize=(W_B * S.MM, H_MM * S.MM), dpi=S.DPI)
    ax = fig.add_axes([0.15, 0.15, 0.7, 0.7])

    n = len(rel)
    ys = np.arange(n)[::-1]

    ax.axvspan(0, 1, color="#EAF3FA", zorder=0)
    for x in (0, 1):
        ax.axvline(x, color="#9AAFBE", lw=0.8, ls=(0, (3, 2.5)), zorder=1)
    for y, (_, lo, hi) in zip(ys, rel):
        ax.hlines(y, lo, hi, color="#08336E", lw=2.6, zorder=3)
        ax.plot([lo, hi], [y, y], marker="|", ms=4.0, color="#08336E",
                mew=0.9, ls="none", zorder=4)

    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rel], fontsize=5.4)
    ax.set_ylim(-0.75, n - 0.15)
    hi_max = max(r[2] for r in rel)
    ax.set_xlim(-0.55, max(hi_max, 1.1) * 1.04)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["0", "1", "2", "3"], fontsize=5.0)
    ax.set_xlabel("Relative position in training domain", fontsize=5.4, labelpad=3.0)
    ax.tick_params(axis="y", length=0, pad=2.2)
    ax.tick_params(axis="x", top=False, length=2.0, width=0.6, pad=1.8)
    frame(ax)

    ax.text(0.5, n - 0.35, "training domain", ha="center", va="top",
            fontsize=4.4, color=S.INK_LIGHT, style="italic", zorder=5)

    S.auto_margins(fig, place_factory(ax, W_B, H_MM))
    tw, th = S.save_fixed(
        fig, OUT / "A5b_Domain.png", W_B, H_MM,
        editable_svg=OUT / "A5b_Domain_editable.svg",
        outline_svg=OUT / "A5b_Domain_outline.svg",
    )
    plt.close(fig)
    print(f"  A5b  {tw}×{th}px  特征 {len(rel)} 个")
    for name, lo, hi in rel:
        print(f"       {name:>5s}  {lo:+.3f} ~ {hi:+.3f}")


def main() -> None:
    S.setup()
    panel_a()
    panel_b()


if __name__ == "__main__":
    main()
