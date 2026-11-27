# -*- coding: utf-8 -*-
r"""
fig3b_correlation.py -- Figure 3b - descriptor correlation matrix

18 x 18 Pearson correlation matrix of the 17 descriptors and the target dT.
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
from matplotlib.colors import PowerNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S

OUT = ROOT / "out" / "figures"
DATA = ROOT / "data"

F = ["coordination_number", "ligand_mw", "phenolic_oh_count", "ligand_logp", "ligand_tpsa",
     "metal_valence", "metal_ligand_ratio", "ph", "total_concentration_mM", "power_density",
     "time_min", "ambient_temp", "irradiation_dose_J_cm2", "oh_density_per_MW", "tpsa_per_MW",
     "metal_charge_coord", "donor_capacity_index", "deltaT_C"]

SHORT = {
    "coordination_number": "Coord",
    "ligand_mw": "MW",
    "phenolic_oh_count": "PhOH",
    "ligand_logp": "logP",
    "ligand_tpsa": "TPSA",
    "metal_valence": "Val",
    "metal_ligand_ratio": "M/L",
    "ph": "pH",
    "total_concentration_mM": "Conc",
    "power_density": "Pwr",
    "time_min": "Time",
    "ambient_temp": "Tamb",
    "irradiation_dose_J_cm2": "Dose",
    "oh_density_per_MW": "OH/MW",
    "tpsa_per_MW": "T/MW",
    "metal_charge_coord": "V/C",
    "donor_capacity_index": "Donor",
    "deltaT_C": "ΔT",
}

W_MM, H_MM = S.SIZE_MM["A1"]
CB_W, CB_GAP = 2.0, 0.9        # 色标宽、色标与方阵间距（mm）


def main() -> None:
    S.setup()
    df = pd.read_csv(DATA / "literature_training_set_476.csv", encoding="utf-8-sig")
    corr = df[F].corr().values

    fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM), dpi=S.DPI)
    ax = fig.add_axes([0.1, 0.1, 0.6, 0.6])
    cax = fig.add_axes([0.8, 0.1, 0.03, 0.6])

    norm = PowerNorm(gamma=0.72, vmin=-1.0, vmax=1.0)
    im = ax.imshow(corr, cmap=S.cmap_div(), norm=norm, interpolation="nearest")

    n = len(F)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color=S.GRID, linewidth=0.55, alpha=0.9)
    ax.tick_params(which="minor", length=0)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    # 顶部（靠轴一侧）对齐，字宽不可能完全一致：'pH'『ΔT』天生窄。
    # 之前用空格补到等宽是把不可见空白垫在底部，字形照样参差，反而多占 1.6 mm。
    ax.set_xticklabels([SHORT[c] for c in F],
                       rotation=90, ha="right", rotation_mode="anchor", fontsize=5.0)
    ax.set_yticklabels([SHORT[c] for c in F], fontsize=5.0)
    ax.tick_params(axis="x", length=0, pad=1.6)
    ax.tick_params(axis="y", length=0, pad=1.8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((-0.5, -0.5), n, n, fill=False,
                           edgecolor=S.FRAME, linewidth=0.7, zorder=3))

    cb = fig.colorbar(im, cax=cax, ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\u2212")))
    cb.ax.tick_params(labelsize=5.0, length=1.8, width=0.6, pad=1.2)
    cb.set_label("r", fontsize=5.6, rotation=0, labelpad=3.5)
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor(S.FRAME)

    def place(m: dict) -> None:
        avail_w = W_MM - m["left"] - m["right"]
        avail_h = H_MM - m["bottom"] - m["top"]
        side = max(1.0, min(avail_w, avail_h))
        x0 = m["left"] + (avail_w - side) / 2
        y0 = m["bottom"] + (avail_h - side) / 2
        ax.set_position([x0 / W_MM, y0 / H_MM, side / W_MM, side / H_MM])
        cax.set_position([(x0 + side + CB_GAP) / W_MM, y0 / H_MM,
                          CB_W / W_MM, side / H_MM])

    S.auto_margins(fig, place)

    tw, th = S.save_fixed(
        fig, OUT / "A1_Feature_correlations.png", W_MM, H_MM,
        editable_svg=OUT / "A1_Feature_correlations_editable.svg",
        outline_svg=OUT / "A1_Feature_correlations_outline.svg",
    )
    plt.close(fig)

    print(f"A1  {tw} x {th} px  =  {tw / 600 * 25.4:.2f} x {th / 600 * 25.4:.2f} mm @600dpi")
    print(f"    r 范围 {corr.min():+.3f} ~ {corr.max():+.3f}   n={len(df)}")
    for p in sorted(OUT.glob("A1_*")):
        print(f"    -> {p.name}  {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
