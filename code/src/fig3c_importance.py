# -*- coding: utf-8 -*-
r"""
fig3c_importance.py -- Figure 3c - feature importance

XGBoost gain-based importance ranking of the 17 descriptors.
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
from matplotlib.colors import LinearSegmentedColormap
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S

OUT = ROOT / "out" / "figures"
DATA = ROOT / "data"

F = ["coordination_number", "ligand_mw", "phenolic_oh_count", "ligand_logp", "ligand_tpsa",
     "metal_valence", "metal_ligand_ratio", "ph", "total_concentration_mM", "power_density",
     "time_min", "ambient_temp", "irradiation_dose_J_cm2", "oh_density_per_MW", "tpsa_per_MW",
     "metal_charge_coord", "donor_capacity_index"]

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
}

RAMP = LinearSegmentedColormap.from_list(
    "a4_ramp", ["#75B6D9", "#4E9BCE", "#2A7FBE", "#0F5FA8", "#08336E"])   # 浅 → 深
W_MM, H_MM = S.SIZE_MM["A4"]


def main() -> None:
    S.setup()
    df = pd.read_csv(DATA / "literature_training_set_476.csv", encoding="utf-8-sig")
    model = XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=5,
                         subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                         objective="reg:squarederror", random_state=42,
                         n_jobs=4, verbosity=0).fit(df[F].fillna(0), df.deltaT_C)
    gain = pd.Series(model.get_booster().get_score(importance_type="gain"))
    imp = gain.reindex(F).fillna(0).sort_values(ascending=True)

    vals = imp.to_numpy()
    labels = [SHORT[k] for k in imp.index]
    t = (vals - vals.min()) / max(vals.max() - vals.min(), 1e-9)
    colors = [RAMP(0.06 + 0.94 * v) for v in t]

    fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM), dpi=S.DPI)
    ax = fig.add_axes([0.2, 0.1, 0.7, 0.8])

    pos = np.arange(len(vals))
    ax.barh(pos, vals, height=0.65, color=colors, edgecolor="none", zorder=3)
    for y, v in zip(pos, vals):
        ax.text(v + vals.max() * 0.012, y, f"{v:.0f}", va="center", ha="left",
                fontsize=4.6, color=S.INK_LIGHT, zorder=4)

    ax.set_yticks(pos)
    ax.set_yticklabels(labels, fontsize=5.0)
    ax.set_ylim(-0.7, len(vals) - 0.3)
    ax.set_xlim(0, vals.max() * 1.12)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_xticklabels(["0", "50", "100", "150", "200"], fontsize=5.2)
    ax.set_xlabel("Feature importance (gain)", fontsize=5.6, labelpad=3.0)
    ax.tick_params(axis="y", length=0, pad=2.2)
    ax.tick_params(axis="x", top=False, length=2.0, width=0.6, pad=1.8)
    ax.grid(axis="x", color=S.FRAME, linewidth=0.55, alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    # 四边框线补齐，上/右不挂刻度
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
        fig, OUT / "A4_Feature_importance.png", W_MM, H_MM,
        editable_svg=OUT / "A4_Feature_importance_editable.svg",
        outline_svg=OUT / "A4_Feature_importance_outline.svg",
    )
    plt.close(fig)

    print(f"A4  {tw} x {th} px  =  {tw / 600 * 25.4:.2f} x {th / 600 * 25.4:.2f} mm @600dpi")
    print("    排序（自下而上）：", ", ".join(f"{k}={v:.0f}"
                                          for k, v in sorted(imp.items(), key=lambda x: x[1])))
    for p in sorted(OUT.glob("A4_*")):
        print(f"    -> {p.name}  {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
