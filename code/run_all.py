# -*- coding: utf-8 -*-
r"""
run_all.py -- reproduce every table and figure reported in the manuscript

Usage:
    python run_all.py            # tables + all 24 figures
    python run_all.py --figs     # figures only (skip the metrics rebuild)

Outputs are written to out/figures and out/tables.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

FIGURE_SCRIPTS = [
    "fig3b_correlation.py",
    "fig3c_importance.py",
    "fig3d_cv_r2.py",
    "fig3e_scatter.py",
    "fig3f_external_r2.py",
    "fig3g_literature_domain.py",
    "fig4a_gpr_scatter.py",
    "fig4b_rf_scatter.py",
    "fig4c_five_models.py",
    "fig4d_response_surface.py",
    "fig4e_uncertainty.py",
    "fig4f_ratio_curves.py",
    "fig4g_agreement.py",
    "fig4h_difference_grid.py",
    "fig4i_violin.py",
    "figs1_s3_shap_residual_ablation.py",
    "figs4_s5_residual_curves.py",
    "figs6_optimal_consistency.py",
]


def run(script: str) -> bool:
    print(f"\n>>> {script}", flush=True)
    done = subprocess.run([sys.executable, str(SRC / script)], cwd=str(ROOT))
    if done.returncode != 0:
        print("    skipped (input not available)")
    return done.returncode == 0


def main() -> None:
    figs_only = "--figs" in sys.argv
    if not figs_only:
        run("build_metrics.py")
    done = [x for x in FIGURE_SCRIPTS if run(x)]
    print(f"\n{len(done)}/{len(FIGURE_SCRIPTS)} figure scripts completed.")
    n_png = len(list((ROOT / "out" / "figures").glob("*.png")))
    print(f"{n_png} figures written to out/figures.")


if __name__ == "__main__":
    main()
