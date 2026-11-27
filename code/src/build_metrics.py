# -*- coding: utf-8 -*-
r"""
build_metrics.py -- Rebuild the derived tables

Reads the two training sets in data/ and recomputes, into out/tables/:
    model_metrics.csv   external validation and 5-fold CV metrics of the six
                             general-model regressors
    applicability_domain.csv         training-domain bounds of the six condition features
    model_predictions_168.csv       general-model and experimental-model predictions for
                             the same 168 conditions

The CSVs shipped in data/ are the values used in the manuscript; this script is
provided so that those numbers can be independently regenerated.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
if not (DATA / "experimental_training_set_168.csv").exists():
    raise SystemExit(
        "Required input not found: data/experimental_training_set_168.csv")

OUT = ROOT / "out" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

F = ["coordination_number", "ligand_mw", "phenolic_oh_count", "ligand_logp", "ligand_tpsa",
     "metal_valence", "metal_ligand_ratio", "ph", "total_concentration_mM", "power_density",
     "time_min", "ambient_temp", "irradiation_dose_J_cm2", "oh_density_per_MW", "tpsa_per_MW",
     "metal_charge_coord", "donor_capacity_index"]
TA = dict(coordination_number=6.0, ligand_mw=1701.2, phenolic_oh_count=25.0,
          ligand_logp=4.838, ligand_tpsa=777.98, metal_valence=3.0)
COND = ["metal_ligand_ratio", "total_concentration_mM", "ph", "power_density", "time_min",
        "ambient_temp"]


def build_ta(df: pd.DataFrame) -> pd.DataFrame:
    """Expand the 168 experimental conditions to the 17-descriptor space."""
    out = pd.DataFrame({c: np.full(len(df), v) for c, v in TA.items()})
    for c in COND:
        out[c] = df[c].values
    out["irradiation_dose_J_cm2"] = out["power_density"] * out["time_min"] * 60
    out["tpsa_per_MW"] = out["ligand_tpsa"] / out["ligand_mw"]
    out["oh_density_per_MW"] = out["phenolic_oh_count"] / out["ligand_mw"]
    out["metal_charge_coord"] = out["metal_valence"] / out["coordination_number"]
    out["donor_capacity_index"] = np.nan
    return out[F]


def six_models() -> dict:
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
                                      random_seed=42, verbose=False, allow_writing_files=False),
    }


def gpr_small() -> Pipeline:
    return Pipeline([("sc", StandardScaler()),
                     ("m", GaussianProcessRegressor(
                         kernel=ConstantKernel(1.0) * Matern([1.0] * 6, nu=2.5)
                         + WhiteKernel(0.01),
                         normalize_y=True, n_restarts_optimizer=3, random_state=42))])


def main() -> None:
    big = pd.read_csv(DATA / "literature_training_set_476.csv", encoding="utf-8-sig")
    loc = pd.read_csv(DATA / "experimental_training_set_168.csv", encoding="utf-8-sig")
    Xb, yb = big[F].fillna(0), big.deltaT_C
    Xt, yt = build_ta(loc).fillna(0), loc.deltaT_C.values
    print(f"literature: {len(big)} records    experimental: {len(loc)} records")

    rows = []
    for name, m in six_models().items():
        oof = cross_val_predict(m, Xb, yb, cv=KFold(5, shuffle=True, random_state=42), n_jobs=1)
        p = m.fit(Xb, yb).predict(Xt)
        rows.append({"model": name,
                     "external_R2": round(r2_score(yt, p), 3),
                     "external_RMSE": round(float(np.sqrt(mean_squared_error(yt, p))), 2),
                     "external_MAE": round(float(mean_absolute_error(yt, p)), 2),
                     "cv_R2": round(r2_score(yb, oof), 3)})
        print(f"  {name:13s} external R2 {rows[-1]['external_R2']:+.3f}   "
              f"CV R2 {rows[-1]['cv_R2']:+.3f}")
    pd.DataFrame(rows).to_csv(OUT / "model_metrics.csv", index=False, encoding="utf-8-sig")

    dom = [{"feature": c, "train_min": big[c].min(), "train_max": big[c].max(),
            "local_min": loc[c].min(), "local_max": loc[c].max()} for c in COND]
    pd.DataFrame(dom).to_csv(OUT / "applicability_domain.csv", index=False, encoding="utf-8-sig")

    xgb = six_models()["XGBoost"].fit(Xb, yb)
    p_big = xgb.predict(Xt)
    X6 = np.column_stack([np.log10(loc.metal_ligand_ratio),
                          np.log10(loc.total_concentration_mM),
                          np.log10(loc.power_density), np.log10(loc.time_min),
                          loc.ph, loc.ambient_temp])
    p_small = cross_val_predict(gpr_small(), X6, loc.deltaT_C.values, cv=GroupKFold(5),
                                groups=loc.batch_id.values, n_jobs=1)
    cache = pd.DataFrame({"ratio": loc.metal_ligand_ratio.values,
                          "conc": loc.total_concentration_mM.values,
                          "measured": loc.deltaT_C.values,
                          "p_big": p_big, "p_small": p_small})
    cache["d"] = cache.p_big - cache.p_small
    cache.to_csv(OUT / "model_predictions_168.csv", index=False, encoding="utf-8-sig")
    print(f"  agreement: bias {cache.d.mean():+.2f} °C, "
          f"mean |delta| {cache.d.abs().mean():.2f} °C")
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
