[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24587996.svg)](https://doi.org/10.5281/zenodo.24587996)
# Open data and code — machine learning analysis of Fe–TA photothermal systems

This archive contains the curated datasets, the derived result tables and the
Python code for the two-tier machine-learning analysis described in the manuscript.

```
.
├── README.md
├── data/                          six CSV tables
│   ├── literature_training_set_476.csv
│   ├── model_metrics.csv
│   ├── applicability_domain.csv
│   ├── model_predictions_168.csv
│   ├── response_surface_grid.csv
│   └── optimal_conditions.csv
└── code/                          analysis and figure scripts
    ├── README.md
    ├── requirements.txt
    ├── LICENSE
    ├── run_all.py
    ├── data/                      the same tables, used by the scripts
    └── src/                       21 Python scripts
```

---

## Data files

### `literature_training_set_476.csv` — 476 rows × 20 columns

Training set of the general model, compiled from the literature.

| Group | Columns | Unit |
|---|---|---|
| Material descriptors | `coordination_number`, `ligand_mw`, `phenolic_oh_count`, `ligand_logp`, `ligand_tpsa`, `metal_valence` | g/mol, Å² for `ligand_mw`, `ligand_tpsa`; others dimensionless |
| Operating conditions | `metal_ligand_ratio`, `ph`, `total_concentration_mM`, `power_density`, `time_min`, `ambient_temp` | mol/mol, mM, W/cm², min, °C |
| Derived quantities | `irradiation_dose_J_cm2` (= power × time × 60), `oh_density_per_MW`, `tpsa_per_MW`, `metal_charge_coord`, `donor_capacity_index` | J/cm², mol/g, Å²·mol/g, dimensionless |
| Target | `deltaT_C` | °C |
| Metadata | `sample_id`, `system_group` | — |

`system_group` identifies the material system and is used for grouped validation.

### `model_metrics.csv` — 6 rows × 5 columns

Performance of the six regressors of the general model.

| Column | Meaning |
|---|---|
| `model` | regressor name |
| `external_R2`, `external_RMSE`, `external_MAE` | external validation against the 168 experimental conditions |
| `cv_R2` | five-fold cross-validation within the literature set |

### `applicability_domain.csv` — 6 rows × 5 columns

Bounds of the six operating variables.

| Column | Meaning |
|---|---|
| `feature` | variable name |
| `train_min`, `train_max` | range covered by the literature training set |
| `local_min`, `local_max` | range explored for the Fe–TA system |

### `model_predictions_168.csv` — 168 rows × 5 columns

Predictions of both models at the same 168 conditions.

| Column | Meaning |
|---|---|
| `ratio`, `conc` | Fe/TA ratio (mol/mol) and total concentration (mM) of the condition |
| `p_big` | general-model prediction (°C) |
| `p_small` | experimental-model prediction (°C) |
| `d` | signed difference, `p_big − p_small` (°C) |

### `response_surface_grid.csv` — 2400 rows × 8 columns

Response surface of the experimental model at fixed power, time, pH and temperature
(2 W/cm², 10 min, pH 7, 25 °C). 60 ratios × 40 concentrations.

| Column | Meaning |
|---|---|
| `metal_ligand_ratio`, `total_concentration_mM` | grid coordinates |
| `power_density`, `time_min`, `ph`, `ambient_temp` | fixed at 2.0, 10.0, 7.0, 25.0 |
| `predicted_deltaT_C` | predicted temperature rise (°C) |
| `predicted_sigma_C` | predictive standard deviation (°C) |

### `optimal_conditions.csv` — 1 row × 12 columns

The optimum located on the response surface.

| Column | Meaning |
|---|---|
| `metal_ligand_ratio`, `total_concentration_mM` | 2.12 and 43.4 mM |
| `c_Fe_mM`, `c_TA_mM` | concentrations of the two components |
| `power_density_W_cm2`, `time_min`, `ph`, `ambient_temp_C` | operating conditions |
| `predicted_deltaT_C`, `predicted_sigma_C` | predicted temperature rise and its uncertainty |
| `ci90_low_C`, `ci90_high_C` | 90% confidence interval |

---

## Code

See `code/README.md` for the script-by-script description.

Quick start:

```bash
cd code
pip install -r requirements.txt
python src/fig3b_correlation.py       # single figure
python run_all.py                     # all scripts
```

Every script reads its inputs from `code/data/` and writes PNG and SVG files to
`code/out/figures/`.

---

## Requirements

Python 3.10 or later with NumPy, pandas, SciPy, scikit-learn, XGBoost, CatBoost
and Matplotlib. Exact versions are listed in `code/requirements.txt`.

---

## How to cite

If you use these data or code, please cite the archived release:

> DOI: [10.5281/zenodo.24587996](https://doi.org/10.5281/zenodo.24587996)

and the associated manuscript.

---

## License

MIT — see `code/LICENSE`.
