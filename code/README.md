# Code

Python code that reproduces every reported value and every figure of the
machine-learning analysis.

```
code/
├── README.md
├── requirements.txt
├── LICENSE
├── run_all.py
├── data/                  input tables (same files as ../data)
├── src/                   21 scripts
└── out/                   created on first run
    ├── figures/           PNG + SVG
    └── tables/            regenerated metrics
```

---

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```

Tested with Python 3.13 and the package versions pinned in `requirements.txt`.

---

## Running

```bash
python run_all.py               # all scripts, in order
python run_all.py --figs        # figures only
python src/fig3b_correlation.py # one script
```

All outputs go to `out/`. The scripts never modify anything in `data/`.

---

## `src/` contents

| Script | Output |
|---|---|
| `style.py` | shared figure style (palette, fonts, canvas sizes, SVG export) |
| `build_metrics.py` | regenerates the derived tables into `out/tables/` |
| `pred_cache.py` | loader for `data/model_predictions_168.csv` |
| `fig3b_correlation.py` | Figure 3b — descriptor correlation matrix |
| `fig3c_importance.py` | Figure 3c — feature importance |
| `fig3d_cv_r2.py` | Figure 3d — cross-validated R² of six regressors |
| `fig3e_scatter.py` | Figure 3e1–e6 — predicted vs measured, six regressors |
| `fig3f_external_r2.py` | Figure 3f — external validation R² |
| `fig3g_literature_domain.py` | Figure 3g1–g2 — literature positioning and applicability domain |
| `fig4a_gpr_scatter.py` | Figure 4a — GPR predicted vs measured |
| `fig4b_rf_scatter.py` | Figure 4b — random-forest predicted vs measured |
| `fig4c_five_models.py` | Figure 4c — experimental-model comparison |
| `fig4d_response_surface.py` | Figure 4d — two-dimensional response surface |
| `fig4e_uncertainty.py` | Figure 4e — predictive uncertainty map |
| `fig4f_ratio_curves.py` | Figure 4f — ratio response curves |
| `fig4g_agreement.py` | Figure 4g — agreement between the two models |
| `fig4h_difference_grid.py` | Figure 4h — signed difference across the parameter plane |
| `fig4i_violin.py` | Figure 4i — difference distribution by concentration |
| `figs1_s3_shap_residual_ablation.py` | Figures S1–S3 |
| `figs4_s5_residual_curves.py` | Figures S4–S5 |
| `figs6_optimal_consistency.py` | Figure S6 |

---

## Inputs

| File in `data/` | Used by |
|---|---|
| `literature_training_set_476.csv` | `build_metrics.py`, `fig3b`, `fig3c`, `fig3e`, `fig3g`, `figs1_s3` |
| `model_metrics.csv` | `fig3d`, `fig3f` |
| `applicability_domain.csv` | `fig3g` |
| `model_predictions_168.csv` | `fig4g`, `fig4h`, `fig4i` |
| `literature_efficiency_488.csv` | `fig3g` |

---

## Conventions

* Random seeds are fixed at 42 throughout.
* Figures are produced at 600 dpi on a fixed canvas and exported as PNG plus two
  SVG variants: `_editable` (text preserved) and `_outline` (text as paths).
* The general model is validated by five-fold cross-validation within the
  literature set and by external validation on the experimental conditions.
* The experimental model is validated by five-fold cross-validation with folds
  constrained by synthesis batch.

---

## License

MIT — see `LICENSE`.
