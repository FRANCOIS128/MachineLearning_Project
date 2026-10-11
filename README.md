# 🚗 VISTA Travel Mode Prediction

> Predicting how Melbourne residents travel — **Car, Public Transport, Walking, or Cycling** — from household, demographic and trip attributes, using the Victorian Integrated Survey of Travel and Activity (VISTA 2023–24).

![CI](https://github.com/FRANCOIS128/vista-travel-mode-prediction/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)

An end-to-end machine-learning pipeline on ~24,000 real trips: data cleaning and merging, feature engineering, model training and comparison, SHAP explainability, and an interactive Streamlit demo. Understanding travel-mode choice supports transport planning and decarbonisation — which households can shift away from cars, where public-transport investment pays off, and how demographics shape behaviour.


---

## 📈 Results

The best model is **XGBoost**, trained with class-balanced weighting and validated with stratified 5-fold cross-validation. On the held-out test set:

| Metric | Score |
|---|---:|
| Accuracy | 0.80 |
| Balanced accuracy | 0.75 |
| Macro-F1 | 0.61 |

Because Cars make up ~78% of trips, raw accuracy is misleading, so **macro-F1 / balanced accuracy** are the headline metrics. Class-balanced weighting substantially improves recall on the rare modes:

| Travel mode | Precision | Recall | F1 |
|---|---:|---:|---:|
| Car | 0.96 | 0.79 | 0.87 |
| Walking | 0.62 | 0.88 | 0.73 |
| Public Transport | 0.33 | 0.73 | 0.46 |
| Cycling | 0.28 | 0.60 | 0.38 |

<p align="center">
  <img src="artifacts/figures/pretrip_confusion_matrix.png" width="48%"/>
  <img src="artifacts/figures/pretrip_per_class.png" width="48%"/>
</p>

## 🏁 Model comparison

Logistic Regression, Random Forest and XGBoost are compared on the same preprocessing pipeline. XGBoost wins on macro-F1; Logistic Regression is a solid, interpretable baseline.

![Model comparison](artifacts/figures/pretrip_model_comparison.png)

## 🧠 What drives the prediction (SHAP)

Global SHAP importance shows trip distance dominates, followed by vehicle ownership, sex, trip purpose and departure time — all intuitive, planning-relevant drivers.

![SHAP importance](artifacts/figures/pretrip_shap_importance.png)

## 🖥️ Interactive demo

A Streamlit app lets you describe a traveller + trip and get a live prediction with class probabilities and a per-prediction SHAP explanation:

```bash
streamlit run app/streamlit_app.py
```

---

## 🔬 Methodology highlights

- **Feature engineering** — merges household / person / trip tables; engineers vehicles-per-capita and time-of-day period; maps raw link modes to four target classes.
- **Leakage-safe preprocessing** — imputation, scaling and one-hot encoding live inside a scikit-learn `Pipeline`, fit on training folds only.
- **Imbalance handling** — class-balanced weighting; macro-F1 and balanced accuracy as primary metrics.
- **Honest validation** — stratified 5-fold cross-validation alongside held-out test metrics.
- **Model comparison** — Logistic Regression vs Random Forest vs XGBoost.
- **Interpretability** — SHAP for global drivers and per-prediction explanations.
- **Reproducibility & engineering** — fixed seeds, CLI, unit/integration tests, CI.

### Feature availability (avoiding optimistic results)

Trip *durations* (`triptime` / `travtime`) are only known **after** the mode is chosen, so the pipeline supports feature sets grouped by when information is available — `profile` (who the traveller is), `pretrip` (everything knowable before the trip, the default), and `all` (adds realised durations). The reported results use the realistic `pretrip` set; the `all` set scores higher but relies on post-hoc information, so it is kept only as a reference baseline.

| Feature set | Accuracy | Balanced Acc. | Macro-F1 |
|---|---:|---:|---:|
| `profile` | 0.66 | 0.68 | 0.47 |
| `pretrip` *(reported)* | 0.80 | 0.75 | 0.61 |
| `all` *(reference)* | 0.93 | 0.86 | 0.79 |

## 🗂️ Project structure

```
.
├── src/travel_mode/          # Installable, tested pipeline
│   ├── config.py             # Paths + feature groups
│   ├── data.py               # Load/merge raw VISTA tables + feature engineering
│   ├── preprocessing.py      # ColumnTransformer (impute / scale / one-hot)
│   ├── modeling.py           # Imbalance-aware LR / RF / XGBoost
│   ├── evaluate.py           # Macro-F1 / balanced-accuracy metrics + figures
│   ├── explain.py            # SHAP global importance
│   └── train.py              # CLI orchestrator (CV, model selection, persistence)
├── app/streamlit_app.py      # Interactive prediction demo
├── tests/                    # pytest unit + integration tests
├── artifacts/                # Generated models, metrics, figures
├── datasets/                 # Raw VISTA CSVs
├── .github/workflows/ci.yml  # CI: install + tests on 3.11 / 3.12
└── requirements.txt
```

> `data_cleaning.py`, `correlation_analysis.py`, `clustering_analysis.py` and
> `model_training.py` are the original coursework scripts, kept for provenance.
> The `src/` package is the refactored, production-style pipeline.

## 🚀 Quickstart

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Train (default = the realistic 'pretrip' feature set)
python -m src.travel_mode.train --feature-set pretrip

# 3. Explainability
python -m src.travel_mode.explain --feature-set pretrip

# 4. Launch the interactive demo
streamlit run app/streamlit_app.py

# 5. Run the test suite
pytest
```

Compare all feature sets: `python -m src.travel_mode.train --experiment`.
Rebuild the clean table from raw CSVs: add `--rebuild`.

## 📊 Data

VISTA 2023–24 (Victorian Government open data): household, person and trip tables, merged on household/person IDs to ~24k trips across four travel modes. See `descriptions/` for the official data dictionaries.

## 🧪 Tech stack

`Python` · `pandas` · `scikit-learn` · `XGBoost` · `SHAP` · `Streamlit` · `matplotlib` / `seaborn` · `pytest` · `GitHub Actions`

## 🔭 Limitations & future work

- Geography (origin/destination LGA) is not yet used; spatial features and accessibility-to-PT measures would likely help public-transport recall.
- Survey weights (`trippoststratweight`) are ignored; incorporating them would make estimates population-representative.
- Probability calibration and a cost-sensitive decision layer would suit real planning use.
