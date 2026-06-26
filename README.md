# 🚗 VISTA Travel Mode Prediction

> Predicting how Melbourne residents travel — **Car, Public Transport, Walking, or Cycling** — from household, demographic and trip-context attributes, using the Victorian Integrated Survey of Travel and Activity (VISTA 2023–24).

![CI](https://github.com/USER/REPO/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)

An end-to-end, **leakage-aware** machine-learning pipeline on ~24,000 real trips. The project's headline contribution is methodological: it shows that a naïve model reaches **93% accuracy by cheating**, and quantifies the *honest* performance once that leakage is removed and class imbalance is handled properly.

---

## 🎯 Why this matters

Understanding mode choice is central to transport planning and decarbonisation: which households can be nudged out of cars, where public transport investment pays off, and how the built environment shapes behaviour. A model is only useful for planning if it predicts mode from information available *before* the trip is taken.

## 🔑 Key finding: accuracy can lie

The trips dataset contains `triptime` and `travtime` — the *realised duration* of each trip. These are only known **after** the mode is chosen (a 2 km, 25-minute trip is "obviously" walking). Training on them inflates accuracy but teaches the model nothing transferable.

I split features into three groups by **when the information becomes available** and ran an ablation:

| Feature set | What it knows | Accuracy | Balanced Acc. | **Macro-F1** |
|---|---|---:|---:|---:|
| `profile` | Household + demographics only | 0.66 | 0.68 | 0.47 |
| `pretrip` | + a-priori trip context (purpose, time, distance) — **realistic** | 0.80 | 0.75 | **0.61** |
| `all` | + realised trip durations — **leakage** | 0.93 | 0.86 | 0.79 |

![Feature set comparison](artifacts/figures/feature_set_comparison.png)

**Takeaway:** the eye-catching ~93% accuracy is largely an artefact of leakage. The defensible, deployable model (`pretrip`) achieves **0.61 macro-F1** — a much more honest number, and the one I'd report to a transport-planning stakeholder.

## ⚖️ Handling class imbalance

Cars make up ~78% of trips, so raw accuracy is misleading. Using `class_weight="balanced"` (and balanced sample weights for XGBoost) and reporting **macro-F1 / balanced accuracy** as headline metrics dramatically lifts minority-class recall:

| Mode (pretrip model) | Recall (this project) | Recall (naïve baseline) |
|---|---:|---:|
| Cycling | **0.60** | 0.21 |
| Public Transport | **0.73** | 0.72 |
| Walking | 0.88 | 0.93 |

<p align="center">
  <img src="artifacts/figures/pretrip_confusion_matrix.png" width="48%"/>
  <img src="artifacts/figures/pretrip_per_class.png" width="48%"/>
</p>

## 🏁 Model comparison

Across every feature set, **XGBoost** wins on macro-F1, with cross-validation confirming the held-out test results (low variance across folds). Logistic Regression is a respectable, interpretable baseline.

![Model comparison (pretrip)](artifacts/figures/pretrip_model_comparison.png)

## 🧠 Explainability (SHAP)

Global SHAP importance for the realistic `pretrip` model shows distance dominates, followed by vehicle ownership, sex, trip purpose and departure time — all intuitive, planning-relevant drivers.

![SHAP importance](artifacts/figures/pretrip_shap_importance.png)

## 🖥️ Interactive demo

A Streamlit app lets you describe a traveller + trip and get a live prediction with class probabilities and a per-prediction SHAP explanation. Run it locally with:

```bash
streamlit run app/streamlit_app.py
```

---

## 🗂️ Project structure

```
.
├── src/travel_mode/          # Installable, tested pipeline
│   ├── config.py             # Paths + leakage-aware feature groups
│   ├── data.py               # Load/merge raw VISTA tables + feature engineering
│   ├── preprocessing.py      # Leakage-safe ColumnTransformer (impute/scale/one-hot)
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

# 2. Reproduce the full leakage ablation (trains profile / pretrip / all)
python -m src.travel_mode.train --experiment

# 3. Explainability for the realistic model
python -m src.travel_mode.explain --feature-set pretrip

# 4. Launch the interactive demo
streamlit run app/streamlit_app.py

# 5. Run the test suite
pytest
```

Train a single feature set: `python -m src.travel_mode.train --feature-set pretrip`.
Rebuild the clean table from raw CSVs: add `--rebuild`.

## 🔬 Methodology highlights

- **Leakage-aware feature design** — features grouped by information availability; ablation quantifies the cost of removing leakage.
- **No-leakage preprocessing** — all imputation/scaling/encoding live inside a scikit-learn `Pipeline`, fit only on training folds.
- **Imbalance handling** — class-balanced weighting; macro-F1 and balanced accuracy as primary metrics.
- **Honest validation** — stratified 5-fold cross-validation reported alongside held-out test metrics.
- **Model comparison** — Logistic Regression vs Random Forest vs XGBoost.
- **Interpretability** — SHAP for global drivers and per-prediction explanations.
- **Reproducibility & engineering** — fixed seeds, CLI, unit/integration tests, CI.

## 📊 Data

VISTA 2023–24 (Victorian Government open data): household, person and trip tables, merged on household/person IDs to ~24k trips across four travel modes. See `descriptions/` for the official data dictionaries.

## 🧪 Tech stack

`Python` · `pandas` · `scikit-learn` · `XGBoost` · `SHAP` · `Streamlit` · `matplotlib` / `seaborn` · `pytest` · `GitHub Actions`

## 🔭 Limitations & future work

- Geography (origin/destination LGA) is not yet used; spatial features and accessibility-to-PT measures would likely help public-transport recall.
- Survey weights (`trippoststratweight`) are ignored; incorporating them would make estimates population-representative.
- Probability calibration and a cost-sensitive decision layer would suit real planning use.
