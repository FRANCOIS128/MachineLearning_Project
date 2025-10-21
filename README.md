## Overview
- Data cleaning and preprocessing
- Correlation analysis (EDA + statistical tests + visualizations)
- Unsupervised clustering (traveler and trip profiling)
- Supervised modeling (mode choice classification, evaluation, and feature importance)

## Project Document Structure
- `datasets/` — Raw CSVs (VISTA Households/Persons/Trips 2023–2024)
- `preprocessed_data/` — Cleaned/encoded/split datasets and metadata 
- `correlation_results/` —  Data Analysis and plots visualizations
- `clustering_results/` — Clustering profiles and plots
- `model_results/` — Model metrics and figures
- `utils/` — Shared helper functions
- Scripts:
  - `data_cleaning.py`
  - `correlation_analysis.py`
  - `clustering_analysis.py`
  - `model_training.py`

## Environment Setup
1) Python 3.10+ recommended.
2) Install dependencies (virtual environment optional):
Quick install:
```bash
pip install -r requirements.txt
```

Optional isolated environment:
```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce the Results
Run the scripts in order. Each script prints progress and writes artifacts to disk.

1) Data cleaning & preprocessing:
```bash
python data_cleaning.py
```
Outputs in `preprocessed_data/`:
- `clean_full_data.csv` (merged clean table)
- `train_data_scaled.csv`, `test_data_scaled.csv`
- `feature_names.csv`, `target_encoding.csv`
- `preprocessing_metadata.csv`, `data_distribution.csv`

2) Correlation analysis:
```bash
python correlation_analysis.py
```
Outputs in `correlation_results/`:
- `numeric_correlations.csv`, `strongest_correlations.csv`
- `income_mode_contingency.csv`, `income_mode_proportions.csv`, `income_mode_statistics.csv`
- `distance_by_mode.csv`, `distance_mode_statistics.csv`, `distance_time_correlation.csv`
- `household_size_trip_frequency.csv`, `hhsize_frequency_correlation.csv`
- Figures: `correlation_heatmap.png`, `income_mode_distribution.png`,
  `distance_by_mode_boxplot.png`, `distance_time_scatter.png`,
  `household_size_trip_frequency.png`, `vehicles_per_capita_by_mode.png`

3) Clustering analysis:
```bash
python clustering_analysis.py
```
Outputs in `clustering_results/`:
- Traveler: `traveler_optimal_clusters.png`, `traveler_clusters_pca.png`,
  `traveler_cluster_profiles.csv`, `traveler_cluster_mode_distribution.csv`,
  `traveler_cluster_features.png`, `traveler_cluster_modes.png`
- Trip: `trip_optimal_clusters.png`, `trip_clusters_pca.png`, `trip_cluster_profiles.csv`

4) Model training & evaluation:
```bash
python model_training.py
```
Outputs in `model_results/`:
- `model_comparison.csv` and per-model `*_classification_report.csv`, `*_confusion_matrix.csv`
- Figures: `model_comparison_overview.png`, `confusion_matrix_best_model.png`,
  `feature_importance_comparison.png`, `per_class_performance.png`

## Documentation
- Full docs live in `docs/`:
  - Start at `docs/index.md`
  - API reference for utils in `docs/api/`
  - Script guides in `docs/scripts/`

## Notes
- Random seeds are fixed where applicable (e.g., `random_state=42`).
- We use GenAI(chatGPT Claude) for plot graph and generating log of our program, and some of the notes
