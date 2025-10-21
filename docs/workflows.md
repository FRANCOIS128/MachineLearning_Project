# Workflows

This page provides common workflows, with command snippets and expected outputs.

## End-to-end pipeline

```bash
# 1) Clean and preprocess the raw data
python data_cleaning.py

# 2) Run correlation analysis
python correlation_analysis.py

# 3) Perform clustering analyses
python clustering_analysis.py

# 4) Train and evaluate predictive models
python model_training.py
```

Expected outputs:
- Clean data and metadata in `preprocessed_data/`
- Correlation CSVs and plots in `correlation_results/`
- Clustering profiles and plots in `clustering_results/`
- Model metrics and figures in `model_results/`

## Re-running after data updates
- Re-run `data_cleaning.py` to regenerate `preprocessed_data/`
- Then re-run analyses that depend on it (`correlation_analysis.py`, `model_training.py`)

## Troubleshooting
- Ensure the CSVs are present in `datasets/`
- Use Python 3.10+ and `pip install -r requirements.txt`
- If plots are empty, check filters (e.g., travel mode categories) and CSV column names
