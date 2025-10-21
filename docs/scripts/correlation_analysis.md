# correlation_analysis.py

Perform correlation and association analyses with visualizations.

## Usage
```bash
python correlation_analysis.py
```

## Prerequisites
- Run `data_cleaning.py` first to generate `preprocessed_data/clean_full_data.csv`

## Outputs (correlation_results/)
- `numeric_correlations.csv`, `numeric_pairwise_counts.csv`
- `strongest_correlations.csv`
- `mutual_information_with_mode.csv`, `mutual_information_top_features.png`
- `income_mode_contingency.csv`, `income_mode_proportions.csv`, `income_mode_statistics.csv`
- `distance_by_mode.csv`, `distance_mode_statistics.csv`
- Figures: `correlation_heatmap.png`, `income_mode_distribution.png`, `distance_by_mode_boxplot.png`, `distance_time_scatter.png`

## Notes
- Uses pairwise-complete Pearson correlations with a minimum sample threshold
- Computes mutual information for categorical/numeric features vs `travel_mode`
- ANOVA compares distance across modes; chi-square tests income vs mode
