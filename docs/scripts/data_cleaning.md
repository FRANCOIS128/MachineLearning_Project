# data_cleaning.py

Clean, merge, engineer features, encode, split, and scale data for downstream analyses.

## Usage
```bash
python data_cleaning.py
```

## Inputs
- CSVs in `datasets/`: households, persons, trips

## Outputs
- `preprocessed_data/clean_full_data.csv`
- `preprocessed_data/train_data_scaled.csv`
- `preprocessed_data/test_data_scaled.csv`
- `preprocessed_data/feature_names.csv`
- `preprocessed_data/target_encoding.csv`
- `preprocessed_data/preprocessing_metadata.csv`
- `preprocessed_data/data_distribution.csv`

## Key Steps
- Standardize column names (`utils.data.clean_columns`)
- Create `travel_mode`, `veh_per_capita`, `time_period`
- Handle missing values (median/mode) and type coercion
- One-hot encoding for categoricals, label encoding for target
- Train/test split and scaling
