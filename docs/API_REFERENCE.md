# API Reference

This document provides comprehensive documentation for all public APIs, functions, and utilities in the VISTA Travel Behavior Analysis project.

## Table of Contents

- [Utility Modules](#utility-modules)
  - [utils.aggregations](#utilsaggregations)
  - [utils.data](#utilsdata)
  - [utils.features](#utilsfeatures)
  - [utils.io](#utilsio)
  - [utils.print_seperate_line](#utilsprint_seperate_line)
- [Main Scripts](#main-scripts)
  - [data_cleaning.py](#data_cleaningpy)
  - [correlation_analysis.py](#correlation_analysispy)
  - [clustering_analysis.py](#clustering_analysispy)
  - [model_training.py](#model_trainingpy)

---

## Utility Modules

### utils.aggregations

Functions for data aggregation operations.

#### `add_trip_count(df, id_col='persid', out_col='trip_count')`

Adds a trip count column to a DataFrame by counting occurrences of each ID.

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame containing trip data
- `id_col` (str, optional): Column name to group by for counting. Default: 'persid'
- `out_col` (str, optional): Name of the output column. Default: 'trip_count'

**Returns:**
- `pd.DataFrame`: DataFrame with added trip count column

**Example:**
```python
import pandas as pd
from utils.aggregations import add_trip_count

# Sample data
data = pd.DataFrame({
    'persid': ['P001', 'P001', 'P002', 'P001', 'P002'],
    'trip_data': ['A', 'B', 'C', 'D', 'E']
})

# Add trip count
result = add_trip_count(data)
print(result)
#   persid trip_data  trip_count
# 0   P001         A           3
# 1   P001         B           3
# 2   P002         C           2
# 3   P001         D           3
# 4   P002         E           2
```

**Use Cases:**
- Analyzing travel frequency per person
- Creating person-level aggregations
- Preparing data for clustering analysis

---

### utils.data

Data cleaning and preprocessing utilities.

#### `clean_columns(df)`

Standardizes DataFrame column names by stripping whitespace, converting to lowercase, and replacing spaces with underscores.

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame with potentially messy column names

**Returns:**
- `pd.DataFrame`: DataFrame with cleaned column names

**Example:**
```python
import pandas as pd
from utils.data import clean_columns

# Sample data with messy column names
data = pd.DataFrame({
    ' Person ID ': [1, 2, 3],
    'Travel Mode': ['Car', 'Bus', 'Walk'],
    'Trip Distance (km) ': [5.2, 3.1, 1.5]
})

# Clean column names
cleaned = clean_columns(data)
print(cleaned.columns.tolist())
# ['person_id', 'travel_mode', 'trip_distance_(km)']
```

#### `ensure_numeric(df, columns)`

Converts specified columns to numeric data type, coercing errors to NaN.

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame
- `columns` (list): List of column names to convert to numeric

**Returns:**
- `pd.DataFrame`: DataFrame with specified columns converted to numeric

**Example:**
```python
import pandas as pd
from utils.data import ensure_numeric

# Sample data with mixed types
data = pd.DataFrame({
    'distance': ['5.2', '3.1', 'invalid', '2.8'],
    'time': ['30', '45', '25', 'missing'],
    'mode': ['Car', 'Bus', 'Walk', 'Bike']
})

# Convert to numeric
numeric_cols = ['distance', 'time']
result = ensure_numeric(data, numeric_cols)
print(result.dtypes)
# distance    float64
# time        float64
# mode         object
```

**Use Cases:**
- Data type standardization
- Preparing data for statistical analysis
- Handling mixed-type columns from CSV imports

---

### utils.features

Feature engineering and transformation utilities.

#### `categorize_mode(mode)`

Categorizes transportation modes into standardized categories.

**Parameters:**
- `mode` (str or pd.Series): Transportation mode description

**Returns:**
- `str`: Standardized mode category ('Car', 'Public Transport', 'Walking', 'Cycling', 'Other')

**Example:**
```python
from utils.features import categorize_mode

# Single mode
result = categorize_mode("Private Vehicle")
print(result)  # "Car"

# Multiple modes
modes = ["Bus", "Walking", "Bicycle", "Train", "Unknown"]
results = [categorize_mode(mode) for mode in modes]
print(results)
# ['Public Transport', 'Walking', 'Cycling', 'Public Transport', 'Other']
```

**Mapping Rules:**
- **Car**: Contains "vehicle", "car"
- **Public Transport**: Contains "train", "tram", "bus", "public"
- **Walking**: Contains "walk", "pedestrian"
- **Cycling**: Contains "bicycle", "bike", "cycling"
- **Other**: All other modes or NaN values

#### `categorize_time(hour)`

Categorizes time of day into peak and off-peak periods.

**Parameters:**
- `hour` (int or float): Hour of day (0-23)

**Returns:**
- `str`: Time period category ('MorningPeak', 'EveningPeak', 'OffPeak')

**Example:**
```python
from utils.features import categorize_time

# Test different hours
hours = [7, 12, 17, 22]
periods = [categorize_time(h) for h in hours]
print(periods)
# ['MorningPeak', 'OffPeak', 'EveningPeak', 'OffPeak']
```

**Time Period Definitions:**
- **MorningPeak**: 6:00-9:00 (inclusive)
- **EveningPeak**: 16:00-19:00 (inclusive)
- **OffPeak**: All other hours

#### `add_vehicle_per_capita(df)`

Calculates vehicles per capita by dividing total vehicles by household size.

**Parameters:**
- `df` (pd.DataFrame): DataFrame containing 'hhsize' and 'totalvehs' columns

**Returns:**
- `pd.DataFrame`: DataFrame with added 'veh_per_capita' column

**Example:**
```python
import pandas as pd
from utils.features import add_vehicle_per_capita

# Sample household data
data = pd.DataFrame({
    'hhid': ['H001', 'H002', 'H003'],
    'hhsize': [4, 2, 1],
    'totalvehs': [2, 1, 0]
})

# Calculate vehicles per capita
result = add_vehicle_per_capita(data)
print(result)
#   hhid  hhsize  totalvehs  veh_per_capita
# 0  H001       4          2            0.50
# 1  H002       2          1            0.50
# 2  H003       1          0            0.00
```

**Notes:**
- Handles division by zero by replacing 0 household size with 1
- Useful for analyzing vehicle accessibility and mode choice factors

---

### utils.io

Input/output and directory management utilities.

#### `ensure_dir(path)`

Creates a directory if it doesn't exist and returns the path.

**Parameters:**
- `path` (str): Directory path to create

**Returns:**
- `str`: The same path (guaranteed to exist)

**Example:**
```python
from utils.io import ensure_dir

# Create output directory
output_path = ensure_dir("results/analysis")
print(f"Directory created: {output_path}")
# Directory created: results/analysis
```

#### `get_results_dir(name)`

Convenience function that combines directory creation with naming.

**Parameters:**
- `name` (str): Directory name to create

**Returns:**
- `str`: Path to the created directory

**Example:**
```python
from utils.io import get_results_dir

# Create named results directory
results_path = get_results_dir("clustering_results")
print(f"Results directory: {results_path}")
# Results directory: clustering_results
```

**Use Cases:**
- Setting up output directories for analysis results
- Ensuring file paths exist before saving
- Organizing project outputs

---

### utils.print_seperate_line

Simple utility for console output formatting.

#### `seperate_line()`

Prints a separator line of 80 equal signs for console output formatting.

**Parameters:**
None

**Returns:**
None (prints to console)

**Example:**
```python
from utils.print_seperate_line import seperate_line

print("Starting Analysis")
seperate_line()
print("Data loaded successfully")
seperate_line()
print("Analysis complete")

# Output:
# Starting Analysis
# ================================================================================
# Data loaded successfully
# ================================================================================
# Analysis complete
```

**Use Cases:**
- Formatting console output in analysis scripts
- Creating visual separators in log output
- Improving readability of script execution

---

## Main Scripts

### data_cleaning.py

**Purpose:** Data preprocessing and feature engineering pipeline for VISTA travel data.

**Key Operations:**
1. **Data Loading:** Loads household, person, and trip datasets
2. **Data Merging:** Combines datasets on common keys (hhid, persid)
3. **Feature Engineering:** Creates derived features (travel_mode, veh_per_capita, time_period)
4. **Data Cleaning:** Handles missing values and standardizes data types
5. **Encoding:** One-hot encoding for categorical variables, label encoding for target
6. **Scaling:** StandardScaler normalization for model preparation
7. **Train/Test Split:** 80/20 stratified split with random_state=42

**Input Files:**
- `datasets/household_vista_2023_2024.csv`
- `datasets/person_vista_2023_2024.csv`
- `datasets/trips_vista_2023_2024.csv`

**Output Files:**
- `preprocessed_data/clean_full_data.csv` - Merged clean dataset for EDA
- `preprocessed_data/train_data_scaled.csv` - Scaled training data
- `preprocessed_data/test_data_scaled.csv` - Scaled test data
- `preprocessed_data/feature_names.csv` - Feature metadata
- `preprocessed_data/target_encoding.csv` - Target class mapping
- `preprocessed_data/preprocessing_metadata.csv` - Processing parameters
- `preprocessed_data/data_distribution.csv` - Class distribution summary

**Usage:**
```bash
python data_cleaning.py
```

**Key Features:**
- Filters to 4 main travel modes: Car, Public Transport, Walking, Cycling
- Handles missing values with median (numeric) and mode (categorical) imputation
- Creates comprehensive feature set covering household, demographic, and trip attributes
- Ensures reproducible preprocessing with fixed random seeds

---

### correlation_analysis.py

**Purpose:** Comprehensive correlation and statistical analysis of travel behavior factors.

**Key Analyses:**
1. **Numeric Correlations:** Pearson correlation matrix for continuous variables
2. **Mutual Information:** Non-linear dependency analysis with travel mode
3. **Income-Mode Analysis:** Chi-square test and Cramér's V for categorical associations
4. **Distance-Mode ANOVA:** Statistical testing of distance differences across modes
5. **Household Size-Frequency:** Correlation between household characteristics and travel patterns

**Input Files:**
- `preprocessed_data/clean_full_data.csv`

**Output Files:**
- `correlation_results/numeric_correlations.csv` - Pearson correlation matrix
- `correlation_results/strongest_correlations.csv` - Ranked correlation pairs
- `correlation_results/mutual_information_with_mode.csv` - MI scores with target
- `correlation_results/income_mode_contingency.csv` - Income-mode crosstab
- `correlation_results/income_mode_statistics.csv` - Chi-square test results
- `correlation_results/distance_by_mode.csv` - Distance statistics by mode
- `correlation_results/correlation_heatmap.png` - Correlation visualization
- `correlation_results/income_mode_distribution.png` - Income-mode plot
- `correlation_results/distance_by_mode_boxplot.png` - Distance distribution plot
- `correlation_results/correlation_summary_report.txt` - Comprehensive analysis report

**Usage:**
```bash
python correlation_analysis.py
```

**Statistical Methods:**
- **Pearson Correlation:** Linear relationships between continuous variables
- **Mutual Information:** Non-linear dependencies with categorical target
- **Chi-square Test:** Independence testing for categorical variables
- **One-way ANOVA:** Mean differences across groups
- **Cramér's V:** Effect size for categorical associations

---

### clustering_analysis.py

**Purpose:** Unsupervised learning to identify distinct traveler profiles and trip patterns.

**Key Analyses:**
1. **Traveler Clustering:** Person-level clustering based on demographics and travel behavior
2. **Trip Pattern Clustering:** Trip-level clustering based on distance, time, and mode
3. **Cluster Profiling:** Statistical characterization of identified clusters
4. **Visualization:** PCA projections and feature distributions

**Clustering Approach:**
- **Algorithm:** K-Means clustering with StandardScaler normalization
- **Optimal K Selection:** Elbow method with diminishing returns heuristic
- **Features:** Household characteristics, demographics, and travel patterns
- **Validation:** Cluster profiles and interpretability assessment

**Input Files:**
- Raw VISTA datasets (households, persons, trips)

**Output Files:**
- `clustering_results/traveler_optimal_clusters.png` - Elbow plot for traveler clustering
- `clustering_results/traveler_clusters_pca.png` - PCA visualization
- `clustering_results/traveler_cluster_profiles.csv` - Cluster characteristics
- `clustering_results/traveler_cluster_mode_distribution.csv` - Mode preferences by cluster
- `clustering_results/trip_optimal_clusters.png` - Elbow plot for trip clustering
- `clustering_results/trip_clusters_pca.png` - Trip pattern visualization
- `clustering_results/trip_cluster_profiles.csv` - Trip cluster characteristics
- `clustering_results/clustering_summary_report.txt` - Comprehensive clustering report

**Usage:**
```bash
python clustering_analysis.py
```

**Cluster Interpretation:**
- **High-Mobility Car Users:** High vehicle access, long-distance travel
- **Frequent Short-Distance Travelers:** Multiple short local trips
- **Low Vehicle Access Group:** Limited vehicle ownership, alternative modes
- **Moderate Travelers:** Balanced travel patterns

---

### model_training.py

**Purpose:** Supervised machine learning for travel mode choice prediction and feature importance analysis.

**Models Implemented:**
1. **Logistic Regression:** Linear baseline with multinomial classification
2. **Random Forest:** Ensemble method with feature importance
3. **Gradient Boosting:** Advanced ensemble with sequential learning

**Key Features:**
- **Multi-class Classification:** Predicts among 4 travel modes
- **Model Comparison:** Comprehensive performance evaluation
- **Feature Importance:** Identifies key predictors of mode choice
- **Visualization:** Performance plots and confusion matrices

**Input Files:**
- `preprocessed_data/train_data_scaled.csv`
- `preprocessed_data/test_data_scaled.csv`
- `preprocessed_data/feature_names.csv`
- `preprocessed_data/target_encoding.csv`

**Output Files:**
- `model_results/model_comparison.csv` - Performance comparison
- `model_results/*_classification_report.csv` - Per-model detailed metrics
- `model_results/*_confusion_matrix.csv` - Confusion matrices
- `model_results/*_feature_importance.csv` - Feature importance rankings
- `model_results/model_comparison_overview.png` - Performance visualization
- `model_results/confusion_matrix_best_model.png` - Best model confusion matrix
- `model_results/feature_importance_comparison.png` - Feature importance comparison
- `model_results/per_class_performance.png` - Per-class metrics
- `model_results/summary_report.txt` - Model evaluation summary

**Usage:**
```bash
python model_training.py
```

**Evaluation Metrics:**
- **Accuracy:** Overall correct prediction rate
- **Precision:** True positives / (True positives + False positives)
- **Recall:** True positives / (True positives + False negatives)
- **F1-Score:** Harmonic mean of precision and recall
- **Confusion Matrix:** Detailed prediction vs. actual breakdown

**Model Parameters:**
- **Logistic Regression:** max_iter=1000, multi_class='multinomial'
- **Random Forest:** n_estimators=100, max_depth=15, min_samples_split=50
- **Gradient Boosting:** n_estimators=100, max_depth=5, learning_rate=0.1

---

## Dependencies

The project requires the following Python packages:

```txt
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
scipy>=1.10.0
```

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Or with virtual environment
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick Start

```bash
# Run complete analysis pipeline
python data_cleaning.py
python correlation_analysis.py
python clustering_analysis.py
python model_training.py
```

Each script is designed to run independently after the preprocessing step, with clear console output and comprehensive result files.