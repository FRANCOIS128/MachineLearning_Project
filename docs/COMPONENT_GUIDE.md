# Component Guide

This guide provides detailed usage instructions and examples for each component of the VISTA Travel Behavior Analysis project.

## Table of Contents

- [Project Overview](#project-overview)
- [Data Pipeline Components](#data-pipeline-components)
- [Analysis Components](#analysis-components)
- [Utility Components](#utility-components)
- [Output Components](#output-components)
- [Integration Examples](#integration-examples)

---

## Project Overview

The VISTA Travel Behavior Analysis project is a comprehensive data science pipeline for analyzing travel patterns and predicting mode choice using the Victorian Integrated Survey of Travel and Activity (VISTA) dataset. The project consists of modular components that can be used independently or as part of the complete analysis workflow.

### Architecture

```
VISTA Analysis Pipeline
├── Data Ingestion (Raw CSV files)
├── Data Cleaning & Preprocessing
├── Exploratory Data Analysis
├── Unsupervised Learning (Clustering)
├── Supervised Learning (Classification)
└── Results & Visualization
```

---

## Data Pipeline Components

### 1. Data Loading Component

**Location:** `data_cleaning.py` (lines 15-31)

**Purpose:** Loads and standardizes raw VISTA datasets.

**Usage:**
```python
import pandas as pd
from utils.data import clean_columns

# Load datasets with proper data types
households = pd.read_csv(
    "datasets/household_vista_2023_2024.csv",
    dtype={"hhid": "string"}
)
persons = pd.read_csv(
    "datasets/person_vista_2023_2024.csv",
    dtype={"hhid": "string", "persid": "string"}
)
trips = pd.read_csv(
    "datasets/trips_vista_2023_2024.csv",
    dtype={"hhid": "string", "persid": "string", "tripid": "string"}
)

# Standardize column names
households = clean_columns(households)
persons = clean_columns(persons)
trips = clean_columns(trips)
```

**Key Features:**
- Enforces string data types for ID columns to prevent numeric conversion issues
- Standardizes column naming conventions
- Handles large datasets efficiently

**Expected Input Format:**
- CSV files with headers
- ID columns should be consistent across datasets
- Mixed data types are acceptable (will be cleaned later)

### 2. Data Merging Component

**Location:** `data_cleaning.py` (lines 38-40)

**Purpose:** Combines household, person, and trip data into a unified dataset.

**Usage:**
```python
# Hierarchical merge: persons -> households, then trips -> persons_households
persons_households = persons.merge(households, on="hhid", how="left")
full_data = trips.merge(persons_households, on=["persid", "hhid"], how="left")

print(f"Merged dataset shape: {full_data.shape}")
print(f"Unique persons: {full_data['persid'].nunique()}")
print(f"Unique households: {full_data['hhid'].nunique()}")
```

**Merge Strategy:**
- **Left joins** preserve all trip records
- **Hierarchical approach** maintains data relationships
- **Multiple key matching** ensures data integrity

### 3. Feature Engineering Component

**Location:** `data_cleaning.py` (lines 42-55), `utils/features.py`

**Purpose:** Creates derived features for analysis and modeling.

**Usage:**
```python
from utils.features import categorize_mode, categorize_time, add_vehicle_per_capita

# Create standardized travel mode categories
full_data["travel_mode"] = full_data["linkmode"].apply(categorize_mode)

# Filter to main categories for analysis
main_modes = ["Car", "Public Transport", "Walking", "Cycling"]
full_data = full_data[full_data["travel_mode"].isin(main_modes)]

# Add vehicle accessibility feature
full_data = add_vehicle_per_capita(full_data)

# Create time period categories
if "starthour" in full_data.columns:
    full_data["time_period"] = full_data["starthour"].apply(categorize_time)
```

**Feature Categories:**
- **Household Features:** hhsize, totalvehs, veh_per_capita, hhinc_group, dwelltype
- **Demographic Features:** sex, agegroup, relationship, carlicence, anywork
- **Trip Features:** triptime, travtime, cumdist, tripno, dayType, time_period

### 4. Data Preprocessing Component

**Location:** `data_cleaning.py` (lines 107-204)

**Purpose:** Prepares data for machine learning with proper encoding and scaling.

**Usage:**
```python
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split

# Define feature categories
numeric_features = ['hhsize', 'totalvehs', 'veh_per_capita', 'triptime', 'travtime', 'cumdist']
categorical_features = ['hhinc_group', 'sex', 'agegroup', 'dayType', 'time_period']

# Handle missing values
for col in numeric_features:
    if col in X.columns and X[col].isnull().sum() > 0:
        X[col].fillna(X[col].median(), inplace=True)

for col in categorical_features:
    if col in X.columns and X[col].isnull().sum() > 0:
        mode_value = X[col].mode()[0] if len(X[col].mode()) > 0 else "Unknown"
        X[col].fillna(mode_value, inplace=True)

# One-hot encode categorical features
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='first')
X_categorical_encoded = encoder.fit_transform(X[categorical_features])

# Create feature matrix
encoded_feature_names = encoder.get_feature_names_out(categorical_features)
X_categorical_df = pd.DataFrame(X_categorical_encoded, columns=encoded_feature_names, index=X.index)
X_final = pd.concat([X[numeric_features].reset_index(drop=True), 
                     X_categorical_df.reset_index(drop=True)], axis=1)

# Encode target variable
le_target = LabelEncoder()
y_encoded = le_target.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_final, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**Key Preprocessing Steps:**
1. **Missing Value Imputation:** Median for numeric, mode for categorical
2. **Categorical Encoding:** One-hot encoding with drop_first=True
3. **Target Encoding:** Label encoding for multi-class classification
4. **Feature Scaling:** StandardScaler for model compatibility
5. **Data Splitting:** Stratified 80/20 split with fixed random seed

---

## Analysis Components

### 1. Correlation Analysis Component

**Location:** `correlation_analysis.py`

**Purpose:** Comprehensive statistical analysis of variable relationships.

**Usage:**

#### Numeric Correlations
```python
import pandas as pd
import numpy as np
from scipy.stats import pearsonr

# Calculate correlation matrix
numeric_vars = ['hhsize', 'totalvehs', 'veh_per_capita', 'triptime', 'travtime', 'cumdist']
correlation_matrix = full_data[numeric_vars].corr(method='pearson', min_periods=50)

# Find strongest correlations
corr_pairs = []
for i in range(len(correlation_matrix.columns)):
    for j in range(i+1, len(correlation_matrix.columns)):
        corr_pairs.append({
            'Variable 1': correlation_matrix.columns[i],
            'Variable 2': correlation_matrix.columns[j],
            'Correlation': correlation_matrix.iloc[i, j],
            'Abs_Correlation': abs(correlation_matrix.iloc[i, j])
        })

corr_pairs_df = pd.DataFrame(corr_pairs).sort_values('Abs_Correlation', ascending=False)
```

#### Categorical Associations
```python
from scipy.stats import chi2_contingency

# Income vs Mode Choice Analysis
if 'hhinc_group' in full_data.columns:
    income_mode_ct = pd.crosstab(full_data['hhinc_group'], full_data['travel_mode'])
    chi2, p_value, dof, expected = chi2_contingency(income_mode_ct)
    
    # Calculate Cramér's V (effect size)
    n = income_mode_ct.sum().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(income_mode_ct.shape) - 1)))
    
    print(f"Chi-square: {chi2:.4f}, p-value: {p_value:.4e}, Cramér's V: {cramers_v:.4f}")
```

#### Mutual Information Analysis
```python
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder

# Compute mutual information with target variable
y_encoded = LabelEncoder().fit_transform(full_data['travel_mode'].astype(str))
features = ['hhsize', 'totalvehs', 'veh_per_capita', 'triptime', 'travtime', 'cumdist']

X_df = full_data[features].copy()
for col in features:
    X_df[col] = pd.to_numeric(X_df[col], errors='coerce')

X_df = X_df.replace([np.inf, -np.inf], np.nan).dropna()
y_aligned = y_encoded[X_df.index]

mi_scores = mutual_info_classif(X_df.values, y_aligned, random_state=42)
mi_df = pd.DataFrame({'feature': features, 'mutual_information': mi_scores}) \
         .sort_values('mutual_information', ascending=False)
```

### 2. Clustering Analysis Component

**Location:** `clustering_analysis.py`

**Purpose:** Identifies distinct traveler profiles and trip patterns using unsupervised learning.

**Usage:**

#### Traveler Profile Clustering
```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Aggregate trip data to person level
person_trip_stats = full_data.groupby('persid').agg({
    'tripid': 'count',  # number of trips
    'cumdist': ['mean', 'sum'],  # average and total distance
    'travtime': 'mean',  # average travel time
    'travel_mode': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Car'
}).reset_index()

person_trip_stats.columns = ['persid', 'num_trips', 'avg_distance', 'total_distance', 
                              'avg_travtime', 'primary_mode']

# Get person characteristics
person_chars = full_data.groupby('persid').agg({
    'hhsize': 'first', 'totalvehs': 'first', 'veh_per_capita': 'first',
    'sex': 'first', 'agegroup': 'first', 'carlicence': 'first'
}).reset_index()

# Merge for complete person profiles
person_data = person_chars.merge(person_trip_stats, on='persid', how='left')

# Prepare clustering features
clustering_features = ['hhsize', 'totalvehs', 'veh_per_capita', 
                       'num_trips', 'avg_distance', 'total_distance', 'avg_travtime']
X_person = person_data[clustering_features].fillna(person_data[clustering_features].median())

# Standardize and cluster
scaler = StandardScaler()
X_person_scaled = scaler.fit_transform(X_person)

# Find optimal clusters using elbow method
inertias = []
K_range = range(2, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_person_scaled)
    inertias.append(kmeans.inertia_)

# Choose optimal k and perform final clustering
optimal_k = 4  # Based on elbow analysis
kmeans_person = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
person_data['cluster'] = kmeans_person.fit_predict(X_person_scaled)

# Profile clusters
cluster_profiles = person_data.groupby('cluster').agg({
    'hhsize': 'mean', 'totalvehs': 'mean', 'veh_per_capita': 'mean',
    'num_trips': 'mean', 'avg_distance': 'mean', 'total_distance': 'mean',
    'avg_travtime': 'mean', 'persid': 'count'
}).round(3)
```

#### Trip Pattern Clustering
```python
# Select trip-level features
trip_features = ['cumdist', 'travtime', 'triptime', 'tripno']
mode_encoding = {'Walking': 0, 'Cycling': 1, 'Public Transport': 2, 'Car': 3}
full_data['mode_encoded'] = full_data['travel_mode'].map(mode_encoding)

X_trip = full_data[trip_features + ['mode_encoded']].dropna()

# Sample for computational efficiency
sample_size = min(10000, len(X_trip))
X_trip_sample = X_trip.sample(n=sample_size, random_state=42)

# Standardize and cluster
scaler_trip = StandardScaler()
X_trip_scaled = scaler_trip.fit_transform(X_trip_sample)

optimal_k_trip = 5  # Based on elbow analysis
kmeans_trip = KMeans(n_clusters=optimal_k_trip, random_state=42, n_init=10)
X_trip_sample['cluster'] = kmeans_trip.fit_predict(X_trip_scaled)

# Profile trip clusters
trip_cluster_profiles = X_trip_sample.groupby('cluster').agg({
    'cumdist': 'mean', 'travtime': 'mean', 'triptime': 'mean',
    'tripno': 'mean', 'mode_encoded': lambda x: x.value_counts().index[0]
}).round(3)
```

### 3. Machine Learning Component

**Location:** `model_training.py`

**Purpose:** Supervised learning for travel mode choice prediction.

**Usage:**

#### Model Training
```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Define models
models = {
    'Logistic Regression': LogisticRegression(
        max_iter=1000, multi_class='multinomial', random_state=42, solver='lbfgs'
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=100, max_depth=15, min_samples_split=50, 
        min_samples_leaf=20, random_state=42, n_jobs=-1
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
    )
}

# Train and evaluate models
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    results.append({
        'Model': name, 'Accuracy': accuracy, 'Precision': precision,
        'Recall': recall, 'F1_Score': f1
    })
    
    print(f"{name}: Accuracy={accuracy:.4f}, F1={f1:.4f}")
```

#### Feature Importance Analysis
```python
# Random Forest feature importance
rf_model = models['Random Forest']
rf_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

# Gradient Boosting feature importance
gb_model = models['Gradient Boosting']
gb_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': gb_model.feature_importances_
}).sort_values('importance', ascending=False)

# Logistic Regression coefficients
lr_model = models['Logistic Regression']
lr_coef_avg = np.abs(lr_model.coef_).mean(axis=0)
lr_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': lr_coef_avg
}).sort_values('importance', ascending=False)

print("Top 10 Most Important Features (Random Forest):")
print(rf_importance.head(10))
```

---

## Utility Components

### 1. Data Utilities (`utils/data.py`)

**Purpose:** Common data cleaning and preprocessing functions.

**Key Functions:**
- `clean_columns(df)`: Standardizes column names
- `ensure_numeric(df, columns)`: Converts columns to numeric type

**Usage Example:**
```python
from utils.data import clean_columns, ensure_numeric

# Clean messy column names
df = clean_columns(raw_data)

# Ensure numeric types for analysis
numeric_cols = ['distance', 'time', 'cost']
df = ensure_numeric(df, numeric_cols)
```

### 2. Feature Engineering Utilities (`utils/features.py`)

**Purpose:** Feature creation and transformation functions.

**Key Functions:**
- `categorize_mode(mode)`: Standardizes transportation mode categories
- `categorize_time(hour)`: Creates time period categories
- `add_vehicle_per_capita(df)`: Calculates vehicle accessibility metric

**Usage Example:**
```python
from utils.features import categorize_mode, categorize_time, add_vehicle_per_capita

# Standardize travel modes
df['travel_mode'] = df['raw_mode'].apply(categorize_mode)

# Create time periods
df['time_period'] = df['start_hour'].apply(categorize_time)

# Add vehicle accessibility
df = add_vehicle_per_capita(df)
```

### 3. I/O Utilities (`utils/io.py`)

**Purpose:** File system and directory management.

**Key Functions:**
- `ensure_dir(path)`: Creates directory if it doesn't exist
- `get_results_dir(name)`: Creates named results directory

**Usage Example:**
```python
from utils.io import ensure_dir, get_results_dir

# Ensure output directory exists
output_path = ensure_dir("analysis_results")

# Create specific results directory
results_path = get_results_dir("clustering_analysis")
```

### 4. Aggregation Utilities (`utils/aggregations.py`)

**Purpose:** Data aggregation and summary functions.

**Key Functions:**
- `add_trip_count(df, id_col, out_col)`: Adds trip count by ID

**Usage Example:**
```python
from utils.aggregations import add_trip_count

# Add trip count per person
df_with_counts = add_trip_count(trip_data, id_col='person_id', out_col='daily_trips')
```

---

## Output Components

### 1. Visualization Component

**Purpose:** Creates comprehensive plots and charts for analysis results.

**Key Visualizations:**
- Correlation heatmaps
- Distribution plots
- Cluster visualizations
- Model performance charts
- Feature importance plots

**Usage Example:**
```python
import matplotlib.pyplot as plt
import seaborn as sns

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Correlation heatmap
fig, ax = plt.subplots(figsize=(12, 10))
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.3f', 
            cmap='coolwarm', center=0, square=True, ax=ax)
ax.set_title('Variable Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

# Feature importance plot
fig, ax = plt.subplots(figsize=(10, 8))
top_features = feature_importance.head(15)
ax.barh(range(len(top_features)), top_features['importance'], color='steelblue')
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features['feature'])
ax.set_xlabel('Importance Score')
ax.set_title('Top 15 Most Important Features')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
```

### 2. Report Generation Component

**Purpose:** Creates comprehensive text reports summarizing analysis results.

**Usage Example:**
```python
def generate_summary_report(results, output_path):
    report = f"""
    {'='*80}
    ANALYSIS SUMMARY REPORT
    {'='*80}
    
    DATASET INFORMATION:
    -------------------
    Total samples: {len(data)}
    Features: {len(features)}
    Target classes: {', '.join(class_names)}
    
    KEY FINDINGS:
    -------------
    1. Best performing model: {best_model} ({best_accuracy:.2%} accuracy)
    2. Most important features: {', '.join(top_features[:3])}
    3. Strongest correlations: {strongest_correlation}
    
    DETAILED RESULTS:
    -----------------
    {detailed_results}
    
    {'='*80}
    """
    
    with open(output_path, 'w') as f:
        f.write(report)
    
    return report
```

### 3. Data Export Component

**Purpose:** Saves analysis results in various formats (CSV, PNG, TXT).

**Usage Example:**
```python
from utils.io import ensure_dir

# Create results directory
results_dir = ensure_dir("analysis_results")

# Save data results
correlation_matrix.to_csv(f"{results_dir}/correlations.csv")
cluster_profiles.to_csv(f"{results_dir}/cluster_profiles.csv", index=False)
model_results.to_csv(f"{results_dir}/model_comparison.csv", index=False)

# Save visualizations
plt.savefig(f"{results_dir}/correlation_plot.png", dpi=300, bbox_inches='tight')
plt.savefig(f"{results_dir}/cluster_plot.png", dpi=300, bbox_inches='tight')

# Save text reports
with open(f"{results_dir}/summary_report.txt", 'w') as f:
    f.write(summary_report)
```

---

## Integration Examples

### Complete Analysis Pipeline

```python
#!/usr/bin/env python3
"""
Complete VISTA Analysis Pipeline Example
"""

import pandas as pd
import numpy as np
from utils.data import clean_columns, ensure_numeric
from utils.features import categorize_mode, add_vehicle_per_capita
from utils.io import ensure_dir
from utils.aggregations import add_trip_count

def run_complete_analysis():
    """Run the complete VISTA analysis pipeline."""
    
    print("Starting VISTA Travel Behavior Analysis...")
    
    # Step 1: Data Loading and Cleaning
    print("\n[1/4] Loading and cleaning data...")
    
    # Load datasets
    households = pd.read_csv("datasets/household_vista_2023_2024.csv")
    persons = pd.read_csv("datasets/person_vista_2023_2024.csv")
    trips = pd.read_csv("datasets/trips_vista_2023_2024.csv")
    
    # Clean column names
    households = clean_columns(households)
    persons = clean_columns(persons)
    trips = clean_columns(trips)
    
    # Merge datasets
    persons_households = persons.merge(households, on="hhid", how="left")
    full_data = trips.merge(persons_households, on=["persid", "hhid"], how="left")
    
    # Feature engineering
    full_data["travel_mode"] = full_data["linkmode"].apply(categorize_mode)
    full_data = full_data[full_data["travel_mode"].isin(["Car", "Public Transport", "Walking", "Cycling"])]
    full_data = add_vehicle_per_capita(full_data)
    full_data = add_trip_count(full_data, 'persid', 'trip_count')
    
    print(f"   Clean dataset: {full_data.shape}")
    
    # Step 2: Correlation Analysis
    print("\n[2/4] Performing correlation analysis...")
    
    numeric_vars = ['hhsize', 'totalvehs', 'veh_per_capita', 'triptime', 'travtime', 'cumdist']
    available_vars = [col for col in numeric_vars if col in full_data.columns]
    
    full_data = ensure_numeric(full_data, available_vars)
    correlation_matrix = full_data[available_vars].corr(method='pearson', min_periods=50)
    
    # Save correlation results
    corr_dir = ensure_dir("correlation_results")
    correlation_matrix.to_csv(f"{corr_dir}/correlation_matrix.csv")
    
    print(f"   Correlation analysis complete. Results saved to {corr_dir}/")
    
    # Step 3: Clustering Analysis
    print("\n[3/4] Performing clustering analysis...")
    
    # Person-level clustering
    person_stats = full_data.groupby('persid').agg({
        'tripid': 'count',
        'cumdist': 'mean',
        'travtime': 'mean',
        'hhsize': 'first',
        'totalvehs': 'first',
        'veh_per_capita': 'first'
    }).reset_index()
    
    person_stats.columns = ['persid', 'num_trips', 'avg_distance', 'avg_time', 
                           'hhsize', 'totalvehs', 'veh_per_capita']
    
    # Clustering (simplified)
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    
    clustering_features = ['num_trips', 'avg_distance', 'avg_time', 'hhsize', 'totalvehs', 'veh_per_capita']
    X_cluster = person_stats[clustering_features].fillna(person_stats[clustering_features].median())
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)
    
    kmeans = KMeans(n_clusters=4, random_state=42)
    person_stats['cluster'] = kmeans.fit_predict(X_scaled)
    
    # Save clustering results
    cluster_dir = ensure_dir("clustering_results")
    cluster_profiles = person_stats.groupby('cluster')[clustering_features].mean()
    cluster_profiles.to_csv(f"{cluster_dir}/cluster_profiles.csv")
    
    print(f"   Clustering analysis complete. Results saved to {cluster_dir}/")
    
    # Step 4: Model Training
    print("\n[4/4] Training prediction models...")
    
    # Prepare data for modeling (simplified)
    from sklearn.preprocessing import LabelEncoder, OneHotEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report
    
    # Select features and target
    model_features = ['hhsize', 'totalvehs', 'veh_per_capita', 'triptime', 'travtime', 'cumdist']
    available_features = [col for col in model_features if col in full_data.columns]
    
    X = full_data[available_features].fillna(full_data[available_features].median())
    y = full_data['travel_mode']
    
    # Encode target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Train Random Forest model
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = rf_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': available_features,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # Save model results
    model_dir = ensure_dir("model_results")
    feature_importance.to_csv(f"{model_dir}/feature_importance.csv", index=False)
    
    print(f"   Model training complete. Accuracy: {accuracy:.4f}")
    print(f"   Results saved to {model_dir}/")
    
    # Generate summary report
    summary = f"""
    VISTA Travel Behavior Analysis - Summary Report
    ===============================================
    
    Dataset Overview:
    - Total trips: {len(full_data):,}
    - Unique persons: {full_data['persid'].nunique():,}
    - Unique households: {full_data['hhid'].nunique():,}
    - Travel modes: {', '.join(full_data['travel_mode'].unique())}
    
    Key Findings:
    - Model accuracy: {accuracy:.2%}
    - Most important feature: {feature_importance.iloc[0]['feature']}
    - Number of traveler clusters: 4
    - Strongest correlation: {correlation_matrix.abs().unstack().sort_values(ascending=False).iloc[1]:.3f}
    
    Output Files:
    - Correlation results: correlation_results/
    - Clustering results: clustering_results/
    - Model results: model_results/
    """
    
    with open("analysis_summary.txt", 'w') as f:
        f.write(summary)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)
    print(summary)

if __name__ == "__main__":
    run_complete_analysis()
```

### Custom Analysis Example

```python
#!/usr/bin/env python3
"""
Custom Analysis Example: Focus on Specific Research Question
"""

def analyze_income_mode_relationship():
    """Analyze the relationship between household income and travel mode choice."""
    
    from scipy.stats import chi2_contingency
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    # Load preprocessed data
    data = pd.read_csv("preprocessed_data/clean_full_data.csv")
    
    # Focus on income-mode relationship
    if 'hhinc_group' in data.columns and 'travel_mode' in data.columns:
        
        # Create contingency table
        income_mode_table = pd.crosstab(data['hhinc_group'], data['travel_mode'])
        
        # Statistical test
        chi2, p_value, dof, expected = chi2_contingency(income_mode_table)
        
        # Effect size (Cramér's V)
        n = income_mode_table.sum().sum()
        cramers_v = np.sqrt(chi2 / (n * (min(income_mode_table.shape) - 1)))
        
        # Visualization
        plt.figure(figsize=(12, 8))
        income_mode_pct = income_mode_table.div(income_mode_table.sum(axis=1), axis=0) * 100
        income_mode_pct.plot(kind='bar', stacked=False)
        plt.title('Travel Mode Distribution by Income Group')
        plt.xlabel('Household Income Group')
        plt.ylabel('Percentage (%)')
        plt.legend(title='Travel Mode', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig('income_mode_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Results
        print(f"Chi-square test: χ² = {chi2:.4f}, p = {p_value:.4e}")
        print(f"Effect size (Cramér's V): {cramers_v:.4f}")
        print(f"Interpretation: {'Significant' if p_value < 0.05 else 'Not significant'} relationship")
        
        return {
            'contingency_table': income_mode_table,
            'chi2_statistic': chi2,
            'p_value': p_value,
            'cramers_v': cramers_v,
            'significant': p_value < 0.05
        }
    
    else:
        print("Required columns not found in dataset")
        return None

# Run custom analysis
if __name__ == "__main__":
    results = analyze_income_mode_relationship()
    if results:
        print("\nCustom analysis completed successfully!")
```

This component guide provides comprehensive usage instructions and examples for each part of the VISTA analysis system. Each component can be used independently or as part of the complete pipeline, with clear examples showing how to integrate them for custom analyses.