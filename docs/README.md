# VISTA Travel Behavior Analysis - Documentation

Welcome to the comprehensive documentation for the VISTA Travel Behavior Analysis project. This documentation provides detailed information about all public APIs, functions, components, and usage instructions.

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Quick Start](#quick-start)
- [Documentation Structure](#documentation-structure)
- [Installation & Setup](#installation--setup)
- [Usage Examples](#usage-examples)
- [API Reference](#api-reference)
- [Component Guide](#component-guide)
- [Data Flow](#data-flow)
- [Output Files](#output-files)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)

---

## 🎯 Project Overview

The VISTA Travel Behavior Analysis project is a comprehensive Python-based data science pipeline for analyzing travel patterns and predicting transportation mode choice using the Victorian Integrated Survey of Travel and Activity (VISTA) dataset.

### Key Features

- **🔄 Complete Data Pipeline**: From raw CSV data to machine learning models
- **📊 Statistical Analysis**: Correlation analysis, hypothesis testing, and mutual information
- **🎯 Unsupervised Learning**: K-means clustering for traveler profiling and trip pattern analysis
- **🤖 Supervised Learning**: Multi-class classification for mode choice prediction
- **📈 Comprehensive Visualization**: Automated generation of plots, charts, and reports
- **🛠️ Modular Design**: Reusable utility functions and independent script components

### Research Questions Addressed

1. **What factors influence travel mode choice?** (Correlation & ML analysis)
2. **Are there distinct traveler profiles?** (Clustering analysis)
3. **How do household characteristics affect travel behavior?** (Statistical testing)
4. **Can we predict travel mode choice accurately?** (Classification models)

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- Required packages (see [Installation](#installation--setup))

### Run Complete Analysis

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run analysis pipeline (in order)
python data_cleaning.py
python correlation_analysis.py
python clustering_analysis.py
python model_training.py
```

### Expected Runtime

- **Data Cleaning**: ~2-5 minutes
- **Correlation Analysis**: ~3-7 minutes  
- **Clustering Analysis**: ~5-10 minutes
- **Model Training**: ~3-8 minutes

**Total**: ~15-30 minutes (depending on dataset size and hardware)

---

## 📚 Documentation Structure

This documentation is organized into several key sections:

### 📖 [API Reference](API_REFERENCE.md)
Comprehensive documentation of all public APIs, functions, and utilities with detailed examples.

**Contents:**
- **Utility Modules**: `utils.aggregations`, `utils.data`, `utils.features`, `utils.io`
- **Main Scripts**: `data_cleaning.py`, `correlation_analysis.py`, `clustering_analysis.py`, `model_training.py`
- **Function Signatures**: Parameters, return types, and usage examples
- **Code Examples**: Real-world usage scenarios

### 🔧 [Component Guide](COMPONENT_GUIDE.md)
Detailed usage instructions and integration examples for each system component.

**Contents:**
- **Data Pipeline Components**: Loading, merging, preprocessing
- **Analysis Components**: Correlation, clustering, machine learning
- **Utility Components**: Helper functions and common operations
- **Output Components**: Visualization and reporting
- **Integration Examples**: Complete workflows and custom analyses

---

## ⚙️ Installation & Setup

### System Requirements

- **Operating System**: Linux, macOS, or Windows
- **Python Version**: 3.10 or higher
- **Memory**: Minimum 4GB RAM (8GB+ recommended for large datasets)
- **Storage**: ~500MB for code and dependencies, additional space for datasets and results

### Installation Steps

1. **Clone or Download Project**
   ```bash
   # If using git
   git clone <repository-url>
   cd vista-analysis
   
   # Or download and extract ZIP file
   ```

2. **Create Virtual Environment (Recommended)**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # Linux/macOS
   # OR
   .venv\Scripts\activate     # Windows
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify Installation**
   ```bash
   python -c "import pandas, numpy, sklearn, matplotlib, seaborn; print('All dependencies installed successfully!')"
   ```

### Dependencies

```txt
pandas>=2.0.0          # Data manipulation and analysis
numpy>=1.24.0          # Numerical computing
matplotlib>=3.7.0      # Plotting and visualization
seaborn>=0.12.0        # Statistical data visualization
scikit-learn>=1.3.0    # Machine learning library
scipy>=1.10.0          # Scientific computing
```

---

## 💡 Usage Examples

### Basic Usage

```python
# Import utility functions
from utils.data import clean_columns, ensure_numeric
from utils.features import categorize_mode, add_vehicle_per_capita
from utils.io import ensure_dir

# Load and clean data
import pandas as pd
data = pd.read_csv("datasets/trips_vista_2023_2024.csv")
data = clean_columns(data)

# Create standardized travel modes
data["travel_mode"] = data["linkmode"].apply(categorize_mode)

# Add derived features
data = add_vehicle_per_capita(data)

# Ensure output directory exists
results_dir = ensure_dir("my_analysis_results")
```

### Advanced Usage

```python
# Complete correlation analysis
from scipy.stats import chi2_contingency, pearsonr
import numpy as np

# Numeric correlations
numeric_vars = ['hhsize', 'totalvehs', 'cumdist', 'travtime']
correlation_matrix = data[numeric_vars].corr(method='pearson')

# Categorical associations
income_mode_table = pd.crosstab(data['hhinc_group'], data['travel_mode'])
chi2, p_value, dof, expected = chi2_contingency(income_mode_table)

# Effect size
n = income_mode_table.sum().sum()
cramers_v = np.sqrt(chi2 / (n * (min(income_mode_table.shape) - 1)))

print(f"Income-Mode Association: χ²={chi2:.4f}, p={p_value:.4e}, Cramér's V={cramers_v:.4f}")
```

### Custom Analysis Pipeline

```python
def custom_analysis_pipeline(data_path, output_dir):
    """Run a custom analysis focusing on specific research questions."""
    
    # Load and preprocess data
    data = pd.read_csv(data_path)
    data = clean_columns(data)
    data["travel_mode"] = data["linkmode"].apply(categorize_mode)
    
    # Focus on car vs. public transport
    car_pt_data = data[data["travel_mode"].isin(["Car", "Public Transport"])]
    
    # Analyze distance patterns
    distance_stats = car_pt_data.groupby("travel_mode")["cumdist"].agg([
        'mean', 'median', 'std', 'count'
    ])
    
    # Statistical test
    from scipy.stats import ttest_ind
    car_distances = car_pt_data[car_pt_data["travel_mode"] == "Car"]["cumdist"].dropna()
    pt_distances = car_pt_data[car_pt_data["travel_mode"] == "Public Transport"]["cumdist"].dropna()
    
    t_stat, p_value = ttest_ind(car_distances, pt_distances)
    
    # Save results
    ensure_dir(output_dir)
    distance_stats.to_csv(f"{output_dir}/distance_comparison.csv")
    
    # Create visualization
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    car_pt_data.boxplot(column='cumdist', by='travel_mode')
    plt.title('Trip Distance by Mode: Car vs Public Transport')
    plt.ylabel('Distance (km)')
    plt.savefig(f"{output_dir}/distance_boxplot.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    return {
        'distance_stats': distance_stats,
        't_statistic': t_stat,
        'p_value': p_value,
        'significant_difference': p_value < 0.05
    }

# Run custom analysis
results = custom_analysis_pipeline("datasets/trips_vista_2023_2024.csv", "custom_results")
```

---

## 🔗 API Reference

### Quick Reference

| Module | Key Functions | Purpose |
|--------|---------------|---------|
| `utils.data` | `clean_columns()`, `ensure_numeric()` | Data cleaning and type conversion |
| `utils.features` | `categorize_mode()`, `categorize_time()`, `add_vehicle_per_capita()` | Feature engineering |
| `utils.io` | `ensure_dir()`, `get_results_dir()` | Directory management |
| `utils.aggregations` | `add_trip_count()` | Data aggregation |
| `utils.print_seperate_line` | `seperate_line()` | Console formatting |

### Most Commonly Used Functions

#### Data Preprocessing
```python
from utils.data import clean_columns, ensure_numeric

# Standardize column names
df = clean_columns(raw_dataframe)

# Convert to numeric types
numeric_columns = ['distance', 'time', 'cost']
df = ensure_numeric(df, numeric_columns)
```

#### Feature Engineering
```python
from utils.features import categorize_mode, categorize_time, add_vehicle_per_capita

# Standardize travel modes
df['mode'] = df['raw_mode'].apply(categorize_mode)

# Create time periods
df['period'] = df['hour'].apply(categorize_time)

# Add vehicle accessibility
df = add_vehicle_per_capita(df)
```

#### Directory Management
```python
from utils.io import ensure_dir

# Create output directory
output_path = ensure_dir("analysis_results")
```

For complete API documentation with detailed examples, see **[API_REFERENCE.md](API_REFERENCE.md)**.

---

## 🧩 Component Guide

### Data Pipeline Flow

```
Raw Data → Cleaning → Feature Engineering → Analysis → Results
    ↓         ↓            ↓                ↓         ↓
  CSV files  Clean cols   Travel modes    Stats    Reports
             Numeric      Time periods    ML       Plots
             types        Vehicle/capita  Clusters CSV files
```

### Key Components

1. **Data Loading & Cleaning**
   - Loads VISTA CSV files with proper data types
   - Standardizes column names and handles missing values
   - Merges household, person, and trip datasets

2. **Feature Engineering**
   - Creates standardized travel mode categories
   - Generates time period classifications
   - Calculates vehicle accessibility metrics

3. **Statistical Analysis**
   - Pearson correlations for numeric variables
   - Chi-square tests for categorical associations
   - Mutual information for non-linear relationships

4. **Clustering Analysis**
   - K-means clustering for traveler profiling
   - Trip pattern identification
   - Cluster interpretation and visualization

5. **Machine Learning**
   - Multi-class classification models
   - Feature importance analysis
   - Model comparison and evaluation

For detailed component usage and integration examples, see **[COMPONENT_GUIDE.md](COMPONENT_GUIDE.md)**.

---

## 📁 Data Flow

### Input Data Structure

```
datasets/
├── household_vista_2023_2024.csv    # Household characteristics
├── person_vista_2023_2024.csv       # Individual demographics
├── trips_vista_2023_2024.csv        # Trip records
├── journey_to_work_vista_2023_2024.csv      # Work commute data
├── journey_to_education_vista_2023_2024.csv # Education trips
└── stops_vista_2023_2024.csv        # Trip stops/waypoints
```

### Processing Flow

1. **Data Cleaning** (`data_cleaning.py`)
   ```
   Raw CSVs → Merged Dataset → Feature Engineering → Train/Test Split → Scaled Data
   ```

2. **Correlation Analysis** (`correlation_analysis.py`)
   ```
   Clean Data → Statistical Tests → Correlation Matrix → Visualizations → Report
   ```

3. **Clustering Analysis** (`clustering_analysis.py`)
   ```
   Clean Data → Person Aggregation → K-means Clustering → Cluster Profiles → Visualizations
   ```

4. **Model Training** (`model_training.py`)
   ```
   Preprocessed Data → Model Training → Evaluation → Feature Importance → Results
   ```

### Output Structure

```
preprocessed_data/          # Cleaned and processed datasets
├── clean_full_data.csv
├── train_data_scaled.csv
├── test_data_scaled.csv
├── feature_names.csv
├── target_encoding.csv
├── preprocessing_metadata.csv
└── data_distribution.csv

correlation_results/        # Statistical analysis results
├── correlation_heatmap.png
├── income_mode_distribution.png
├── distance_by_mode_boxplot.png
├── numeric_correlations.csv
├── strongest_correlations.csv
├── income_mode_statistics.csv
└── correlation_summary_report.txt

clustering_results/         # Clustering analysis outputs
├── traveler_clusters_pca.png
├── trip_clusters_pca.png
├── cluster_sizes.png
├── traveler_cluster_profiles.csv
├── trip_cluster_profiles.csv
└── clustering_summary_report.txt

model_results/             # Machine learning results
├── model_comparison_overview.png
├── confusion_matrix_best_model.png
├── feature_importance_comparison.png
├── model_comparison.csv
├── *_classification_report.csv
├── *_feature_importance.csv
└── summary_report.txt
```

---

## 📊 Output Files

### Data Files (CSV)

| File | Description | Key Columns |
|------|-------------|-------------|
| `clean_full_data.csv` | Merged and cleaned dataset | All original + engineered features |
| `train_data_scaled.csv` | Scaled training data | Features + travel_mode + travel_mode_label |
| `correlation_matrix.csv` | Pearson correlation matrix | Symmetric correlation coefficients |
| `cluster_profiles.csv` | Cluster characteristics | Mean values per cluster |
| `model_comparison.csv` | Model performance metrics | Accuracy, Precision, Recall, F1-Score |

### Visualizations (PNG)

| File | Description | Use Case |
|------|-------------|----------|
| `correlation_heatmap.png` | Correlation matrix heatmap | Identify variable relationships |
| `income_mode_distribution.png` | Mode choice by income | Understand socioeconomic patterns |
| `traveler_clusters_pca.png` | Cluster visualization (PCA) | Visualize traveler segments |
| `confusion_matrix_best_model.png` | Model prediction accuracy | Evaluate classification performance |
| `feature_importance_comparison.png` | Important predictors | Understand key factors |

### Reports (TXT)

| File | Description | Contents |
|------|-------------|----------|
| `correlation_summary_report.txt` | Statistical analysis summary | Test results, interpretations, limitations |
| `clustering_summary_report.txt` | Clustering analysis summary | Cluster profiles, insights, recommendations |
| `summary_report.txt` | Model evaluation summary | Performance metrics, feature importance, findings |

---

## 🔧 Troubleshooting

### Common Issues

#### 1. **Import Errors**
```
ModuleNotFoundError: No module named 'utils'
```
**Solution:** Ensure you're running scripts from the project root directory.
```bash
cd /path/to/vista-analysis
python data_cleaning.py
```

#### 2. **File Not Found Errors**
```
FileNotFoundError: [Errno 2] No such file or directory: 'datasets/household_vista_2023_2024.csv'
```
**Solution:** Ensure VISTA dataset files are in the `datasets/` directory with correct names.

#### 3. **Memory Issues**
```
MemoryError: Unable to allocate array
```
**Solutions:**
- Increase system RAM or use a machine with more memory
- Reduce dataset size by sampling:
  ```python
  # Sample 50% of data
  data_sample = data.sample(frac=0.5, random_state=42)
  ```

#### 4. **Convergence Warnings**
```
ConvergenceWarning: lbfgs failed to converge
```
**Solution:** Increase max_iter parameter:
```python
LogisticRegression(max_iter=2000, ...)
```

#### 5. **Empty Results Directories**
**Solution:** Check that scripts completed successfully and look for error messages in console output.

### Performance Optimization

#### For Large Datasets
```python
# Use data sampling for development
sample_size = min(50000, len(full_data))
data_sample = full_data.sample(n=sample_size, random_state=42)

# Use efficient data types
full_data = full_data.astype({
    'hhid': 'category',
    'persid': 'category',
    'travel_mode': 'category'
})

# Process in chunks for very large datasets
chunk_size = 10000
for chunk in pd.read_csv('large_file.csv', chunksize=chunk_size):
    process_chunk(chunk)
```

#### For Faster Clustering
```python
# Use smaller sample for clustering
sample_size = min(10000, len(X_trip))
X_trip_sample = X_trip.sample(n=sample_size, random_state=42)

# Reduce number of K-means iterations
KMeans(n_clusters=k, n_init=5, max_iter=100)
```

### Debugging Tips

1. **Enable Verbose Output**
   ```python
   import logging
   logging.basicConfig(level=logging.INFO)
   ```

2. **Check Data Quality**
   ```python
   # Check for missing values
   print(data.isnull().sum())
   
   # Check data types
   print(data.dtypes)
   
   # Check value ranges
   print(data.describe())
   ```

3. **Validate Results**
   ```python
   # Check cluster sizes
   print(data['cluster'].value_counts())
   
   # Check model predictions
   print(pd.Series(y_pred).value_counts())
   ```

---

## 🤝 Contributing

### Code Style

- Follow PEP 8 Python style guidelines
- Use descriptive variable names
- Add docstrings to functions
- Include type hints where appropriate

### Documentation

- Update API documentation for new functions
- Add usage examples for new components
- Update this README for significant changes

### Testing

- Test functions with sample data
- Verify output file generation
- Check visualization rendering

### Example Contribution

```python
def new_utility_function(data: pd.DataFrame, param: str) -> pd.DataFrame:
    """
    Brief description of what the function does.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Input DataFrame description
    param : str
        Parameter description
        
    Returns:
    --------
    pd.DataFrame
        Output DataFrame description
        
    Example:
    --------
    >>> result = new_utility_function(df, "example")
    >>> print(result.shape)
    (100, 5)
    """
    # Implementation here
    return processed_data
```

---

## 📞 Support

For questions, issues, or contributions:

1. **Check Documentation**: Review API Reference and Component Guide
2. **Search Issues**: Look for similar problems in troubleshooting section
3. **Create Issue**: Provide detailed description with error messages and data samples
4. **Submit Pull Request**: For bug fixes or enhancements

---

## 📄 License

This project is part of academic research and analysis. Please cite appropriately if using in academic work.

---

## 🔄 Version History

- **v1.0.0**: Initial release with complete analysis pipeline
- **v1.1.0**: Added comprehensive documentation and API reference
- **v1.2.0**: Enhanced error handling and performance optimizations

---

**Last Updated**: October 2024  
**Documentation Version**: 1.2.0