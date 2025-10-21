# Usage Examples

This document provides practical examples for using the VISTA Travel Behavior Analysis system, from basic operations to advanced custom analyses.

## Table of Contents

- [Basic Examples](#basic-examples)
- [Data Processing Examples](#data-processing-examples)
- [Analysis Examples](#analysis-examples)
- [Visualization Examples](#visualization-examples)
- [Custom Workflow Examples](#custom-workflow-examples)
- [Integration Examples](#integration-examples)

---

## Basic Examples

### Loading and Cleaning Data

```python
import pandas as pd
from utils.data import clean_columns, ensure_numeric
from utils.features import categorize_mode

# Load raw VISTA data
trips = pd.read_csv("datasets/trips_vista_2023_2024.csv")
print(f"Original shape: {trips.shape}")

# Clean column names
trips = clean_columns(trips)
print(f"Columns after cleaning: {list(trips.columns[:5])}")

# Standardize travel modes
trips["travel_mode"] = trips["linkmode"].apply(categorize_mode)
print(f"Travel modes: {trips['travel_mode'].value_counts()}")

# Ensure numeric types for analysis columns
numeric_cols = ['cumdist', 'travtime', 'triptime']
trips = ensure_numeric(trips, numeric_cols)
print(f"Data types: {trips[numeric_cols].dtypes}")
```

### Creating Output Directories

```python
from utils.io import ensure_dir, get_results_dir

# Create basic output directory
output_dir = ensure_dir("my_analysis")
print(f"Created directory: {output_dir}")

# Create named results directory
results_dir = get_results_dir("custom_analysis_2024")
print(f"Results directory: {results_dir}")

# Save results
import pandas as pd
sample_results = pd.DataFrame({'metric': ['accuracy', 'precision'], 'value': [0.85, 0.82]})
sample_results.to_csv(f"{results_dir}/metrics.csv", index=False)
```

---

## Data Processing Examples

### Complete Data Preprocessing Pipeline

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from utils.data import clean_columns, ensure_numeric
from utils.features import categorize_mode, add_vehicle_per_capita

def preprocess_vista_data(household_path, person_path, trip_path):
    """Complete preprocessing pipeline for VISTA data."""
    
    # Load datasets
    households = pd.read_csv(household_path, dtype={"hhid": "string"})
    persons = pd.read_csv(person_path, dtype={"hhid": "string", "persid": "string"})
    trips = pd.read_csv(trip_path, dtype={"hhid": "string", "persid": "string", "tripid": "string"})
    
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
    
    # Select features
    numeric_features = ['hhsize', 'totalvehs', 'veh_per_capita', 'triptime', 'travtime', 'cumdist']
    categorical_features = ['hhinc_group', 'sex', 'agegroup', 'daytype', 'origpurp1']
    
    # Filter available features
    available_numeric = [col for col in numeric_features if col in full_data.columns]
    available_categorical = [col for col in categorical_features if col in full_data.columns]
    
    # Create feature matrix
    X = full_data[available_numeric + available_categorical].copy()
    y = full_data['travel_mode'].copy()
    
    # Handle missing values
    for col in available_numeric:
        X[col] = pd.to_numeric(X[col], errors='coerce')
        X[col].fillna(X[col].median(), inplace=True)
    
    for col in available_categorical:
        X[col] = X[col].astype(str)
        mode_value = X[col].mode()[0] if len(X[col].mode()) > 0 else "Unknown"
        X[col].fillna(mode_value, inplace=True)
    
    # One-hot encode categorical features
    if available_categorical:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='first')
        X_categorical_encoded = encoder.fit_transform(X[available_categorical])
        encoded_feature_names = encoder.get_feature_names_out(available_categorical)
        X_categorical_df = pd.DataFrame(X_categorical_encoded, columns=encoded_feature_names, index=X.index)
        X_final = pd.concat([X[available_numeric].reset_index(drop=True), 
                             X_categorical_df.reset_index(drop=True)], axis=1)
    else:
        X_final = X[available_numeric].copy()
    
    # Encode target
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
    
    return {
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'feature_names': list(X_final.columns),
        'target_encoder': le_target,
        'scaler': scaler,
        'full_data': full_data
    }

# Usage
data_dict = preprocess_vista_data(
    "datasets/household_vista_2023_2024.csv",
    "datasets/person_vista_2023_2024.csv", 
    "datasets/trips_vista_2023_2024.csv"
)

print(f"Training data shape: {data_dict['X_train'].shape}")
print(f"Test data shape: {data_dict['X_test'].shape}")
print(f"Number of features: {len(data_dict['feature_names'])}")
print(f"Target classes: {data_dict['target_encoder'].classes_}")
```

### Handling Large Datasets

```python
def process_large_dataset(file_path, chunk_size=50000):
    """Process large VISTA datasets in chunks."""
    
    results = []
    
    # Process file in chunks
    for chunk_num, chunk in enumerate(pd.read_csv(file_path, chunksize=chunk_size)):
        print(f"Processing chunk {chunk_num + 1}...")
        
        # Clean and process chunk
        chunk = clean_columns(chunk)
        chunk["travel_mode"] = chunk["linkmode"].apply(categorize_mode)
        
        # Calculate chunk statistics
        mode_counts = chunk["travel_mode"].value_counts()
        avg_distance = chunk["cumdist"].mean() if "cumdist" in chunk.columns else 0
        
        results.append({
            'chunk': chunk_num + 1,
            'rows': len(chunk),
            'car_trips': mode_counts.get('Car', 0),
            'pt_trips': mode_counts.get('Public Transport', 0),
            'walk_trips': mode_counts.get('Walking', 0),
            'cycle_trips': mode_counts.get('Cycling', 0),
            'avg_distance': avg_distance
        })
    
    # Combine results
    summary = pd.DataFrame(results)
    
    # Calculate totals
    totals = {
        'total_rows': summary['rows'].sum(),
        'total_car': summary['car_trips'].sum(),
        'total_pt': summary['pt_trips'].sum(),
        'total_walk': summary['walk_trips'].sum(),
        'total_cycle': summary['cycle_trips'].sum(),
        'weighted_avg_distance': (summary['avg_distance'] * summary['rows']).sum() / summary['rows'].sum()
    }
    
    return summary, totals

# Usage
chunk_summary, totals = process_large_dataset("datasets/trips_vista_2023_2024.csv")
print("Chunk processing summary:")
print(chunk_summary)
print("\nOverall totals:")
print(totals)
```

---

## Analysis Examples

### Correlation Analysis

```python
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, chi2_contingency
import matplotlib.pyplot as plt
import seaborn as sns

def comprehensive_correlation_analysis(data):
    """Perform comprehensive correlation analysis."""
    
    results = {}
    
    # 1. Numeric correlations
    numeric_vars = ['hhsize', 'totalvehs', 'veh_per_capita', 'triptime', 'travtime', 'cumdist']
    available_numeric = [col for col in numeric_vars if col in data.columns]
    
    if len(available_numeric) >= 2:
        # Ensure numeric types
        for col in available_numeric:
            data[col] = pd.to_numeric(data[col], errors='coerce')
        
        # Calculate correlation matrix
        corr_matrix = data[available_numeric].corr(method='pearson', min_periods=50)
        results['correlation_matrix'] = corr_matrix
        
        # Find strongest correlations
        corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if not pd.isna(corr_matrix.iloc[i, j]):
                    corr_pairs.append({
                        'var1': corr_matrix.columns[i],
                        'var2': corr_matrix.columns[j],
                        'correlation': corr_matrix.iloc[i, j],
                        'abs_correlation': abs(corr_matrix.iloc[i, j])
                    })
        
        corr_pairs_df = pd.DataFrame(corr_pairs).sort_values('abs_correlation', ascending=False)
        results['strongest_correlations'] = corr_pairs_df.head(10)
    
    # 2. Categorical associations
    if 'hhinc_group' in data.columns and 'travel_mode' in data.columns:
        # Income vs Mode contingency table
        contingency_table = pd.crosstab(data['hhinc_group'], data['travel_mode'])
        chi2, p_value, dof, expected = chi2_contingency(contingency_table)
        
        # Cramér's V (effect size)
        n = contingency_table.sum().sum()
        cramers_v = np.sqrt(chi2 / (n * (min(contingency_table.shape) - 1)))
        
        results['income_mode_association'] = {
            'contingency_table': contingency_table,
            'chi2': chi2,
            'p_value': p_value,
            'cramers_v': cramers_v,
            'significant': p_value < 0.05
        }
    
    # 3. Distance by mode analysis
    if 'cumdist' in data.columns and 'travel_mode' in data.columns:
        distance_stats = data.groupby('travel_mode')['cumdist'].agg([
            'count', 'mean', 'median', 'std', 'min', 'max'
        ]).round(3)
        results['distance_by_mode'] = distance_stats
        
        # ANOVA test
        from scipy.stats import f_oneway
        mode_groups = [group['cumdist'].dropna() for name, group in data.groupby('travel_mode')]
        if len(mode_groups) > 1 and all(len(group) > 0 for group in mode_groups):
            f_stat, p_value_anova = f_oneway(*mode_groups)
            results['distance_anova'] = {
                'f_statistic': f_stat,
                'p_value': p_value_anova,
                'significant': p_value_anova < 0.05
            }
    
    return results

# Usage
analysis_results = comprehensive_correlation_analysis(full_data)

# Display results
if 'strongest_correlations' in analysis_results:
    print("Top 5 Strongest Correlations:")
    print(analysis_results['strongest_correlations'].head())

if 'income_mode_association' in analysis_results:
    assoc = analysis_results['income_mode_association']
    print(f"\nIncome-Mode Association:")
    print(f"Chi-square: {assoc['chi2']:.4f}")
    print(f"P-value: {assoc['p_value']:.4e}")
    print(f"Cramér's V: {assoc['cramers_v']:.4f}")
    print(f"Significant: {assoc['significant']}")

if 'distance_by_mode' in analysis_results:
    print("\nDistance Statistics by Mode:")
    print(analysis_results['distance_by_mode'])
```

### Clustering Analysis

```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

def perform_traveler_clustering(data, n_clusters=None):
    """Perform traveler clustering analysis."""
    
    # Aggregate to person level
    person_stats = data.groupby('persid').agg({
        'tripid': 'count',  # number of trips
        'cumdist': ['mean', 'sum'],  # distance metrics
        'travtime': 'mean',  # average travel time
        'travel_mode': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Car',
        'hhsize': 'first',
        'totalvehs': 'first',
        'veh_per_capita': 'first'
    }).reset_index()
    
    # Flatten column names
    person_stats.columns = ['persid', 'num_trips', 'avg_distance', 'total_distance', 
                           'avg_time', 'primary_mode', 'hhsize', 'totalvehs', 'veh_per_capita']
    
    # Select clustering features
    clustering_features = ['num_trips', 'avg_distance', 'total_distance', 'avg_time', 
                          'hhsize', 'totalvehs', 'veh_per_capita']
    
    X = person_stats[clustering_features].fillna(person_stats[clustering_features].median())
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Determine optimal number of clusters if not specified
    if n_clusters is None:
        inertias = []
        K_range = range(2, 11)
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            inertias.append(kmeans.inertia_)
        
        # Simple elbow detection
        deltas = -np.diff(inertias)
        n_clusters = 4  # Default choice
        if len(deltas) > 0:
            first_drop = deltas[0]
            for i, delta in enumerate(deltas, start=2):
                if delta < 0.1 * first_drop:
                    n_clusters = i
                    break
    
    # Final clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    person_stats['cluster'] = kmeans.fit_predict(X_scaled)
    
    # Profile clusters
    cluster_profiles = person_stats.groupby('cluster').agg({
        'num_trips': 'mean',
        'avg_distance': 'mean', 
        'total_distance': 'mean',
        'avg_time': 'mean',
        'hhsize': 'mean',
        'totalvehs': 'mean',
        'veh_per_capita': 'mean',
        'persid': 'count'
    }).round(3)
    
    cluster_profiles.columns = ['Avg_Trips', 'Avg_Distance', 'Total_Distance', 'Avg_Time',
                               'Avg_HH_Size', 'Avg_Vehicles', 'Avg_Veh_Per_Capita', 'Count']
    
    # Mode distribution by cluster
    mode_by_cluster = person_stats.groupby(['cluster', 'primary_mode']).size().unstack(fill_value=0)
    mode_percentages = mode_by_cluster.div(mode_by_cluster.sum(axis=1), axis=0) * 100
    
    # PCA for visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    return {
        'person_data': person_stats,
        'cluster_profiles': cluster_profiles,
        'mode_distribution': mode_percentages,
        'pca_data': X_pca,
        'pca_explained_variance': pca.explained_variance_ratio_,
        'kmeans_model': kmeans,
        'scaler': scaler,
        'n_clusters': n_clusters
    }

# Usage
clustering_results = perform_traveler_clustering(full_data)

print("Cluster Profiles:")
print(clustering_results['cluster_profiles'])

print("\nMode Distribution by Cluster (%):")
print(clustering_results['mode_distribution'].round(1))

# Visualize clusters
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# PCA plot
scatter = ax1.scatter(clustering_results['pca_data'][:, 0], 
                     clustering_results['pca_data'][:, 1],
                     c=clustering_results['person_data']['cluster'], 
                     cmap='viridis', alpha=0.6)
ax1.set_xlabel(f'PC1 ({clustering_results["pca_explained_variance"][0]*100:.1f}% variance)')
ax1.set_ylabel(f'PC2 ({clustering_results["pca_explained_variance"][1]*100:.1f}% variance)')
ax1.set_title('Traveler Clusters (PCA Projection)')
plt.colorbar(scatter, ax=ax1, label='Cluster')

# Cluster sizes
cluster_counts = clustering_results['person_data']['cluster'].value_counts().sort_index()
ax2.bar(range(len(cluster_counts)), cluster_counts.values, color='steelblue', alpha=0.7)
ax2.set_xlabel('Cluster')
ax2.set_ylabel('Number of Travelers')
ax2.set_title('Cluster Sizes')
ax2.set_xticks(range(len(cluster_counts)))

plt.tight_layout()
plt.show()
```

---

## Visualization Examples

### Creating Publication-Quality Plots

```python
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set publication style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 16
})

def create_correlation_heatmap(correlation_matrix, output_path=None):
    """Create a publication-quality correlation heatmap."""
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    
    # Create heatmap
    sns.heatmap(correlation_matrix, 
                mask=mask,
                annot=True, 
                fmt='.3f',
                cmap='RdBu_r',
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": 0.8, "label": "Correlation Coefficient"},
                ax=ax)
    
    ax.set_title('Variable Correlation Matrix', fontweight='bold', pad=20)
    
    # Rotate labels for better readability
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    
    plt.show()
    return fig

def create_mode_distribution_plot(data, output_path=None):
    """Create mode distribution visualization."""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Travel Mode Analysis', fontsize=16, fontweight='bold')
    
    # 1. Overall mode distribution
    mode_counts = data['travel_mode'].value_counts()
    colors = sns.color_palette("husl", len(mode_counts))
    
    axes[0, 0].pie(mode_counts.values, labels=mode_counts.index, autopct='%1.1f%%', 
                   colors=colors, startangle=90)
    axes[0, 0].set_title('Overall Mode Distribution')
    
    # 2. Mode by time period (if available)
    if 'time_period' in data.columns:
        mode_time_ct = pd.crosstab(data['time_period'], data['travel_mode'])
        mode_time_pct = mode_time_ct.div(mode_time_ct.sum(axis=1), axis=0) * 100
        
        mode_time_pct.plot(kind='bar', stacked=True, ax=axes[0, 1], 
                          color=colors[:len(mode_time_pct.columns)])
        axes[0, 1].set_title('Mode Distribution by Time Period')
        axes[0, 1].set_xlabel('Time Period')
        axes[0, 1].set_ylabel('Percentage (%)')
        axes[0, 1].legend(title='Travel Mode', bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 3. Distance by mode boxplot
    if 'cumdist' in data.columns:
        # Filter outliers for better visualization
        q99 = data['cumdist'].quantile(0.99)
        filtered_data = data[data['cumdist'] <= q99]
        
        sns.boxplot(data=filtered_data, x='travel_mode', y='cumdist', ax=axes[1, 0])
        axes[1, 0].set_title('Trip Distance by Mode (99th percentile)')
        axes[1, 0].set_xlabel('Travel Mode')
        axes[1, 0].set_ylabel('Distance (km)')
        axes[1, 0].tick_params(axis='x', rotation=45)
    
    # 4. Travel time by mode
    if 'travtime' in data.columns:
        # Filter outliers
        q99 = data['travtime'].quantile(0.99)
        filtered_data = data[data['travtime'] <= q99]
        
        sns.violinplot(data=filtered_data, x='travel_mode', y='travtime', ax=axes[1, 1])
        axes[1, 1].set_title('Travel Time by Mode (99th percentile)')
        axes[1, 1].set_xlabel('Travel Mode')
        axes[1, 1].set_ylabel('Travel Time (minutes)')
        axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    
    plt.show()
    return fig

def create_model_performance_plot(model_results, output_path=None):
    """Create model performance comparison plot."""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    # 1. Accuracy comparison
    models_sorted = model_results.sort_values('Test_Accuracy')
    bars = axes[0, 0].barh(models_sorted['Model'], models_sorted['Test_Accuracy'], 
                          color='steelblue', alpha=0.7)
    axes[0, 0].set_xlabel('Accuracy')
    axes[0, 0].set_title('Model Accuracy Comparison')
    axes[0, 0].set_xlim([0, 1])
    
    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars, models_sorted['Test_Accuracy'])):
        axes[0, 0].text(min(value + 0.01, 0.98), i, f'{value:.3f}', 
                       va='center', fontweight='bold')
    
    # 2. Precision-Recall-F1 comparison
    x = np.arange(len(model_results))
    width = 0.25
    
    axes[0, 1].bar(x - width, model_results['Precision'], width, 
                  label='Precision', alpha=0.8)
    axes[0, 1].bar(x, model_results['Recall'], width, 
                  label='Recall', alpha=0.8)
    axes[0, 1].bar(x + width, model_results['F1_Score'], width, 
                  label='F1-Score', alpha=0.8)
    
    axes[0, 1].set_xlabel('Model')
    axes[0, 1].set_ylabel('Score')
    axes[0, 1].set_title('Precision, Recall, and F1-Score')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(model_results['Model'], rotation=45, ha='right')
    axes[0, 1].legend()
    axes[0, 1].set_ylim([0, 1])
    
    # 3. Performance radar chart (if multiple metrics available)
    if len(model_results) > 0:
        # Select best model for radar chart
        best_model = model_results.iloc[0]
        metrics = ['Test_Accuracy', 'Precision', 'Recall', 'F1_Score']
        values = [best_model[metric] for metric in metrics]
        
        # Create radar chart
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        values += values[:1]  # Complete the circle
        angles += angles[:1]
        
        axes[1, 0].plot(angles, values, 'o-', linewidth=2, label=best_model['Model'])
        axes[1, 0].fill(angles, values, alpha=0.25)
        axes[1, 0].set_xticks(angles[:-1])
        axes[1, 0].set_xticklabels(metrics)
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].set_title(f'Performance Profile: {best_model["Model"]}')
        axes[1, 0].grid(True)
    
    # 4. Model ranking
    ranking_data = model_results.copy()
    ranking_data['Rank'] = range(1, len(ranking_data) + 1)
    
    # Create ranking table visualization
    axes[1, 1].axis('tight')
    axes[1, 1].axis('off')
    
    table_data = ranking_data[['Rank', 'Model', 'Test_Accuracy', 'F1_Score']].round(4)
    table = axes[1, 1].table(cellText=table_data.values,
                            colLabels=['Rank', 'Model', 'Accuracy', 'F1-Score'],
                            cellLoc='center',
                            loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    axes[1, 1].set_title('Model Ranking')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    
    plt.show()
    return fig

# Usage examples
# create_correlation_heatmap(correlation_matrix, "correlation_heatmap.png")
# create_mode_distribution_plot(full_data, "mode_distribution.png")
# create_model_performance_plot(model_results_df, "model_performance.png")
```

---

## Custom Workflow Examples

### Research Question: Income and Mode Choice

```python
def analyze_income_mode_relationship(data, output_dir="income_analysis"):
    """
    Complete analysis of the relationship between household income and travel mode choice.
    """
    from utils.io import ensure_dir
    from scipy.stats import chi2_contingency
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    # Create output directory
    ensure_dir(output_dir)
    
    # Filter data for analysis
    if 'hhinc_group' not in data.columns or 'travel_mode' not in data.columns:
        print("Required columns not found")
        return None
    
    # Remove missing values
    analysis_data = data[['hhinc_group', 'travel_mode', 'cumdist', 'travtime']].dropna()
    
    results = {}
    
    # 1. Contingency table analysis
    contingency_table = pd.crosstab(analysis_data['hhinc_group'], analysis_data['travel_mode'])
    chi2, p_value, dof, expected = chi2_contingency(contingency_table)
    
    # Effect size (Cramér's V)
    n = contingency_table.sum().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(contingency_table.shape) - 1)))
    
    results['statistical_test'] = {
        'chi2': chi2,
        'p_value': p_value,
        'cramers_v': cramers_v,
        'significant': p_value < 0.05
    }
    
    # Save contingency table
    contingency_table.to_csv(f"{output_dir}/income_mode_contingency.csv")
    
    # 2. Percentage distribution
    percentage_table = contingency_table.div(contingency_table.sum(axis=1), axis=0) * 100
    percentage_table.to_csv(f"{output_dir}/income_mode_percentages.csv")
    
    # 3. Distance analysis by income and mode
    if 'cumdist' in analysis_data.columns:
        distance_analysis = analysis_data.groupby(['hhinc_group', 'travel_mode'])['cumdist'].agg([
            'count', 'mean', 'median', 'std'
        ]).round(3)
        distance_analysis.to_csv(f"{output_dir}/distance_by_income_mode.csv")
        results['distance_analysis'] = distance_analysis
    
    # 4. Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Income and Travel Mode Analysis', fontsize=16, fontweight='bold')
    
    # Mode distribution by income
    percentage_table.plot(kind='bar', stacked=False, ax=axes[0, 0])
    axes[0, 0].set_title('Mode Distribution by Income Group')
    axes[0, 0].set_xlabel('Income Group')
    axes[0, 0].set_ylabel('Percentage (%)')
    axes[0, 0].legend(title='Travel Mode', bbox_to_anchor=(1.05, 1))
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Heatmap of contingency table
    sns.heatmap(percentage_table, annot=True, fmt='.1f', cmap='YlOrRd', ax=axes[0, 1])
    axes[0, 1].set_title('Mode Choice Heatmap (% by Income)')
    axes[0, 1].set_xlabel('Travel Mode')
    axes[0, 1].set_ylabel('Income Group')
    
    # Distance boxplot by income (for car trips)
    if 'cumdist' in analysis_data.columns:
        car_data = analysis_data[analysis_data['travel_mode'] == 'Car']
        if len(car_data) > 0:
            sns.boxplot(data=car_data, x='hhinc_group', y='cumdist', ax=axes[1, 0])
            axes[1, 0].set_title('Car Trip Distance by Income Group')
            axes[1, 0].set_xlabel('Income Group')
            axes[1, 0].set_ylabel('Distance (km)')
            axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Statistical summary
    axes[1, 1].axis('off')
    summary_text = f"""
    Statistical Test Results:
    
    Chi-square statistic: {chi2:.4f}
    P-value: {p_value:.4e}
    Cramér's V: {cramers_v:.4f}
    
    Interpretation:
    {'Significant' if p_value < 0.05 else 'Not significant'} relationship
    between income and mode choice
    
    Effect size: {'Small' if cramers_v < 0.1 else 'Medium' if cramers_v < 0.3 else 'Large'}
    
    Sample size: {n:,} trips
    Income groups: {len(contingency_table)}
    Travel modes: {len(contingency_table.columns)}
    """
    
    axes[1, 1].text(0.1, 0.9, summary_text, transform=axes[1, 1].transAxes, 
                   fontsize=11, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/income_mode_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # 5. Generate report
    report = f"""
    Income and Travel Mode Choice Analysis Report
    ==========================================
    
    Dataset: {len(analysis_data):,} trips
    Income groups: {', '.join(contingency_table.index)}
    Travel modes: {', '.join(contingency_table.columns)}
    
    Statistical Test Results:
    -------------------------
    Chi-square test of independence: χ² = {chi2:.4f}, p = {p_value:.4e}
    Cramér's V (effect size): {cramers_v:.4f}
    
    Interpretation:
    ---------------
    The chi-square test {'shows a significant' if p_value < 0.05 else 'does not show a significant'} 
    relationship between household income and travel mode choice (p {'<' if p_value < 0.05 else '>='} 0.05).
    
    The effect size (Cramér's V = {cramers_v:.4f}) indicates a {'small' if cramers_v < 0.1 else 'medium' if cramers_v < 0.3 else 'large'} 
    association between these variables.
    
    Key Findings:
    -------------
    """
    
    # Add key findings based on data
    for income_group in percentage_table.index:
        dominant_mode = percentage_table.loc[income_group].idxmax()
        percentage = percentage_table.loc[income_group, dominant_mode]
        report += f"- {income_group}: {dominant_mode} is dominant ({percentage:.1f}%)\n"
    
    report += f"""
    
    Limitations:
    ------------
    - Cross-sectional data cannot establish causation
    - Income categories may not capture full socioeconomic variation
    - Other factors (age, location, etc.) may confound the relationship
    - Sample may not be representative of entire population
    
    Files Generated:
    ----------------
    - income_mode_contingency.csv: Raw contingency table
    - income_mode_percentages.csv: Percentage distribution
    - distance_by_income_mode.csv: Distance analysis (if available)
    - income_mode_analysis.png: Comprehensive visualization
    - income_mode_report.txt: This report
    """
    
    with open(f"{output_dir}/income_mode_report.txt", 'w') as f:
        f.write(report)
    
    results['report'] = report
    results['contingency_table'] = contingency_table
    results['percentage_table'] = percentage_table
    
    print("Analysis complete!")
    print(f"Results saved to: {output_dir}/")
    print(f"\nKey finding: {'Significant' if p_value < 0.05 else 'No significant'} relationship found")
    print(f"Effect size: {cramers_v:.4f} ({'small' if cramers_v < 0.1 else 'medium' if cramers_v < 0.3 else 'large'})")
    
    return results

# Usage
income_analysis_results = analyze_income_mode_relationship(full_data, "income_mode_analysis")
```

### Research Question: Vehicle Ownership and Travel Patterns

```python
def analyze_vehicle_ownership_patterns(data, output_dir="vehicle_analysis"):
    """
    Analyze how vehicle ownership affects travel patterns and mode choice.
    """
    from utils.io import ensure_dir
    from utils.aggregations import add_trip_count
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy.stats import pearsonr, f_oneway
    
    ensure_dir(output_dir)
    
    # Add trip count if not present
    if 'trip_count' not in data.columns:
        data = add_trip_count(data, 'persid', 'trip_count')
    
    # Create vehicle ownership categories
    data['vehicle_category'] = pd.cut(data['veh_per_capita'], 
                                     bins=[-0.1, 0, 0.5, 1.0, float('inf')],
                                     labels=['No Vehicle', 'Low Access', 'Medium Access', 'High Access'])
    
    results = {}
    
    # 1. Mode choice by vehicle ownership
    mode_vehicle_ct = pd.crosstab(data['vehicle_category'], data['travel_mode'])
    mode_vehicle_pct = mode_vehicle_ct.div(mode_vehicle_ct.sum(axis=1), axis=0) * 100
    
    results['mode_by_vehicle'] = mode_vehicle_pct
    mode_vehicle_ct.to_csv(f"{output_dir}/mode_by_vehicle_counts.csv")
    mode_vehicle_pct.to_csv(f"{output_dir}/mode_by_vehicle_percentages.csv")
    
    # 2. Trip frequency by vehicle ownership
    person_level = data.groupby('persid').agg({
        'veh_per_capita': 'first',
        'vehicle_category': 'first',
        'trip_count': 'first',
        'cumdist': 'sum',  # total daily distance
        'travtime': 'sum'  # total daily travel time
    }).reset_index()
    
    frequency_stats = person_level.groupby('vehicle_category').agg({
        'trip_count': ['mean', 'median', 'std', 'count'],
        'cumdist': ['mean', 'median', 'std'],
        'travtime': ['mean', 'median', 'std']
    }).round(3)
    
    frequency_stats.to_csv(f"{output_dir}/travel_patterns_by_vehicle_ownership.csv")
    results['frequency_stats'] = frequency_stats
    
    # 3. Statistical tests
    # ANOVA for trip frequency across vehicle categories
    vehicle_groups = [group['trip_count'].dropna() for name, group in person_level.groupby('vehicle_category')]
    f_stat_freq, p_val_freq = f_oneway(*vehicle_groups)
    
    # ANOVA for total distance
    distance_groups = [group['cumdist'].dropna() for name, group in person_level.groupby('vehicle_category')]
    f_stat_dist, p_val_dist = f_oneway(*distance_groups)
    
    # Correlation between vehicles per capita and trip frequency
    corr_freq, p_corr_freq = pearsonr(person_level['veh_per_capita'].dropna(), 
                                     person_level.loc[person_level['veh_per_capita'].notna(), 'trip_count'])
    
    results['statistical_tests'] = {
        'frequency_anova': {'f_stat': f_stat_freq, 'p_value': p_val_freq},
        'distance_anova': {'f_stat': f_stat_dist, 'p_value': p_val_dist},
        'frequency_correlation': {'correlation': corr_freq, 'p_value': p_corr_freq}
    }
    
    # 4. Visualizations
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Vehicle Ownership and Travel Patterns Analysis', fontsize=16, fontweight='bold')
    
    # Mode choice by vehicle ownership
    mode_vehicle_pct.plot(kind='bar', stacked=False, ax=axes[0, 0])
    axes[0, 0].set_title('Mode Choice by Vehicle Ownership')
    axes[0, 0].set_xlabel('Vehicle Access Level')
    axes[0, 0].set_ylabel('Percentage (%)')
    axes[0, 0].legend(title='Travel Mode', bbox_to_anchor=(1.05, 1))
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Trip frequency by vehicle ownership
    sns.boxplot(data=person_level, x='vehicle_category', y='trip_count', ax=axes[0, 1])
    axes[0, 1].set_title('Daily Trip Frequency by Vehicle Ownership')
    axes[0, 1].set_xlabel('Vehicle Access Level')
    axes[0, 1].set_ylabel('Number of Trips')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Total distance by vehicle ownership
    sns.boxplot(data=person_level, x='vehicle_category', y='cumdist', ax=axes[0, 2])
    axes[0, 2].set_title('Daily Travel Distance by Vehicle Ownership')
    axes[0, 2].set_xlabel('Vehicle Access Level')
    axes[0, 2].set_ylabel('Total Distance (km)')
    axes[0, 2].tick_params(axis='x', rotation=45)
    
    # Correlation scatter plot
    axes[1, 0].scatter(person_level['veh_per_capita'], person_level['trip_count'], alpha=0.5)
    axes[1, 0].set_xlabel('Vehicles per Capita')
    axes[1, 0].set_ylabel('Daily Trip Count')
    axes[1, 0].set_title(f'Vehicle Ownership vs Trip Frequency\n(r = {corr_freq:.3f}, p = {p_corr_freq:.3f})')
    
    # Distance correlation
    axes[1, 1].scatter(person_level['veh_per_capita'], person_level['cumdist'], alpha=0.5)
    axes[1, 1].set_xlabel('Vehicles per Capita')
    axes[1, 1].set_ylabel('Daily Total Distance (km)')
    corr_dist, p_corr_dist = pearsonr(person_level['veh_per_capita'].dropna(), 
                                     person_level.loc[person_level['veh_per_capita'].notna(), 'cumdist'])
    axes[1, 1].set_title(f'Vehicle Ownership vs Travel Distance\n(r = {corr_dist:.3f}, p = {p_corr_dist:.3f})')
    
    # Summary statistics table
    axes[1, 2].axis('off')
    summary_stats = person_level.groupby('vehicle_category')['trip_count'].agg(['mean', 'count']).round(2)
    table = axes[1, 2].table(cellText=summary_stats.values,
                            rowLabels=summary_stats.index,
                            colLabels=['Mean Trips', 'Sample Size'],
                            cellLoc='center',
                            loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    axes[1, 2].set_title('Trip Frequency Summary')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/vehicle_ownership_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # 5. Generate comprehensive report
    report = f"""
    Vehicle Ownership and Travel Patterns Analysis
    =============================================
    
    Sample: {len(person_level):,} individuals
    Vehicle ownership distribution:
    {person_level['vehicle_category'].value_counts().to_string()}
    
    Key Findings:
    -------------
    
    1. Mode Choice Patterns:
    """
    
    for category in mode_vehicle_pct.index:
        dominant_mode = mode_vehicle_pct.loc[category].idxmax()
        percentage = mode_vehicle_pct.loc[category, dominant_mode]
        report += f"   - {category}: {dominant_mode} dominant ({percentage:.1f}%)\n"
    
    report += f"""
    
    2. Travel Frequency:
    """
    
    for category in frequency_stats.index:
        mean_trips = frequency_stats.loc[category, ('trip_count', 'mean')]
        report += f"   - {category}: {mean_trips:.2f} trips/day on average\n"
    
    report += f"""
    
    3. Statistical Tests:
    - Trip frequency ANOVA: F = {f_stat_freq:.4f}, p = {p_val_freq:.4e}
      {'Significant' if p_val_freq < 0.05 else 'Not significant'} differences across vehicle ownership levels
    
    - Distance ANOVA: F = {f_stat_dist:.4f}, p = {p_val_dist:.4e}
      {'Significant' if p_val_dist < 0.05 else 'Not significant'} differences in travel distance
    
    - Vehicle ownership vs trip frequency correlation: r = {corr_freq:.4f}, p = {p_corr_freq:.4e}
      {'Significant' if p_corr_freq < 0.05 else 'Not significant'} correlation
    
    Implications:
    -------------
    - Vehicle ownership strongly influences mode choice
    - Higher vehicle access associated with {'more' if corr_freq > 0 else 'fewer'} daily trips
    - Policy implications for public transport and urban planning
    
    Limitations:
    ------------
    - Causality cannot be established from cross-sectional data
    - Vehicle ownership may be proxy for other factors (income, location)
    - Sample representativeness should be considered
    """
    
    with open(f"{output_dir}/vehicle_ownership_report.txt", 'w') as f:
        f.write(report)
    
    results['report'] = report
    results['person_level_data'] = person_level
    
    print("Vehicle ownership analysis complete!")
    print(f"Results saved to: {output_dir}/")
    
    return results

# Usage
vehicle_analysis_results = analyze_vehicle_ownership_patterns(full_data, "vehicle_ownership_analysis")
```

These examples demonstrate how to use the VISTA analysis system for specific research questions, combining multiple components to create comprehensive analyses with statistical testing, visualization, and reporting.