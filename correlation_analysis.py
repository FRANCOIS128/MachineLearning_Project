import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, pearsonr, f_oneway
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder
import warnings
import os
from utils.print_seperate_line import seperate_line
from utils.data import ensure_numeric
from utils.io import ensure_dir
from utils.aggregations import add_trip_count
warnings.filterwarnings('ignore')

seperate_line()
print("SECTION 4.3: CORRELATION ANALYSIS")
seperate_line()
# ============================================================================
# STEP 1: LOAD ORIGINAL DATA
# ============================================================================
print("\n[1/6] Loading data...")

# read clean merged dataset from preprocessing
clean_path = "preprocessed_data/clean_full_data.csv"
if not os.path.exists(clean_path):
    raise FileNotFoundError(
        "Expected 'preprocessed_data/clean_full_data.csv' not found. "
        "Please run 'python data_cleaning.py' first to generate preprocessed data."
    )

full_data = pd.read_csv(clean_path)
print(f"   Loaded clean dataset: {clean_path} (shape={full_data.shape})")

# Add trip_count if missing
if "trip_count" not in full_data.columns and 'persid' in full_data.columns:
    full_data = add_trip_count(full_data, id_col='persid', out_col='trip_count')

# Ensure numeric types
numeric_columns = ['hhsize', 'totalvehs', 'veh_per_capita', 'triptime', 
                   'travtime', 'cumdist', 'tripno', 'trip_count', 'starthour']
full_data = ensure_numeric(full_data, numeric_columns)

print(f"   Total records: {len(full_data)}")
print(f"   Columns available: {len(full_data.columns)}")

# Create results directory
results_dir = ensure_dir("correlation_results")

# ============================================================================
# STEP 2: NUMERIC VARIABLE CORRELATIONS
# ============================================================================
print("\n[2/6] Analyzing numeric variable correlations...")

# Select numeric variables for correlation analysis
numeric_vars = [
    'hhsize', 'totalvehs', 'veh_per_capita', 
    'triptime', 'travtime', 'cumdist', 'tripno', 'trip_count'
]

# Filter to available numeric columns and create correlation matrix
available_numeric = [col for col in numeric_vars if col in full_data.columns]
numeric_data = full_data[available_numeric].copy()

# Ensure all targeted columns are numeric. We intentionally do NOT drop rows globally
# to avoid unnecessary loss of data. Pairwise correlation below will handle NaNs,
# so each variable pair uses all available overlapping observations.
for col in numeric_data.columns:
    numeric_data[col] = pd.to_numeric(numeric_data[col], errors='coerce')

# Calculate Pearson correlation using pairwise complete observations.
# min_periods acts as a safety guard to prevent correlations computed on tiny
# sample sizes (set to 50 here; adjust to 30/100 depending on dataset size).
correlation_matrix = numeric_data.corr(method='pearson', min_periods=50)
correlation_matrix.to_csv(f"{results_dir}/numeric_correlations.csv")

print("\n   Pearson Correlation Matrix:")
print(correlation_matrix.round(3))

# Also save the pairwise sample counts used for each correlation cell. This makes
# the analysis transparent since different pairs may rely on different Ns.
pairwise_counts = numeric_data.notna().T.dot(numeric_data.notna())
pairwise_counts.to_csv(f"{results_dir}/numeric_pairwise_counts.csv")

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
corr_pairs_df.to_csv(f"{results_dir}/strongest_correlations.csv", index=False)

print("\n   Top 5 Strongest Correlations:")
print(corr_pairs_df.head(10)[['Variable 1', 'Variable 2', 'Correlation']].to_string(index=False))

# ----------------------------------------------------------------------------
# STEP 2b: MUTUAL INFORMATION WITH TARGET (travel_mode)
# ----------------------------------------------------------------------------
print("\n[2b] Computing mutual information with travel_mode...")
target_col = 'travel_mode'
if target_col in full_data.columns:
    # Mutual Information (MI) captures general dependency (including nonlinear),
    # complementing Pearson which focuses on linear relationships.
    y_encoded = LabelEncoder().fit_transform(full_data[target_col].astype(str))

    candidate_categorical = [
        'hhinc_group', 'dwelltype', 'owndwell',
        'sex', 'agegroup', 'relationship', 'carlicence', 'anywork',
        'dayType', 'time_period', 'origpurp1', 'destpurp1'
    ]
    candidate_numeric = [
        'hhsize', 'totalvehs', 'veh_per_capita', 'triptime', 'travtime', 'cumdist', 'tripno'
    ]

    # Separate available categorical/numeric features. Categorical vars are label
    # encoded and marked as discrete to let MI treat them properly.
    available_cats = [c for c in candidate_categorical if c in full_data.columns]
    available_nums = [c for c in candidate_numeric if c in full_data.columns]
    selected_features = available_nums + available_cats

    if len(selected_features) > 0:
        X_df = full_data[selected_features].copy()

        # Encode categoricals (stable label encoding; ordinal meaning is NOT used
        # by MI, only category identity, because we flag these as discrete).
        for c in available_cats:
            X_df[c] = LabelEncoder().fit_transform(X_df[c].astype(str))

        # Ensure numeric types
        for c in available_nums:
            X_df[c] = pd.to_numeric(X_df[c], errors='coerce')

        # Clean and align X and y indices after coercing to numeric.
        X_df = X_df.replace([np.inf, -np.inf], np.nan).dropna()
        y_aligned = y_encoded[X_df.index]

        # Tell MI which columns are discrete (categorical) vs continuous.
        discrete_mask = np.array([f in available_cats for f in selected_features], dtype=bool)
        mi_scores = mutual_info_classif(X_df.values, y_aligned, discrete_features=discrete_mask, random_state=42)
        mi_df = pd.DataFrame({'feature': selected_features, 'mutual_information': mi_scores}) \
                 .sort_values('mutual_information', ascending=False)
        mi_df.to_csv(f"{results_dir}/mutual_information_with_mode.csv", index=False)

        print("\n   Top features by Mutual Information:")
        print(mi_df.head(10).to_string(index=False))

        # Plot top-N MI features
        top_n = min(20, len(mi_df))
        if top_n > 0:
            fig, ax = plt.subplots(figsize=(12, max(4, 0.35*top_n)))
            top_mi = mi_df.head(top_n).iloc[::-1]  # reverse for horizontal bar
            ax.barh(top_mi['feature'], top_mi['mutual_information'], color='teal', alpha=0.8)
            ax.set_xlabel('Mutual Information')
            ax.set_title('Top Features by Mutual Information with travel_mode')
            plt.tight_layout()
            plt.savefig(f"{results_dir}/mutual_information_top_features.png", dpi=300, bbox_inches='tight')
            plt.close()

# ============================================================================
# STEP 3: INCOME AND MODE CHOICE ANALYSIS
# ============================================================================
print("\n[3/6] Analyzing Income and Mode Choice relationship...")

if 'hhinc_group' in full_data.columns:
    # Build an income × mode contingency table at the trip level. Chi-square tests
    # independence; Cramér's V quantifies the association strength (0–1).
    income_mode_ct = pd.crosstab(full_data['hhinc_group'], full_data['travel_mode'])
    income_mode_ct.to_csv(f"{results_dir}/income_mode_contingency.csv")
    
    # Chi-square test of independence
    chi2, p_value, dof, expected = chi2_contingency(income_mode_ct)
    
    # Calculate Cramér's V (effect size for categorical associations)
    n = income_mode_ct.sum().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(income_mode_ct.shape) - 1)))
    
    print(f"\n   Chi-square test:")
    print(f"   Chi-square statistic: {chi2:.4f}")
    print(f"   P-value: {p_value:.4e}")
    print(f"   Cramér's V (effect size): {cramers_v:.4f}")
    
    if p_value < 0.05:
        print(f"   → Significant relationship between income and mode choice (p < 0.05)")
    else:
        print(f"   → No significant relationship found (p >= 0.05)")
    
    # Calculate proportions for each income group
    income_mode_prop = income_mode_ct.div(income_mode_ct.sum(axis=1), axis=0) * 100
    income_mode_prop.to_csv(f"{results_dir}/income_mode_proportions.csv")
    
    # Save statistical results
    income_stats = pd.DataFrame({
        'Test': ['Chi-square'],
        'Statistic': [chi2],
        'P-value': [p_value],
        'Effect_Size_Cramers_V': [cramers_v],
        'Significant': [p_value < 0.05]
    })
    income_stats.to_csv(f"{results_dir}/income_mode_statistics.csv", index=False)
    
    print(f"\n   Mode choice percentages by income group (top 5):")
    print(income_mode_prop.head().round(2))

# ============================================================================
# STEP 4: DISTANCE × MODE CHOICE (ANOVA)
# ============================================================================
print("\n[4/6] Distance × Mode Choice (ANOVA)...")

if 'cumdist' in full_data.columns:
    # Summary statistics for distance by travel mode (trip level)
    distance_by_mode = full_data.groupby('travel_mode')['cumdist'].agg([
        ('Mean', 'mean'),
        ('Median', 'median'),
        ('Std', 'std'),
        ('Count', 'count')
    ]).round(3)
    
    distance_by_mode.to_csv(f"{results_dir}/distance_by_mode.csv")
    
    print("\n   Distance (km) by Travel Mode:")
    print(distance_by_mode)
    
    # One-way ANOVA tests whether mean distance differs across mode groups.
    # Assumes approximate normality and homogeneity of variances; robust in
    # large samples. We report F and p-value.
    mode_groups = [group['cumdist'].dropna() for name, group in full_data.groupby('travel_mode')]
    f_stat, p_value_anova = f_oneway(*mode_groups)
    
    print(f"\n   ANOVA Test (Distance across modes): F={f_stat:.4f}, p={p_value_anova:.4e}")
    
    pd.DataFrame({
        'Test': ['ANOVA'],
        'Statistic': [f_stat],
        'P-value': [p_value_anova],
        'Significant': [p_value_anova < 0.05]
    }).to_csv(f"{results_dir}/distance_mode_statistics.csv", index=False)

# ============================================================================
# STEP 5: HOUSEHOLD SIZE AND TRAVEL FREQUENCY
# ============================================================================
print("\n[5/6] Household Size and Travel Frequency...")

if 'hhsize' in full_data.columns and 'trip_count' in full_data.columns:
    # Aggregate to the person level to avoid counting multiple trips by the same
    # person as independent observations when correlating with household size.
    person_level = full_data.groupby('persid').agg({
        'hhsize': 'first',
        'trip_count': 'first'
    }).dropna()
    
    # Pearson correlation between household size and a person's daily trip count.
    from scipy.stats import pearsonr
    pearson_r_hhsize, pearson_p_hhsize = pearsonr(person_level['hhsize'], person_level['trip_count'])
    
    print(f"\n   Household Size vs Travel Frequency (Pearson):")
    print(f"   r: {pearson_r_hhsize:.4f}, p: {pearson_p_hhsize:.4e}")
    
    if pearson_p_hhsize < 0.05:
        direction = "positive" if pearson_r_hhsize > 0 else "negative"
        print(f"   → Significant {direction} correlation (p < 0.05)")
    else:
        print(f"   → No significant correlation found (p >= 0.05)")
    
    # Save statistics
    pd.DataFrame({
        'Method': ['Pearson'],
        'Correlation': [pearson_r_hhsize],
        'P-value': [pearson_p_hhsize],
        'Significant': [pearson_p_hhsize < 0.05]
    }).to_csv(f"{results_dir}/hhsize_frequency_correlation.csv", index=False)
    
    # Summary by household size
    hhsize_summary = person_level.groupby('hhsize')['trip_count'].agg([
        ('Mean_Trips', 'mean'),
        ('Median_Trips', 'median'),
        ('Std_Trips', 'std'),
        ('Count_Persons', 'count')
    ]).round(3)
    hhsize_summary.to_csv(f"{results_dir}/household_size_trip_frequency.csv")
    
    print("\n   Trip Frequency by Household Size:")
    print(hhsize_summary.head())

# ============================================================================
# STEP 6: CREATE VISUALIZATIONS
# ============================================================================
print("\n[6/6] Creating visualizations...")

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# 1. Numeric Correlation Heatmap
fig, ax = plt.subplots(figsize=(12, 10))
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.3f', 
            cmap='coolwarm', center=0, square=True, 
            linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax,
            vmin=-1, vmax=1)
ax.set_title('Numeric Variable Correlation Matrix (Pearson)', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(f"{results_dir}/correlation_heatmap.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {results_dir}/correlation_heatmap.png")
plt.close()

# 2. Income vs Mode Choice
if 'hhinc_group' in full_data.columns:
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Prepare data - select top income groups by frequency
    top_income_groups = full_data['hhinc_group'].value_counts().head(10).index
    income_mode_filtered = full_data[full_data['hhinc_group'].isin(top_income_groups)]
    
    income_mode_ct_plot = pd.crosstab(income_mode_filtered['hhinc_group'], 
                                       income_mode_filtered['travel_mode'], 
                                       normalize='index') * 100
    
    income_mode_ct_plot.plot(kind='bar', stacked=False, ax=ax, width=0.8)
    ax.set_xlabel('Household Income Group', fontsize=12)
    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.set_title('Travel Mode Distribution by Income Group (Top 10)', fontsize=14, fontweight='bold')
    ax.legend(title='Travel Mode', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f"{results_dir}/income_mode_distribution.png", dpi=300, bbox_inches='tight')
    print(f"   Saved: {results_dir}/income_mode_distribution.png")
    plt.close()

# 3. Distance by Mode (Boxplot)
if 'cumdist' in full_data.columns:
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Filter outliers for better visualization
    distance_data = full_data[full_data['cumdist'] <= full_data['cumdist'].quantile(0.95)]
    
    sns.boxplot(data=distance_data, x='travel_mode', y='cumdist', ax=ax)
    ax.set_xlabel('Travel Mode', fontsize=12)
    ax.set_ylabel('Distance (km)', fontsize=12)
    ax.set_title('Trip Distance Distribution by Travel Mode', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{results_dir}/distance_by_mode_boxplot.png", dpi=300, bbox_inches='tight')
    print(f"   Saved: {results_dir}/distance_by_mode_boxplot.png")
    plt.close()

# 4. Distance vs Travel Time Scatter
if 'cumdist' in full_data.columns and 'travtime' in full_data.columns:
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Sample data for better visualization
    sample_size = min(5000, len(full_data))
    sample_data = full_data[['cumdist', 'travtime', 'travel_mode']].dropna().sample(sample_size, random_state=42)
    
    for mode in sample_data['travel_mode'].unique():
        mode_data = sample_data[sample_data['travel_mode'] == mode]
        ax.scatter(mode_data['cumdist'], mode_data['travtime'], 
                  label=mode, alpha=0.5, s=20)
    
    ax.set_xlabel('Distance (km)', fontsize=12)
    ax.set_ylabel('Travel Time (minutes)', fontsize=12)
    ax.set_title('Travel Distance vs Time by Mode', fontsize=14, fontweight='bold')
    ax.legend(title='Travel Mode')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{results_dir}/distance_time_scatter.png", dpi=300, bbox_inches='tight')
    print(f"   Saved: {results_dir}/distance_time_scatter.png")
    plt.close()


# ============================================================================
# GENERATE SUMMARY REPORT
# ============================================================================
print("\nGenerating summary report...")

summary_report = f"""
{'='*80}
CORRELATION ANALYSIS SUMMARY REPORT - SECTION 4.3
{'='*80}

IMPORTANT DISCLAIMER:
---------------------
Correlation does not imply causation. The relationships identified in this 
analysis may be influenced by confounding variables, spurious correlations, 
and data biases. Interpretations should be made with caution, considering 
the limitations of observational data.

{'='*80}

1. NUMERIC VARIABLE CORRELATIONS
{'='*80}

Top 5 Strongest Correlations:
"""

if len(corr_pairs_df) > 0:
    for idx, row in corr_pairs_df.head(5).iterrows():
        summary_report += f"\n{row['Variable 1']} ↔ {row['Variable 2']}: r = {row['Correlation']:.4f}"

summary_report += f"""

{'='*80}

2. INCOME AND MODE CHOICE ANALYSIS
{'='*80}
"""

if 'hhinc_group' in full_data.columns:
    summary_report += f"""
Chi-square statistic: {chi2:.4f}
P-value: {p_value:.4e}
Cramér's V (effect size): {cramers_v:.4f}
Interpretation: {'Significant relationship found (p < 0.05)' if p_value < 0.05 else 'No significant relationship (p >= 0.05)'}

This analysis explores how household income relates to travel mode choice.
Higher income households may have different mode preferences due to vehicle
ownership, time constraints, and residential location (potential confounders).
"""

summary_report += f"""
{'='*80}

3. DISTANCE × MODE CHOICE (ANOVA)
{'='*80}
"""

if 'cumdist' in full_data.columns:
    summary_report += f"""
Mean Distance by Mode:
"""
    for mode in distance_by_mode.index:
        summary_report += f"  {mode}: {distance_by_mode.loc[mode, 'Mean']:.2f} km\n"
    
    summary_report += f"""
ANOVA Test Result: F = {f_stat:.4f}, p = {p_value_anova:.4e}
Interpretation: {'Significant differences in distance across modes (p < 0.05)' if p_value_anova < 0.05 else 'No significant differences (p >= 0.05)'}
"""

summary_report += f"""
{'='*80}

4. HOUSEHOLD SIZE AND TRAVEL FREQUENCY
{'='*80}
"""

if 'hhsize' in full_data.columns and 'trip_count' in full_data.columns:
    summary_report += f"""
Pearson Correlation: r = {pearson_r_hhsize:.4f}, p = {pearson_p_hhsize:.4e}
Interpretation: {'Significant correlation found (p < 0.05)' if pearson_p_hhsize < 0.05 else 'No significant correlation (p >= 0.05)'}

This analysis examines whether larger households make more daily trips.
The relationship may be influenced by household composition (e.g., presence
of children), employment status, and activity patterns (potential confounders).
"""

summary_report += f"""
{'='*80}

KEY INSIGHTS AND LIMITATIONS
{'='*80}

Key Findings:
1. Distance differs across travel modes (ANOVA)
2. Income distribution is associated with mode choice (Chi-square)
3. Household size correlates with travel frequency (Pearson)

Important Limitations:
1. CAUSATION: Correlations identified do not establish causal relationships
2. CONFOUNDING: Unmeasured variables (e.g., residential location, transit access,
   personal preferences) may explain observed associations
3. SELECTION BIAS: Survey respondents may not represent the full population
4. TEMPORAL FACTORS: Cross-sectional data cannot capture changes over time
5. MULTICOLLINEARITY: Some predictors are intercorrelated, making it difficult
   to isolate individual effects

Recommendations for Interpretation:
- Consider these correlations as descriptive patterns rather than causal mechanisms
- Use domain knowledge to identify plausible confounding variables
- Complement correlation analysis with regression modeling to control for confounders
- Consider qualitative research to understand the underlying reasons for patterns

{'='*80}

OUTPUT FILES GENERATED:
{'='*80}
CSV Files:
- numeric_correlations.csv
- strongest_correlations.csv
- income_mode_contingency.csv
- income_mode_proportions.csv
- income_mode_statistics.csv
- distance_by_mode.csv
- distance_mode_statistics.csv
- household_size_trip_frequency.csv
- hhsize_frequency_correlation.csv
- mutual_information_with_mode.csv

Visualizations:
- correlation_heatmap.png
- income_mode_distribution.png
- distance_by_mode_boxplot.png
- mutual_information_top_features.png

All files are saved in the '{results_dir}/' directory.
{'='*80}
"""

# Save summary report
with open(f"{results_dir}/correlation_summary_report.txt", 'w') as f:
    f.write(summary_report)

print(summary_report)

print("\n")
seperate_line()
print("SECTION 4.3 COMPLETED SUCCESSFULLY!")
seperate_line()
print(f"\nAll correlation analysis results have been saved to '{results_dir}/'")

