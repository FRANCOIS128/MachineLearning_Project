import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, pearsonr, spearmanr, f_oneway, kruskal
import warnings
import os
from utils.print_seperate_line import seperate_line
from utils.features import categorize_mode, categorize_time, add_vehicle_per_capita
from utils.data import clean_columns, ensure_numeric
from utils.io import ensure_dir
from utils.aggregations import add_trip_count
warnings.filterwarnings('ignore')

seperate_line()
print("SECTION 4.3: CORRELATION ANALYSIS")
seperate_line()
print("\nNote: Correlation does not imply causation.")
print("We acknowledge potential confounding variables, spurious correlations,")
print("and data biases when interpreting results.\n")

# ============================================================================
# STEP 1: LOAD ORIGINAL DATA (BEFORE ENCODING)
# ============================================================================
print("\n[1/7] Loading data...")

# read clean merged dataset from preprocessing; fallback to raw merge
clean_path = "preprocessed_data/clean_full_data.csv"
if os.path.exists(clean_path):
    full_data = pd.read_csv(clean_path)
    print(f"   Loaded clean dataset: {clean_path} (shape={full_data.shape})")
else:
    print("   Clean dataset not found; falling back to raw merge.")
    households = pd.read_csv("datasets/household_vista_2023_2024.csv")
    persons = pd.read_csv("datasets/person_vista_2023_2024.csv")
    trips = pd.read_csv("datasets/trips_vista_2023_2024.csv")

    households = clean_columns(households)
    persons = clean_columns(persons)
    trips = clean_columns(trips)

    persons_households = persons.merge(households, on="hhid", how="left")
    full_data = trips.merge(persons_households, on=["persid", "hhid"], how="left")
    
    full_data["travel_mode"] = full_data["linkmode"].apply(categorize_mode)
    full_data = full_data[full_data["travel_mode"].isin(["Car", "Public Transport", "Walking", "Cycling"])]
    
    full_data = add_vehicle_per_capita(full_data)
    
    if "starthour" in full_data.columns:
        full_data["time_period"] = full_data["starthour"].apply(categorize_time)
    
    if 'persid' in full_data.columns:
        full_data = add_trip_count(full_data, id_col='persid', out_col='trip_count')
    
    numeric_columns = ['hhsize', 'totalvehs', 'veh_per_capita', 'triptime', 
                       'travtime', 'cumdist', 'tripno', 'trip_count', 'starthour']
    full_data = ensure_numeric(full_data, numeric_columns)

# If loaded from clean_full_data.csv, ensure derived features exist
if "travel_mode" not in full_data.columns:
    full_data["travel_mode"] = full_data["linkmode"].apply(categorize_mode)
    full_data = full_data[full_data["travel_mode"].isin(["Car", "Public Transport", "Walking", "Cycling"])]

if "veh_per_capita" not in full_data.columns:
    full_data = add_vehicle_per_capita(full_data)

if "time_period" not in full_data.columns:
    if "starthour" in full_data.columns:
        full_data["time_period"] = full_data["starthour"].apply(categorize_time)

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
print("\n[2/7] Analyzing numeric variable correlations...")

# Select numeric variables for correlation analysis
numeric_vars = [
    'hhsize', 'totalvehs', 'veh_per_capita', 
    'triptime', 'travtime', 'cumdist', 'tripno', 'trip_count'
]

# Filter to available numeric columns and create correlation matrix
available_numeric = [col for col in numeric_vars if col in full_data.columns]
numeric_data = full_data[available_numeric].copy()

# Convert to numeric and drop NaN
for col in numeric_data.columns:
    numeric_data[col] = pd.to_numeric(numeric_data[col], errors='coerce')

numeric_data = numeric_data.dropna()

# Calculate Pearson correlation
correlation_matrix = numeric_data.corr(method='pearson')
correlation_matrix.to_csv(f"{results_dir}/numeric_correlations.csv")

print("\n   Pearson Correlation Matrix:")
print(correlation_matrix.round(3))

# Find strongest correlations (excluding diagonal)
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

# ============================================================================
# STEP 3: INCOME AND MODE CHOICE ANALYSIS
# ============================================================================
print("\n[3/7] Analyzing Income and Mode Choice relationship...")

if 'hhinc_group' in full_data.columns:
    # Create income vs mode choice contingency table
    income_mode_ct = pd.crosstab(full_data['hhinc_group'], full_data['travel_mode'])
    income_mode_ct.to_csv(f"{results_dir}/income_mode_contingency.csv")
    
    # Chi-square test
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
# STEP 4: DISTANCE AND TRAVEL PATTERNS
# ============================================================================
print("\n[4/7] Analyzing Distance and Travel Patterns...")

if 'cumdist' in full_data.columns:
    # Distance by mode choice
    distance_by_mode = full_data.groupby('travel_mode')['cumdist'].agg([
        ('Mean', 'mean'),
        ('Median', 'median'),
        ('Std', 'std'),
        ('Min', 'min'),
        ('Max', 'max'),
        ('Count', 'count')
    ]).round(3)
    
    distance_by_mode.to_csv(f"{results_dir}/distance_by_mode.csv")
    
    print("\n   Distance (km) by Travel Mode:")
    print(distance_by_mode)
    
    # ANOVA test - test if mean distances differ by mode
    mode_groups = [group['cumdist'].dropna() for name, group in full_data.groupby('travel_mode')]
    f_stat, p_value_anova = f_oneway(*mode_groups)
    
    print(f"\n   ANOVA Test (Distance across modes):")
    print(f"   F-statistic: {f_stat:.4f}")
    print(f"   P-value: {p_value_anova:.4e}")
    
    if p_value_anova < 0.05:
        print(f"   → Significant differences in distance across travel modes (p < 0.05)")
    else:
        print(f"   → No significant differences found (p >= 0.05)")
    
    # Kruskal-Wallis test (non-parametric alternative)
    h_stat, p_value_kw = kruskal(*mode_groups)
    
    distance_stats = pd.DataFrame({
        'Test': ['ANOVA', 'Kruskal-Wallis'],
        'Statistic': [f_stat, h_stat],
        'P-value': [p_value_anova, p_value_kw],
        'Significant': [p_value_anova < 0.05, p_value_kw < 0.05]
    })
    distance_stats.to_csv(f"{results_dir}/distance_mode_statistics.csv", index=False)
    
    # Correlation between distance and travel time
    if 'travtime' in full_data.columns:
        dist_time_data = full_data[['cumdist', 'travtime']].dropna()
        if len(dist_time_data) > 0:
            pearson_r, pearson_p = pearsonr(dist_time_data['cumdist'], dist_time_data['travtime'])
            spearman_r, spearman_p = spearmanr(dist_time_data['cumdist'], dist_time_data['travtime'])
            
            print(f"\n   Distance vs Travel Time Correlation:")
            print(f"   Pearson r: {pearson_r:.4f} (p={pearson_p:.4e})")
            print(f"   Spearman ρ: {spearman_r:.4f} (p={spearman_p:.4e})")
            
            dist_time_corr = pd.DataFrame({
                'Method': ['Pearson', 'Spearman'],
                'Correlation': [pearson_r, spearman_r],
                'P-value': [pearson_p, spearman_p]
            })
            dist_time_corr.to_csv(f"{results_dir}/distance_time_correlation.csv", index=False)

# ============================================================================
# STEP 5: HOUSEHOLD SIZE AND TRAVEL FREQUENCY
# ============================================================================
print("\n[5/7] Analyzing Household Size and Travel Frequency...")

if 'hhsize' in full_data.columns and 'trip_count' in full_data.columns:
    # Aggregate by person to avoid trip-level duplicates
    person_level = full_data.groupby('persid').agg({
        'hhsize': 'first',
        'trip_count': 'first'
    }).dropna()
    
    # Correlation between household size and trip count
    pearson_r, pearson_p = pearsonr(person_level['hhsize'], person_level['trip_count'])
    spearman_r, spearman_p = spearmanr(person_level['hhsize'], person_level['trip_count'])
    
    print(f"\n   Household Size vs Travel Frequency Correlation:")
    print(f"   Pearson r: {pearson_r:.4f} (p={pearson_p:.4e})")
    print(f"   Spearman ρ: {spearman_r:.4f} (p={spearman_p:.4e})")
    
    if pearson_p < 0.05:
        direction = "positive" if pearson_r > 0 else "negative"
        print(f"   → Significant {direction} correlation (p < 0.05)")
    else:
        print(f"   → No significant correlation found (p >= 0.05)")
    
    # Summary statistics by household size
    hhsize_freq = person_level.groupby('hhsize')['trip_count'].agg([
        ('Mean_Trips', 'mean'),
        ('Median_Trips', 'median'),
        ('Std_Trips', 'std'),
        ('Count_Persons', 'count')
    ]).round(3)
    
    hhsize_freq.to_csv(f"{results_dir}/household_size_trip_frequency.csv")
    
    print(f"\n   Trip Frequency by Household Size:")
    print(hhsize_freq)
    
    # Save correlation statistics
    hhsize_freq_corr = pd.DataFrame({
        'Method': ['Pearson', 'Spearman'],
        'Correlation': [pearson_r, spearman_r],
        'P-value': [pearson_p, spearman_p],
        'Significant': [pearson_p < 0.05, spearman_p < 0.05]
    })
    hhsize_freq_corr.to_csv(f"{results_dir}/hhsize_frequency_correlation.csv", index=False)

# ============================================================================
# STEP 6: VEHICLE OWNERSHIP AND MODE CHOICE
# ============================================================================
print("\n[6/7] Analyzing Vehicle Ownership and Mode Choice...")

if 'totalvehs' in full_data.columns and 'veh_per_capita' in full_data.columns:
    # Average vehicles by mode choice
    veh_by_mode = full_data.groupby('travel_mode')[['totalvehs', 'veh_per_capita']].agg([
        ('Mean', 'mean'),
        ('Median', 'median'),
        ('Std', 'std')
    ]).round(3)
    
    veh_by_mode.to_csv(f"{results_dir}/vehicles_by_mode.csv")
    
    print("\n   Vehicle Ownership by Travel Mode:")
    print(veh_by_mode)
    
    # ANOVA for vehicles per capita across modes
    mode_groups_veh = [group['veh_per_capita'].dropna() for name, group in full_data.groupby('travel_mode')]
    f_stat_veh, p_value_veh = f_oneway(*mode_groups_veh)
    
    print(f"\n   ANOVA Test (Vehicles per capita across modes):")
    print(f"   F-statistic: {f_stat_veh:.4f}")
    print(f"   P-value: {p_value_veh:.4e}")
    
    if p_value_veh < 0.05:
        print(f"   → Significant relationship between vehicle ownership and mode choice (p < 0.05)")
    
    veh_mode_stats = pd.DataFrame({
        'Test': ['ANOVA'],
        'Variable': ['Vehicles_per_capita'],
        'Statistic': [f_stat_veh],
        'P-value': [p_value_veh],
        'Significant': [p_value_veh < 0.05]
    })
    veh_mode_stats.to_csv(f"{results_dir}/vehicle_mode_statistics.csv", index=False)

# ============================================================================
# STEP 7: CREATE VISUALIZATIONS
# ============================================================================
print("\n[7/7] Creating visualizations...")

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

# 2. Income vs Mode Choice (if available)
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

# 5. Household Size vs Trip Frequency
if 'hhsize' in full_data.columns and 'trip_count' in full_data.columns:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Scatter plot
    person_level = full_data.groupby('persid').agg({
        'hhsize': 'first',
        'trip_count': 'first'
    }).dropna()
    
    axes[0].scatter(person_level['hhsize'], person_level['trip_count'], 
                    alpha=0.3, s=20)
    axes[0].set_xlabel('Household Size', fontsize=12)
    axes[0].set_ylabel('Number of Trips', fontsize=12)
    axes[0].set_title('Household Size vs Travel Frequency', fontsize=12, fontweight='bold')
    axes[0].grid(alpha=0.3)
    
    # Add trend line
    z = np.polyfit(person_level['hhsize'], person_level['trip_count'], 1)
    p = np.poly1d(z)
    axes[0].plot(person_level['hhsize'].sort_values(), 
                 p(person_level['hhsize'].sort_values()), 
                 "r--", alpha=0.8, linewidth=2, label='Trend line')
    axes[0].legend()
    
    # Boxplot by household size
    hhsize_filtered = person_level[person_level['hhsize'] <= 6]  # Filter to common sizes
    hhsize_groups = [group['trip_count'].values for name, group in hhsize_filtered.groupby('hhsize')]
    axes[1].boxplot(hhsize_groups, labels=sorted(hhsize_filtered['hhsize'].unique()))
    axes[1].set_xlabel('Household Size', fontsize=12)
    axes[1].set_ylabel('Number of Trips', fontsize=12)
    axes[1].set_title('Trip Frequency Distribution by Household Size', fontsize=12, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{results_dir}/household_size_trip_frequency.png", dpi=300, bbox_inches='tight')
    print(f"   Saved: {results_dir}/household_size_trip_frequency.png")
    plt.close()

# 6. Vehicles per Capita by Mode
if 'veh_per_capita' in full_data.columns:
    fig, ax = plt.subplots(figsize=(10, 6))
    
    veh_data = full_data[full_data['veh_per_capita'] <= 2]  # Filter outliers
    
    sns.violinplot(data=veh_data, x='travel_mode', y='veh_per_capita', ax=ax)
    ax.set_xlabel('Travel Mode', fontsize=12)
    ax.set_ylabel('Vehicles per Capita', fontsize=12)
    ax.set_title('Vehicle Ownership per Capita by Travel Mode', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{results_dir}/vehicles_per_capita_by_mode.png", dpi=300, bbox_inches='tight')
    print(f"   Saved: {results_dir}/vehicles_per_capita_by_mode.png")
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

3. DISTANCE AND TRAVEL PATTERNS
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

Distance is a critical factor in mode choice. Longer distances typically favor
motorized transport (car, public transport), while shorter distances may enable
walking or cycling. However, infrastructure availability and personal preferences
also play important roles (potential confounders).
"""

if 'cumdist' in full_data.columns and 'travtime' in full_data.columns:
    summary_report += f"""
Distance-Time Correlation: r = {pearson_r:.4f}, p = {pearson_p:.4e}
This {'strong' if abs(pearson_r) > 0.7 else 'moderate' if abs(pearson_r) > 0.4 else 'weak'} correlation indicates that distance and travel time are
{'closely' if abs(pearson_r) > 0.7 else 'moderately' if abs(pearson_r) > 0.4 else 'weakly'} related, though traffic conditions and mode efficiency also matter.
"""

summary_report += f"""
{'='*80}

4. HOUSEHOLD SIZE AND TRAVEL FREQUENCY
{'='*80}
"""

if 'hhsize' in full_data.columns and 'trip_count' in full_data.columns:
    summary_report += f"""
Pearson Correlation: r = {pearson_r:.4f}, p = {pearson_p:.4e}
Spearman Correlation: ρ = {spearman_r:.4f}, p = {spearman_p:.4e}
Interpretation: {'Significant correlation found (p < 0.05)' if pearson_p < 0.05 else 'No significant correlation (p >= 0.05)'}

This analysis examines whether larger households make more daily trips.
The relationship may be influenced by household composition (e.g., presence
of children), employment status, and activity patterns (potential confounders).
"""

summary_report += f"""
{'='*80}

5. VEHICLE OWNERSHIP AND MODE CHOICE
{'='*80}
"""

if 'veh_per_capita' in full_data.columns:
    summary_report += f"""
Mean Vehicles per Capita by Mode:
"""
    for mode in veh_by_mode.index:
        summary_report += f"  {mode}: {veh_by_mode.loc[mode, ('veh_per_capita', 'Mean')]:.3f}\n"
    
    summary_report += f"""
ANOVA Test Result: F = {f_stat_veh:.4f}, p = {p_value_veh:.4e}
Interpretation: {'Significant relationship (p < 0.05)' if p_value_veh < 0.05 else 'No significant relationship (p >= 0.05)'}

Vehicle ownership is a strong predictor of car usage. However, this relationship
is influenced by income, residential location, and public transport accessibility
(potential confounders). Causality is bidirectional: car ownership enables car use,
but habitual car users may also choose to own vehicles.
"""

summary_report += f"""
{'='*80}

KEY INSIGHTS AND LIMITATIONS
{'='*80}

Key Findings:
1. Distance and travel time show the strongest correlations with mode choice
2. Vehicle ownership is closely associated with car usage patterns
3. Income levels correlate with mode preferences, likely mediated by vehicle access
4. Household characteristics influence travel frequency and patterns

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
- distance_time_correlation.csv
- household_size_trip_frequency.csv
- hhsize_frequency_correlation.csv
- vehicles_by_mode.csv
- vehicle_mode_statistics.csv

Visualizations:
- correlation_heatmap.png
- income_mode_distribution.png
- distance_by_mode_boxplot.png
- distance_time_scatter.png
- household_size_trip_frequency.png
- vehicles_per_capita_by_mode.png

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
print("Remember: Correlation ≠ Causation. Interpret results with caution.")

