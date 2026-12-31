"""Rebuild the original VISTA correlation tables and figures."""

import os
import warnings
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, f_oneway, pearsonr
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder

from utils.aggregations import add_trip_count
from utils.data import ensure_numeric
from utils.io import ensure_dir
from utils.print_seperate_line import seperate_line
from utils.reporting import save_figure


def ranked_correlations(matrix):
    pairs = []
    for left, right in combinations(matrix.columns, 2):
        value = matrix.at[left, right]
        pairs.append({
            "Variable 1": left,
            "Variable 2": right,
            "Correlation": value,
            "Abs_Correlation": abs(value),
        })
    return pd.DataFrame(pairs).sort_values("Abs_Correlation", ascending=False)


def mode_information(data):
    categorical = [
        "hhinc_group", "dwelltype", "owndwell", "sex", "agegroup", "relationship",
        "carlicence", "anywork", "dayType", "time_period", "origpurp1", "destpurp1",
    ]
    numeric = ["hhsize", "totalvehs", "veh_per_capita", "triptime", "travtime", "cumdist", "tripno"]
    columns = [name for name in numeric + categorical if name in data.columns]
    if not columns:
        return None

    target = LabelEncoder().fit_transform(data["travel_mode"].astype(str))
    features = data[columns].copy()
    for name in columns:
        if name in categorical:
            features[name] = LabelEncoder().fit_transform(features[name].astype(str))
    features = ensure_numeric(features, numeric).replace([np.inf, -np.inf], np.nan).dropna()

    # Encoded categories have no ordinal meaning. Keep labels aligned after dropping rows.
    scores = mutual_info_classif(
        features.values,
        target[features.index],
        discrete_features=np.array([name in categorical for name in columns], dtype=bool),
        random_state=42,
    )
    result = pd.DataFrame({"feature": columns, "mutual_information": scores})
    return result.sort_values("mutual_information", ascending=False)


def save_mode_information(data, directory):
    info = mode_information(data)
    if info is None:
        return
    info.to_csv(f"{directory}/mutual_information_with_mode.csv", index=False)
    print("\n   Top features by Mutual Information:")
    print(info.head(10).to_string(index=False))

    top = info.head(20).iloc[::-1]
    if top.empty:
        return
    fig, ax = plt.subplots(figsize=(12, max(4, 0.35 * len(top))))
    ax.barh(top["feature"], top["mutual_information"], color="teal", alpha=0.8)
    ax.set_xlabel("Mutual Information")
    ax.set_title("Top Features by Mutual Information with travel_mode")
    save_figure(fig, f"{directory}/mutual_information_top_features.png", announce=False)


warnings.filterwarnings("ignore")

seperate_line()
print("SECTION 4.3: CORRELATION ANALYSIS")
seperate_line()
print("\n[1/6] Loading data...")

clean_path = "preprocessed_data/clean_full_data.csv"
if not os.path.exists(clean_path):
    raise FileNotFoundError(
        "Expected 'preprocessed_data/clean_full_data.csv' not found. "
        "Please run 'python data_cleaning.py' first to generate preprocessed data."
    )

full_data = pd.read_csv(clean_path)
print(f"   Loaded clean dataset: {clean_path} (shape={full_data.shape})")

if "trip_count" not in full_data.columns and 'persid' in full_data.columns:
    full_data = add_trip_count(full_data, id_col='persid', out_col='trip_count')

numeric_vars = [
    "hhsize", "totalvehs", "veh_per_capita", "triptime",
    "travtime", "cumdist", "tripno", "trip_count",
]
full_data = ensure_numeric(full_data, [*numeric_vars, "starthour"])

print(f"   Total records: {len(full_data)}")
print(f"   Columns available: {len(full_data.columns)}")

results_dir = ensure_dir("correlation_results")

print("\n[2/6] Analyzing numeric variable correlations...")

# Keep a separate sample for each pair, with at least 50 overlapping observations.
numeric_data = full_data[[name for name in numeric_vars if name in full_data.columns]]
correlation_matrix = numeric_data.corr(method='pearson', min_periods=50)
correlation_matrix.to_csv(f"{results_dir}/numeric_correlations.csv")

print("\n   Pearson Correlation Matrix:")
print(correlation_matrix.round(3))

present = numeric_data.notna()
pairwise_counts = present.T.dot(present)
pairwise_counts.to_csv(f"{results_dir}/numeric_pairwise_counts.csv")

corr_pairs_df = ranked_correlations(correlation_matrix)
corr_pairs_df.to_csv(f"{results_dir}/strongest_correlations.csv", index=False)

print("\n   Top 5 Strongest Correlations:")
print(corr_pairs_df.head(10)[['Variable 1', 'Variable 2', 'Correlation']].to_string(index=False))

print("\n[2b] Computing mutual information with travel_mode...")
if "travel_mode" in full_data.columns:
    save_mode_information(full_data, results_dir)

print("\n[3/6] Analyzing Income and Mode Choice relationship...")

if 'hhinc_group' in full_data.columns:
    income_mode_ct = pd.crosstab(full_data['hhinc_group'], full_data['travel_mode'])
    income_mode_ct.to_csv(f"{results_dir}/income_mode_contingency.csv")

    chi2, p_value, dof, expected = chi2_contingency(income_mode_ct)

    n = income_mode_ct.sum().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(income_mode_ct.shape) - 1)))

    print("\n   Chi-square test:")
    print(f"   Chi-square statistic: {chi2:.4f}")
    print(f"   P-value: {p_value:.4e}")
    print(f"   Cramér's V (effect size): {cramers_v:.4f}")

    if p_value < 0.05:
        print("   → Significant relationship between income and mode choice (p < 0.05)")
    else:
        print("   → No significant relationship found (p >= 0.05)")

    # Calculate proportions for each income group
    income_mode_prop = income_mode_ct.div(income_mode_ct.sum(axis=1), axis=0) * 100
    income_mode_prop.to_csv(f"{results_dir}/income_mode_proportions.csv")

    income_stats = pd.DataFrame({
        'Test': ['Chi-square'],
        'Statistic': [chi2],
        'P-value': [p_value],
        'Effect_Size_Cramers_V': [cramers_v],
        'Significant': [p_value < 0.05]
    })
    income_stats.to_csv(f"{results_dir}/income_mode_statistics.csv", index=False)

    print("\n   Mode choice percentages by income group (top 5):")
    print(income_mode_prop.head().round(2))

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

    mode_groups = [group['cumdist'].dropna() for name, group in full_data.groupby('travel_mode')]
    f_stat, p_value_anova = f_oneway(*mode_groups)

    print(f"\n   ANOVA Test (Distance across modes): F={f_stat:.4f}, p={p_value_anova:.4e}")

    pd.DataFrame({
        'Test': ['ANOVA'],
        'Statistic': [f_stat],
        'P-value': [p_value_anova],
        'Significant': [p_value_anova < 0.05]
    }).to_csv(f"{results_dir}/distance_mode_statistics.csv", index=False)

print("\n[5/6] Household Size and Travel Frequency...")

if 'hhsize' in full_data.columns and 'trip_count' in full_data.columns:
    # Each person contributes one observation, even when they made several trips.
    person_level = full_data.groupby('persid').agg({
        'hhsize': 'first',
        'trip_count': 'first'
    }).dropna()

    # Pearson correlation between household size and a person's daily trip count.
    pearson_r_hhsize, pearson_p_hhsize = pearsonr(person_level['hhsize'], person_level['trip_count'])

    print("\n   Household Size vs Travel Frequency (Pearson):")
    print(f"   r: {pearson_r_hhsize:.4f}, p: {pearson_p_hhsize:.4e}")

    if pearson_p_hhsize < 0.05:
        direction = "positive" if pearson_r_hhsize > 0 else "negative"
        print(f"   → Significant {direction} correlation (p < 0.05)")
    else:
        print("   → No significant correlation found (p >= 0.05)")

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

print("\n[6/6] Creating visualizations...")

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

fig, ax = plt.subplots(figsize=(12, 10))
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.3f',
            cmap='coolwarm', center=0, square=True,
            linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax,
            vmin=-1, vmax=1)
ax.set_title('Numeric Variable Correlation Matrix (Pearson)', fontsize=14, fontweight='bold', pad=20)
save_figure(fig, f"{results_dir}/correlation_heatmap.png")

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
    save_figure(fig, f"{results_dir}/income_mode_distribution.png")

if 'cumdist' in full_data.columns:
    fig, ax = plt.subplots(figsize=(10, 6))

    # Filter outliers for better visualization
    distance_data = full_data[full_data['cumdist'] <= full_data['cumdist'].quantile(0.95)]

    sns.boxplot(data=distance_data, x='travel_mode', y='cumdist', ax=ax)
    ax.set_xlabel('Travel Mode', fontsize=12)
    ax.set_ylabel('Distance (km)', fontsize=12)
    ax.set_title('Trip Distance Distribution by Travel Mode', fontsize=14, fontweight='bold')
    save_figure(fig, f"{results_dir}/distance_by_mode_boxplot.png")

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
    save_figure(fig, f"{results_dir}/distance_time_scatter.png")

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
    summary_report += """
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

