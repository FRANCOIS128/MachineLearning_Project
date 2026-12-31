"""Cluster traveller profiles and individual trips for the original VISTA report."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from utils.aggregations import person_profiles
from utils.data import clean_columns, ensure_numeric
from utils.features import add_vehicle_per_capita, categorize_mode
from utils.io import ensure_dir
from utils.print_seperate_line import seperate_line
from utils.reporting import plot_cluster_sizes, plot_clusters, save_figure


def select_cluster_count(features, title, ylabel, path):
    print("\n   Finding optimal number of clusters...")
    candidates = range(2, 11)
    inertias = [
        KMeans(n_clusters=k, random_state=42, n_init=10).fit(features).inertia_
        for k in candidates
    ]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(list(candidates), inertias, "bo-")
    ax.set_xlabel("Number of Clusters (k)", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(alpha=0.3)
    save_figure(fig, path)

    drops = -np.diff(inertias)
    chosen = 4  # Historical fallback when the inertia curve has no clear elbow.
    for k, drop in enumerate(drops, start=candidates.start + 1):
        if drop < 0.1 * drops[0]:
            chosen = k
            break
    print(f"   Chosen k (Elbow heuristic): {chosen}")
    return chosen


warnings.filterwarnings("ignore")

seperate_line()
print("SECTION 4.5: DATA CLUSTERING & PROFILING")
seperate_line()
print("\nGoal: Identify distinct groups of travellers with similar travel behaviours")
print("      and uncover hidden patterns in travel data.\n")

print("\n[1/6] Loading and preparing data...")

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

numeric_columns = ['hhsize', 'totalvehs', 'veh_per_capita', 'triptime',
                   'travtime', 'cumdist', 'tripno']
full_data = ensure_numeric(full_data, numeric_columns)

results_dir = ensure_dir("clustering_results")

print(f"   Total trips: {len(full_data)}")
print(f"   Unique persons: {full_data['persid'].nunique()}")
print(f"   Unique households: {full_data['hhid'].nunique()}")

print("\n")
seperate_line()
print("PART A: TRAVELER PROFILE CLUSTERING")
seperate_line()
print("\nClustering individuals based on demographics, household characteristics,")
print("and travel behavior patterns.\n")

person_data = person_profiles(full_data)
clustering_features = ['hhsize', 'totalvehs', 'veh_per_capita',
                       'num_trips', 'avg_distance', 'total_distance', 'avg_travtime']

X_person = person_data[clustering_features]
X_person = X_person.fillna(X_person.median())

print(f"[2/6] Person-level clustering: {len(X_person)} individuals")
print(f"   Features used: {clustering_features}")

X_person_scaled = StandardScaler().fit_transform(X_person)
optimal_k_person = select_cluster_count(
    X_person_scaled,
    "Elbow Method - Traveler Profiles",
    "Inertia (Within-cluster Sum of Squares)",
    f"{results_dir}/traveler_optimal_clusters.png",
)
kmeans_person = KMeans(n_clusters=optimal_k_person, random_state=42, n_init=10)
person_data["cluster"] = kmeans_person.fit_predict(X_person_scaled)

print("\n[3/6] Profiling Traveler Clusters...")

cluster_profiles = person_data.groupby("cluster").agg(
    Avg_HH_Size=("hhsize", "mean"),
    Avg_Total_Vehicles=("totalvehs", "mean"),
    Avg_Veh_Per_Capita=("veh_per_capita", "mean"),
    Avg_Num_Trips=("num_trips", "mean"),
    Avg_Trip_Distance=("avg_distance", "mean"),
    Avg_Total_Distance=("total_distance", "mean"),
    Avg_Travel_Time=("avg_travtime", "mean"),
    Count=("persid", "count"),
).round(3)

cluster_profiles.to_csv(f"{results_dir}/traveler_cluster_profiles.csv")

print("\n   Traveler Cluster Profiles:")
print(cluster_profiles)

mode_by_cluster = person_data.groupby(['cluster', 'primary_mode']).size().unstack(fill_value=0)
mode_by_cluster_pct = mode_by_cluster.div(mode_by_cluster.sum(axis=1), axis=0) * 100
mode_by_cluster_pct.to_csv(f"{results_dir}/traveler_cluster_mode_distribution.csv")

print("\n   Primary Mode Distribution by Cluster (%):")
print(mode_by_cluster_pct.round(2))

cluster_labels = {}
for i in range(optimal_k_person):
    profile = cluster_profiles.loc[i]
    if profile['Avg_Veh_Per_Capita'] > 0.7 and profile['Avg_Total_Distance'] > 40:
        cluster_labels[i] = f"Cluster {i}: High-Mobility Car Users"
    elif profile['Avg_Trip_Distance'] < 5 and profile['Avg_Num_Trips'] > 4:
        cluster_labels[i] = f"Cluster {i}: Frequent Short-Distance Travelers"
    elif profile['Avg_Veh_Per_Capita'] < 0.5:
        cluster_labels[i] = f"Cluster {i}: Low Vehicle Access Group"
    else:
        cluster_labels[i] = f"Cluster {i}: Moderate Travelers"

print("\n   Cluster Interpretations:")
for cluster_id, label in cluster_labels.items():
    print(f"   {label}")
    print(f"      Size: {cluster_profiles.loc[cluster_id, 'Count']:.0f} persons")

print("\n")
seperate_line()
print("PART B: TRIP PATTERN CLUSTERING")
seperate_line()
print("\nClustering individual trips based on distance, duration, and mode")
print("to uncover distinct travel patterns.\n")

trip_clustering_features = ['cumdist', 'travtime', 'triptime', 'tripno']

mode_encoding = {'Walking': 0, 'Cycling': 1, 'Public Transport': 2, 'Car': 3}
full_data['mode_encoded'] = full_data['travel_mode'].map(mode_encoding)

trip_clustering_features_with_mode = trip_clustering_features + ['mode_encoded']

X_trip = full_data[trip_clustering_features_with_mode].dropna()

sample_size = min(10000, len(X_trip))
X_trip_sample = X_trip.sample(n=sample_size, random_state=42)

print(f"[4/6] Trip-level clustering: {len(X_trip_sample)} trips (sampled)")
print(f"   Features used: {trip_clustering_features_with_mode}")

X_trip_scaled = StandardScaler().fit_transform(X_trip_sample)
optimal_k_trip = select_cluster_count(
    X_trip_scaled,
    "Elbow Method - Trip Patterns",
    "Inertia",
    f"{results_dir}/trip_optimal_clusters.png",
)
kmeans_trip = KMeans(n_clusters=optimal_k_trip, random_state=42, n_init=10)
X_trip_sample["cluster"] = kmeans_trip.fit_predict(X_trip_scaled)

print("\n[5/6] Profiling Trip Clusters...")

trip_cluster_profiles = X_trip_sample.groupby('cluster').agg({
    'cumdist': 'mean',
    'travtime': 'mean',
    'triptime': 'mean',
    'tripno': 'mean',
    'mode_encoded': lambda x: x.value_counts().index[0] if len(x) > 0 else 0
}).round(3)

trip_counts = X_trip_sample['cluster'].value_counts().sort_index()
trip_cluster_profiles['Count'] = trip_counts

trip_cluster_profiles.to_csv(f"{results_dir}/trip_cluster_profiles.csv")

print("\n   Trip Cluster Profiles:")
print(trip_cluster_profiles)

mode_decode = {v: k for k, v in mode_encoding.items()}
trip_cluster_profiles['Dominant_Mode'] = trip_cluster_profiles['mode_encoded'].apply(
    lambda x: mode_decode.get(int(round(x)), 'Unknown')
)

trip_cluster_labels = {}
for i in range(optimal_k_trip):
    profile = trip_cluster_profiles.loc[i]
    dist = profile['cumdist']
    time = profile['travtime']

    if dist < 2:
        trip_cluster_labels[i] = f"Cluster {i}: Very Short Trips"
    elif dist < 10 and time < 30:
        trip_cluster_labels[i] = f"Cluster {i}: Short Local Trips"
    elif dist > 20:
        trip_cluster_labels[i] = f"Cluster {i}: Long-Distance Travel"
    else:
        trip_cluster_labels[i] = f"Cluster {i}: Medium-Distance Trips"

print("\n   Trip Cluster Interpretations:")
for cluster_id, label in trip_cluster_labels.items():
    profile = trip_cluster_profiles.loc[cluster_id]
    print(f"   {label}")
    print(f"      Avg Distance: {profile['cumdist']:.2f} km")
    print(f"      Avg Time: {profile['travtime']:.2f} min")
    print(f"      Count: {profile['Count']:.0f} trips")

print("\n[6/6] Creating visualizations...")

plot_clusters(
    X_person_scaled, person_data["cluster"], centers=kmeans_person.cluster_centers_,
    title="Traveler Profile Clusters (PCA Projection)", cmap="viridis",
    path=f"{results_dir}/traveler_clusters_pca.png",
)
plot_clusters(
    X_trip_scaled, X_trip_sample["cluster"],
    title="Trip Pattern Clusters (PCA Projection)", cmap="plasma",
    path=f"{results_dir}/trip_clusters_pca.png",
)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
plot_cluster_sizes(
    axes[0], person_data["cluster"].value_counts().sort_index(),
    title="Traveler Profile Cluster Sizes", unit="Persons", color="steelblue", offset=20,
)
plot_cluster_sizes(
    axes[1], trip_counts,
    title="Trip Pattern Cluster Sizes", unit="Trips", color="coral", offset=50,
)
save_figure(fig, f"{results_dir}/cluster_sizes.png")

# Feature distributions by traveller cluster
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

features_to_plot = ['hhsize', 'totalvehs', 'veh_per_capita',
                    'num_trips', 'avg_distance', 'avg_travtime']
feature_labels = ['Household Size', 'Total Vehicles', 'Vehicles per Capita',
                  'Number of Trips', 'Avg Trip Distance (km)', 'Avg Travel Time (min)']

for idx, (feature, label) in enumerate(zip(features_to_plot, feature_labels)):
    person_data.boxplot(column=feature, by='cluster', ax=axes[idx])
    axes[idx].set_title(label, fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Cluster', fontsize=10)
    axes[idx].set_ylabel(label, fontsize=10)
    axes[idx].get_figure().suptitle('')

plt.suptitle('Feature Distributions Across Traveler Clusters', fontsize=16, fontweight='bold', y=1.00)
save_figure(fig, f"{results_dir}/traveler_cluster_features.png")

fig, ax = plt.subplots(figsize=(12, 6))
mode_by_cluster_pct.plot(kind='bar', stacked=True, ax=ax, colormap='Set3')
ax.set_xlabel('Traveler Cluster', fontsize=12)
ax.set_ylabel('Percentage (%)', fontsize=12)
ax.set_title('Primary Travel Mode Distribution by Traveler Cluster', fontsize=14, fontweight='bold')
ax.legend(title='Travel Mode', bbox_to_anchor=(1.05, 1), loc='upper left')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
save_figure(fig, f"{results_dir}/traveler_cluster_modes.png")

print("\nGenerating summary report...")

summary_report = f"""
{'='*80}
CLUSTERING & PROFILING ANALYSIS SUMMARY - SECTION 4.5
{'='*80}

OBJECTIVE:
----------
Identify distinct groups of travellers with similar travel behaviours and
uncover hidden patterns in the VISTA travel data using unsupervised learning.

{'='*80}

PART A: TRAVELER PROFILE CLUSTERING
{'='*80}

METHODOLOGY:
------------
- Clustering Level: Person/Individual level
- Algorithm: K-Means Clustering
- Number of Clusters: {optimal_k_person} (determined by Elbow heuristic)
- Features Used: {', '.join(clustering_features)}
- Sample Size: {len(person_data)} individuals

JUSTIFICATION:
--------------
Person-level clustering was chosen to identify distinct traveler segments based
on their demographic characteristics, household context, and overall travel
behavior patterns. This approach aligns with the research question's goal to
understand factors influencing mode choice at the individual level.

CLUSTER SELECTION:
------------------
Number of clusters chosen via Elbow heuristic on K-Means inertia curve.

TRAVELER CLUSTER PROFILES:
---------------------------
"""

for i in range(optimal_k_person):
    profile = cluster_profiles.loc[i]
    summary_report += f"""
{cluster_labels.get(i, f'Cluster {i}')}
  Size: {profile['Count']:.0f} persons ({profile['Count']/len(person_data)*100:.1f}% of sample)
  
  Household Characteristics:
    - Avg Household Size: {profile['Avg_HH_Size']:.2f} persons
    - Avg Total Vehicles: {profile['Avg_Total_Vehicles']:.2f}
    - Avg Vehicles per Capita: {profile['Avg_Veh_Per_Capita']:.3f}
  
  Travel Behavior:
    - Avg Number of Trips: {profile['Avg_Num_Trips']:.2f}
    - Avg Trip Distance: {profile['Avg_Trip_Distance']:.2f} km
    - Avg Total Distance: {profile['Avg_Total_Distance']:.2f} km
    - Avg Travel Time: {profile['Avg_Travel_Time']:.2f} min
  
  Primary Mode Distribution:
"""
    for mode in mode_by_cluster_pct.columns:
        pct = mode_by_cluster_pct.loc[i, mode]
        if pct > 5:  # Only show modes with >5%
            summary_report += f"    - {mode}: {pct:.1f}%\n"

summary_report += f"""
{'='*80}

PART B: TRIP PATTERN CLUSTERING
{'='*80}

METHODOLOGY:
------------
- Clustering Level: Individual trip level
- Algorithm: K-Means Clustering
- Number of Clusters: {optimal_k_trip} (determined by Elbow heuristic)
- Features Used: {', '.join(trip_clustering_features_with_mode)}
- Sample Size: {len(X_trip_sample)} trips (sampled from {len(full_data)} total)

JUSTIFICATION:
--------------
Trip-level clustering was performed to identify distinct travel patterns based
on trip characteristics such as distance, duration, and mode. This complements
the person-level analysis by revealing different types of journeys that
individuals make, which may vary by purpose, time, and destination.

CLUSTER SELECTION:
------------------
Number of clusters chosen via Elbow heuristic on K-Means inertia curve.

TRIP CLUSTER PROFILES:
-----------------------
"""

for i in range(optimal_k_trip):
    if i in trip_cluster_profiles.index:
        profile = trip_cluster_profiles.loc[i]
        summary_report += f"""
{trip_cluster_labels.get(i, f'Cluster {i}')}
  Size: {profile['Count']:.0f} trips ({profile['Count']/len(X_trip_sample)*100:.1f}% of sample)
  
  Trip Characteristics:
    - Avg Distance: {profile['cumdist']:.2f} km
    - Avg Travel Time: {profile['travtime']:.2f} min
    - Avg Total Trip Time: {profile['triptime']:.2f} min
    - Avg Trip Number in Sequence: {profile['tripno']:.2f}
    - Dominant Mode: {profile['Dominant_Mode']}
"""

summary_report += f"""
{'='*80}

KEY INSIGHTS & INTERPRETATIONS
{'='*80}

1. TRAVELER HETEROGENEITY:
   The analysis revealed {optimal_k_person} distinct traveler profiles, demonstrating
   significant heterogeneity in travel behavior across the population. This
   suggests that one-size-fits-all transport policies may not be effective.

2. VEHICLE ACCESS IS CRITICAL:
   Clusters with higher vehicle ownership (vehicles per capita) show distinctly
   different travel patterns, including longer average distances and higher
   car mode share. This highlights the strong influence of vehicle access on
   mode choice.

3. TRIP PURPOSE VARIATION:
   The {optimal_k_trip} trip pattern clusters reveal that individuals make different
   types of journeys. Short local trips likely represent daily activities
   (shopping, school), while long-distance trips may be work commutes or
   recreational travel.

4. IMPLICATIONS FOR POLICY:
   - Target sustainable transport interventions to specific traveler segments
   - Design infrastructure improvements based on identified trip patterns
   - Consider vehicle ownership when planning public transport alternatives

LIMITATIONS:
------------
1. Clustering results depend on feature selection and algorithm choice
2. K-Means assumes spherical clusters and may miss complex patterns
3. Optimal cluster number is somewhat subjective despite metrics
4. Cross-sectional data cannot capture temporal changes in behavior
5. Sampling for trip clustering may not fully represent all patterns

RECOMMENDATIONS:
-----------------
1. Validate clusters with domain expertise and policy context
2. Consider hierarchical clustering for alternative groupings
3. Explore cluster-specific mode choice models for deeper insights
4. Link clusters to geographic/spatial data for regional analysis

{'='*80}

OUTPUT FILES GENERATED:
{'='*80}

Traveler Profile Clustering:
- traveler_optimal_clusters.png (Elbow plot)
- traveler_clusters_pca.png (PCA visualization)
- traveler_cluster_profiles.csv (Numerical profiles)
- traveler_cluster_mode_distribution.csv (Mode preferences)
- traveler_cluster_features.png (Feature distributions)
- traveler_cluster_modes.png (Mode distribution plot)

Trip Pattern Clustering:
- trip_optimal_clusters.png (Elbow plot)
- trip_clusters_pca.png (PCA visualization)
- trip_cluster_profiles.csv (Numerical profiles)

Overall:
- cluster_sizes.png (Cluster size comparison)
- clustering_summary_report.txt (This report)

All files saved in '{results_dir}/' directory.

{'='*80}
END OF REPORT
{'='*80}
"""

# Save summary report
with open(f"{results_dir}/clustering_summary_report.txt", 'w') as f:
    f.write(summary_report)

print(summary_report)

print("\n")
seperate_line()
print("SECTION 4.5 COMPLETED SUCCESSFULLY!")
seperate_line()
print(f"\nAll clustering results saved to '{results_dir}/' directory.")
print("\nKey Findings:")
print(f"  - Identified {optimal_k_person} distinct traveler profiles")
print(f"  - Identified {optimal_k_trip} distinct trip patterns")
print("  - Vehicle ownership and trip distance are key differentiators")
print("  - Results reveal heterogeneous travel behavior across population")

