import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings
import os
from utils.print_seperate_line import seperate_line
warnings.filterwarnings('ignore')

seperate_line()
print("SECTION 4.5: DATA CLUSTERING & PROFILING")
seperate_line()
print("\nGoal: Identify distinct groups of travellers with similar travel behaviours")
print("      and uncover hidden patterns in travel data.\n")

# ============================================================================
# STEP 1: LOAD AND PREPARE DATA
# ============================================================================
print("\n[1/6] Loading and preparing data...")

# Load original datasets
households = pd.read_csv("datasets/household_vista_2023_2024.csv")
persons = pd.read_csv("datasets/person_vista_2023_2024.csv")
trips = pd.read_csv("datasets/trips_vista_2023_2024.csv")

# Clean column names
def clean_columns(df):
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df

households = clean_columns(households)
persons = clean_columns(persons)
trips = clean_columns(trips)

# Merge datasets
persons_households = persons.merge(households, on="hhid", how="left")
full_data = trips.merge(persons_households, on=["persid", "hhid"], how="left")

# Create travel mode categories
def categorize_mode(mode):
    if pd.isna(mode):
        return "Other"
    mode = str(mode).lower()
    if "vehicle" in mode or "car" in mode:
        return "Car"
    elif any(x in mode for x in ["train", "tram", "bus", "public"]):
        return "Public Transport"
    elif "walk" in mode or "pedestrian" in mode:
        return "Walking"
    elif "bicycle" in mode or "bike" in mode or "cycling" in mode:
        return "Cycling"
    else:
        return "Other"

full_data["travel_mode"] = full_data["linkmode"].apply(categorize_mode)
full_data = full_data[full_data["travel_mode"].isin(["Car", "Public Transport", "Walking", "Cycling"])]

# Create derived features
if "hhsize" in full_data.columns and "totalvehs" in full_data.columns:
    full_data["veh_per_capita"] = full_data["totalvehs"] / full_data["hhsize"].replace(0, 1)

# Convert numeric columns
numeric_columns = ['hhsize', 'totalvehs', 'veh_per_capita', 'triptime', 
                   'travtime', 'cumdist', 'tripno']
for col in numeric_columns:
    if col in full_data.columns:
        full_data[col] = pd.to_numeric(full_data[col], errors='coerce')

# Create results directory
results_dir = "clustering_results"
if not os.path.exists(results_dir):
    os.makedirs(results_dir)

print(f"   Total trips: {len(full_data)}")
print(f"   Unique persons: {full_data['persid'].nunique()}")
print(f"   Unique households: {full_data['hhid'].nunique()}")

# ============================================================================
# PART A: TRAVELER PROFILE CLUSTERING (PERSON-LEVEL)
# ============================================================================
print("\n")
seperate_line()
print("PART A: TRAVELER PROFILE CLUSTERING")
seperate_line()
print("\nClustering individuals based on demographics, household characteristics,")
print("and travel behavior patterns.\n")

# Aggregate trip data to person level
person_trip_stats = full_data.groupby('persid').agg({
    'tripid': 'count',  # number of trips
    'cumdist': ['mean', 'sum'],  # average and total distance
    'travtime': 'mean',  # average travel time
    'travel_mode': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Car'  # most common mode
}).reset_index()

person_trip_stats.columns = ['persid', 'num_trips', 'avg_distance', 'total_distance', 
                              'avg_travtime', 'primary_mode']

# Get person-level characteristics (take first occurrence)
person_chars = full_data.groupby('persid').agg({
    'hhsize': 'first',
    'totalvehs': 'first',
    'veh_per_capita': 'first',
    'sex': 'first',
    'agegroup': 'first',
    'carlicence': 'first',
    'anywork': 'first'
}).reset_index()

# Merge person characteristics with trip statistics
person_data = person_chars.merge(person_trip_stats, on='persid', how='left')

# Select features for clustering
clustering_features = ['hhsize', 'totalvehs', 'veh_per_capita', 
                       'num_trips', 'avg_distance', 'total_distance', 'avg_travtime']

# Create feature matrix and handle missing values
X_person = person_data[clustering_features].copy()
X_person = X_person.fillna(X_person.median())

print(f"[2/6] Person-level clustering: {len(X_person)} individuals")
print(f"   Features used: {clustering_features}")

# Standardize features
scaler_person = StandardScaler()
X_person_scaled = scaler_person.fit_transform(X_person)

# Find optimal number of clusters using Elbow Method and Silhouette Score
print("\n   Finding optimal number of clusters...")

inertias = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_person_scaled)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_person_scaled, kmeans.labels_))

# Plot elbow curve and silhouette scores
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Elbow plot
axes[0].plot(K_range, inertias, 'bo-')
axes[0].set_xlabel('Number of Clusters (k)', fontsize=12)
axes[0].set_ylabel('Inertia (Within-cluster Sum of Squares)', fontsize=12)
axes[0].set_title('Elbow Method - Traveler Profiles', fontsize=14, fontweight='bold')
axes[0].grid(alpha=0.3)

# Silhouette plot
axes[1].plot(K_range, silhouette_scores, 'ro-')
axes[1].set_xlabel('Number of Clusters (k)', fontsize=12)
axes[1].set_ylabel('Silhouette Score', fontsize=12)
axes[1].set_title('Silhouette Score - Traveler Profiles', fontsize=14, fontweight='bold')
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{results_dir}/traveler_optimal_clusters.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {results_dir}/traveler_optimal_clusters.png")
plt.close()

# Choose optimal k (based on silhouette score)
optimal_k_person = K_range[np.argmax(silhouette_scores)]
print(f"   Optimal number of clusters (Silhouette): {optimal_k_person}")
print(f"   Best Silhouette Score: {max(silhouette_scores):.4f}")

# Perform final clustering with optimal k
kmeans_person = KMeans(n_clusters=optimal_k_person, random_state=42, n_init=10)
person_data['cluster'] = kmeans_person.fit_predict(X_person_scaled)

# Calculate cluster quality metrics
sil_score = silhouette_score(X_person_scaled, person_data['cluster'])
db_score = davies_bouldin_score(X_person_scaled, person_data['cluster'])
ch_score = calinski_harabasz_score(X_person_scaled, person_data['cluster'])

print(f"\n   Clustering Quality Metrics:")
print(f"   Silhouette Score: {sil_score:.4f} (higher is better, range: -1 to 1)")
print(f"   Davies-Bouldin Score: {db_score:.4f} (lower is better)")
print(f"   Calinski-Harabasz Score: {ch_score:.4f} (higher is better)")

# Profile each cluster
print(f"\n[3/6] Profiling Traveler Clusters...")

cluster_profiles = person_data.groupby('cluster').agg({
    'hhsize': 'mean',
    'totalvehs': 'mean',
    'veh_per_capita': 'mean',
    'num_trips': 'mean',
    'avg_distance': 'mean',
    'total_distance': 'mean',
    'avg_travtime': 'mean',
    'persid': 'count'
}).round(3)

cluster_profiles.columns = ['Avg_HH_Size', 'Avg_Total_Vehicles', 'Avg_Veh_Per_Capita',
                            'Avg_Num_Trips', 'Avg_Trip_Distance', 'Avg_Total_Distance',
                            'Avg_Travel_Time', 'Count']

cluster_profiles.to_csv(f"{results_dir}/traveler_cluster_profiles.csv")

print("\n   Traveler Cluster Profiles:")
print(cluster_profiles)

# Get mode distribution per cluster
mode_by_cluster = person_data.groupby(['cluster', 'primary_mode']).size().unstack(fill_value=0)
mode_by_cluster_pct = mode_by_cluster.div(mode_by_cluster.sum(axis=1), axis=0) * 100
mode_by_cluster_pct.to_csv(f"{results_dir}/traveler_cluster_mode_distribution.csv")

print("\n   Primary Mode Distribution by Cluster (%):")
print(mode_by_cluster_pct.round(2))

# Assign cluster labels based on characteristics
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

# ============================================================================
# PART B: TRIP PATTERN CLUSTERING (TRIP-LEVEL)
# ============================================================================
print("\n")
seperate_line()
print("PART B: TRIP PATTERN CLUSTERING")
seperate_line()
print("\nClustering individual trips based on distance, duration, and mode")
print("to uncover distinct travel patterns.\n")

# Select features for trip clustering
trip_clustering_features = ['cumdist', 'travtime', 'triptime', 'tripno']

# Encode travel mode as numeric
mode_encoding = {'Walking': 0, 'Cycling': 1, 'Public Transport': 2, 'Car': 3}
full_data['mode_encoded'] = full_data['travel_mode'].map(mode_encoding)

trip_clustering_features_with_mode = trip_clustering_features + ['mode_encoded']

# Create feature matrix
X_trip = full_data[trip_clustering_features_with_mode].copy()
X_trip = X_trip.dropna()

# Sample for computational efficiency (optional, if dataset is too large)
sample_size = min(10000, len(X_trip))
X_trip_sample = X_trip.sample(n=sample_size, random_state=42)

print(f"[4/6] Trip-level clustering: {len(X_trip_sample)} trips (sampled)")
print(f"   Features used: {trip_clustering_features_with_mode}")

# Standardize features
scaler_trip = StandardScaler()
X_trip_scaled = scaler_trip.fit_transform(X_trip_sample)

# Find optimal number of clusters
print("\n   Finding optimal number of clusters...")

inertias_trip = []
silhouette_scores_trip = []

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_trip_scaled)
    inertias_trip.append(kmeans.inertia_)
    silhouette_scores_trip.append(silhouette_score(X_trip_scaled, kmeans.labels_))

# Plot
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].plot(K_range, inertias_trip, 'bo-')
axes[0].set_xlabel('Number of Clusters (k)', fontsize=12)
axes[0].set_ylabel('Inertia', fontsize=12)
axes[0].set_title('Elbow Method - Trip Patterns', fontsize=14, fontweight='bold')
axes[0].grid(alpha=0.3)

axes[1].plot(K_range, silhouette_scores_trip, 'ro-')
axes[1].set_xlabel('Number of Clusters (k)', fontsize=12)
axes[1].set_ylabel('Silhouette Score', fontsize=12)
axes[1].set_title('Silhouette Score - Trip Patterns', fontsize=14, fontweight='bold')
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{results_dir}/trip_optimal_clusters.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {results_dir}/trip_optimal_clusters.png")
plt.close()

# Choose optimal k
optimal_k_trip = K_range[np.argmax(silhouette_scores_trip)]
print(f"   Optimal number of clusters (Silhouette): {optimal_k_trip}")
print(f"   Best Silhouette Score: {max(silhouette_scores_trip):.4f}")

# Perform final clustering
kmeans_trip = KMeans(n_clusters=optimal_k_trip, random_state=42, n_init=10)
X_trip_sample['cluster'] = kmeans_trip.fit_predict(X_trip_scaled)

# Calculate quality metrics
sil_score_trip = silhouette_score(X_trip_scaled, X_trip_sample['cluster'])
db_score_trip = davies_bouldin_score(X_trip_scaled, X_trip_sample['cluster'])
ch_score_trip = calinski_harabasz_score(X_trip_scaled, X_trip_sample['cluster'])

print(f"\n   Clustering Quality Metrics:")
print(f"   Silhouette Score: {sil_score_trip:.4f}")
print(f"   Davies-Bouldin Score: {db_score_trip:.4f}")
print(f"   Calinski-Harabasz Score: {ch_score_trip:.4f}")

# Profile trip clusters
print(f"\n[5/6] Profiling Trip Clusters...")

trip_cluster_profiles = X_trip_sample.groupby('cluster').agg({
    'cumdist': 'mean',
    'travtime': 'mean',
    'triptime': 'mean',
    'tripno': 'mean',
    'mode_encoded': lambda x: x.value_counts().index[0] if len(x) > 0 else 0
}).round(3)

# Count trips per cluster
trip_counts = X_trip_sample['cluster'].value_counts().sort_index()
trip_cluster_profiles['Count'] = trip_counts

trip_cluster_profiles.to_csv(f"{results_dir}/trip_cluster_profiles.csv")

print("\n   Trip Cluster Profiles:")
print(trip_cluster_profiles)

# Decode mode
mode_decode = {v: k for k, v in mode_encoding.items()}
trip_cluster_profiles['Dominant_Mode'] = trip_cluster_profiles['mode_encoded'].apply(
    lambda x: mode_decode.get(int(round(x)), 'Unknown')
)

# Interpret clusters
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

# ============================================================================
# STEP 6: VISUALIZATIONS
# ============================================================================
print(f"\n[6/6] Creating visualizations...")

# 1. Traveler Clusters - PCA Visualization
pca_person = PCA(n_components=2)
X_person_pca = pca_person.fit_transform(X_person_scaled)

fig, ax = plt.subplots(figsize=(12, 8))
scatter = ax.scatter(X_person_pca[:, 0], X_person_pca[:, 1], 
                     c=person_data['cluster'], cmap='viridis', 
                     alpha=0.6, s=30)
ax.set_xlabel(f'PC1 ({pca_person.explained_variance_ratio_[0]*100:.1f}% variance)', fontsize=12)
ax.set_ylabel(f'PC2 ({pca_person.explained_variance_ratio_[1]*100:.1f}% variance)', fontsize=12)
ax.set_title('Traveler Profile Clusters (PCA Projection)', fontsize=14, fontweight='bold')
plt.colorbar(scatter, label='Cluster', ax=ax)

# Add cluster centers
centers = kmeans_person.cluster_centers_
centers_pca = pca_person.transform(centers)
ax.scatter(centers_pca[:, 0], centers_pca[:, 1], 
          c='red', marker='X', s=200, edgecolors='black', linewidths=2,
          label='Cluster Centers')
ax.legend()
plt.tight_layout()
plt.savefig(f"{results_dir}/traveler_clusters_pca.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {results_dir}/traveler_clusters_pca.png")
plt.close()

# 2. Trip Clusters - PCA Visualization
pca_trip = PCA(n_components=2)
X_trip_pca = pca_trip.fit_transform(X_trip_scaled)

fig, ax = plt.subplots(figsize=(12, 8))
scatter = ax.scatter(X_trip_pca[:, 0], X_trip_pca[:, 1], 
                     c=X_trip_sample['cluster'], cmap='plasma', 
                     alpha=0.6, s=30)
ax.set_xlabel(f'PC1 ({pca_trip.explained_variance_ratio_[0]*100:.1f}% variance)', fontsize=12)
ax.set_ylabel(f'PC2 ({pca_trip.explained_variance_ratio_[1]*100:.1f}% variance)', fontsize=12)
ax.set_title('Trip Pattern Clusters (PCA Projection)', fontsize=14, fontweight='bold')
plt.colorbar(scatter, label='Cluster', ax=ax)
plt.tight_layout()
plt.savefig(f"{results_dir}/trip_clusters_pca.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {results_dir}/trip_clusters_pca.png")
plt.close()

# 3. Cluster Size Comparison
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Traveler clusters
cluster_counts = person_data['cluster'].value_counts().sort_index()
axes[0].bar(range(len(cluster_counts)), cluster_counts.values, color='steelblue', alpha=0.7)
axes[0].set_xlabel('Cluster', fontsize=12)
axes[0].set_ylabel('Number of Persons', fontsize=12)
axes[0].set_title('Traveler Profile Cluster Sizes', fontsize=14, fontweight='bold')
axes[0].set_xticks(range(len(cluster_counts)))
for i, v in enumerate(cluster_counts.values):
    axes[0].text(i, v + 20, str(v), ha='center', va='bottom')

# Trip clusters
trip_counts = X_trip_sample['cluster'].value_counts().sort_index()
axes[1].bar(range(len(trip_counts)), trip_counts.values, color='coral', alpha=0.7)
axes[1].set_xlabel('Cluster', fontsize=12)
axes[1].set_ylabel('Number of Trips', fontsize=12)
axes[1].set_title('Trip Pattern Cluster Sizes', fontsize=14, fontweight='bold')
axes[1].set_xticks(range(len(trip_counts)))
for i, v in enumerate(trip_counts.values):
    axes[1].text(i, v + 50, str(v), ha='center', va='bottom')

plt.tight_layout()
plt.savefig(f"{results_dir}/cluster_sizes.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {results_dir}/cluster_sizes.png")
plt.close()

# 4. Feature Comparison Across Traveler Clusters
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
plt.tight_layout()
plt.savefig(f"{results_dir}/traveler_cluster_features.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {results_dir}/traveler_cluster_features.png")
plt.close()

# 5. Mode Distribution by Traveler Cluster
fig, ax = plt.subplots(figsize=(12, 6))
mode_by_cluster_pct.plot(kind='bar', stacked=True, ax=ax, colormap='Set3')
ax.set_xlabel('Traveler Cluster', fontsize=12)
ax.set_ylabel('Percentage (%)', fontsize=12)
ax.set_title('Primary Travel Mode Distribution by Traveler Cluster', fontsize=14, fontweight='bold')
ax.legend(title='Travel Mode', bbox_to_anchor=(1.05, 1), loc='upper left')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout()
plt.savefig(f"{results_dir}/traveler_cluster_modes.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {results_dir}/traveler_cluster_modes.png")
plt.close()

# ============================================================================
# GENERATE SUMMARY REPORT
# ============================================================================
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
- Number of Clusters: {optimal_k_person} (determined by Silhouette Score)
- Features Used: {', '.join(clustering_features)}
- Sample Size: {len(person_data)} individuals

JUSTIFICATION:
--------------
Person-level clustering was chosen to identify distinct traveler segments based
on their demographic characteristics, household context, and overall travel
behavior patterns. This approach aligns with the research question's goal to
understand factors influencing mode choice at the individual level.

CLUSTER QUALITY METRICS:
-------------------------
Silhouette Score: {sil_score:.4f}
  (Range: -1 to 1, higher is better. >0.5 indicates good cluster separation)
Davies-Bouldin Score: {db_score:.4f}
  (Lower is better. Measures average similarity between clusters)
Calinski-Harabasz Score: {ch_score:.4f}
  (Higher is better. Ratio of between-cluster to within-cluster variance)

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
- Number of Clusters: {optimal_k_trip} (determined by Silhouette Score)
- Features Used: {', '.join(trip_clustering_features_with_mode)}
- Sample Size: {len(X_trip_sample)} trips (sampled from {len(full_data)} total)

JUSTIFICATION:
--------------
Trip-level clustering was performed to identify distinct travel patterns based
on trip characteristics such as distance, duration, and mode. This complements
the person-level analysis by revealing different types of journeys that
individuals make, which may vary by purpose, time, and destination.

CLUSTER QUALITY METRICS:
-------------------------
Silhouette Score: {sil_score_trip:.4f}
Davies-Bouldin Score: {db_score_trip:.4f}
Calinski-Harabasz Score: {ch_score_trip:.4f}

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
- traveler_optimal_clusters.png (Elbow & Silhouette plots)
- traveler_clusters_pca.png (PCA visualization)
- traveler_cluster_profiles.csv (Numerical profiles)
- traveler_cluster_mode_distribution.csv (Mode preferences)
- traveler_cluster_features.png (Feature distributions)
- traveler_cluster_modes.png (Mode distribution plot)

Trip Pattern Clustering:
- trip_optimal_clusters.png (Elbow & Silhouette plots)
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
print(f"  - Vehicle ownership and trip distance are key differentiators")
print(f"  - Results reveal heterogeneous travel behavior across population")

