# clustering_analysis.py

Cluster traveler profiles and trip patterns; save profiles and plots.

## Usage
```bash
python clustering_analysis.py
```

## Inputs
- Raw CSVs in `datasets/`

## Outputs (clustering_results/)
- Traveler: `traveler_optimal_clusters.png`, `traveler_clusters_pca.png`,
  `traveler_cluster_profiles.csv`, `traveler_cluster_mode_distribution.csv`,
  `traveler_cluster_features.png`, `traveler_cluster_modes.png`
- Trip: `trip_optimal_clusters.png`, `trip_clusters_pca.png`, `trip_cluster_profiles.csv`

## Method
- K-Means with elbow heuristic for k selection
- Standardization and PCA for visualization
- Simple rules to label clusters
