"""
VISTA Dataset - Travel Mode Choice Prediction
Section 4.4: Supervised Learning Models

This script implements Logistic Regression and Random Forest models to predict
travel mode choice (car, public transport, walking, or cycling) using demographic,
household, and trip-related attributes.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("="*80)
print("VISTA Dataset - Travel Mode Choice Prediction Analysis")
print("="*80)

# ============================================================================
# 1. DATA LOADING AND PREPROCESSING
# ============================================================================
print("\n[1] Loading datasets...")

# Load datasets
trips_df = pd.read_csv('datasets/trips_vista_2023_2024.csv')
person_df = pd.read_csv('datasets/person_vista_2023_2024.csv')
household_df = pd.read_csv('datasets/household_vista_2023_2024.csv')

print(f"   - Trips dataset: {trips_df.shape}")
print(f"   - Person dataset: {person_df.shape}")
print(f"   - Household dataset: {household_df.shape}")

# ============================================================================
# 2. MERGE DATASETS
# ============================================================================
print("\n[2] Merging datasets on common keys...")

# Merge trips with person data
data = trips_df.merge(person_df, on=['persid', 'hhid'], how='left')
print(f"   - After merging with person data: {data.shape}")

# Merge with household data
data = data.merge(household_df, on='hhid', how='left')
print(f"   - After merging with household data: {data.shape}")

# ============================================================================
# 3. DEFINE TARGET VARIABLE (TRAVEL MODE)
# ============================================================================
print("\n[3] Defining target variable (travel mode)...")

# Map linkmode to simplified categories
def categorize_mode(mode):
    """Categorize travel modes into 4 main categories"""
    if pd.isna(mode):
        return 'Other'
    mode = str(mode).lower()
    
    # Car (driver or passenger)
    if 'vehicle' in mode or 'car' in mode:
        return 'Car'
    # Public transport
    elif any(x in mode for x in ['train', 'tram', 'bus', 'public']):
        return 'Public Transport'
    # Walking
    elif 'walk' in mode or 'pedestrian' in mode:
        return 'Walking'
    # Cycling
    elif 'bicycle' in mode or 'bike' in mode or 'cycling' in mode:
        return 'Cycling'
    else:
        return 'Other'

data['travel_mode'] = data['linkmode'].apply(categorize_mode)

# Display mode distribution
print("\n   Travel Mode Distribution:")
mode_counts = data['travel_mode'].value_counts()
for mode, count in mode_counts.items():
    pct = (count / len(data)) * 100
    print(f"   - {mode}: {count} ({pct:.2f}%)")

# Filter to keep only main 4 categories (remove 'Other')
data = data[data['travel_mode'].isin(['Car', 'Public Transport', 'Walking', 'Cycling'])]
print(f"\n   - Dataset after filtering: {data.shape}")

# ============================================================================
# 4. FEATURE ENGINEERING
# ============================================================================
print("\n[4] Feature engineering...")

# Select relevant features
features_to_keep = []

# Trip-related features
trip_features = ['triptime', 'travtime', 'cumdist', 'tripno', 'duration']
features_to_keep.extend([f for f in trip_features if f in data.columns])

# Person demographic features
person_features = ['agegroup', 'sex', 'carlicence', 'fulltimework', 
                   'parttimework', 'casualwork', 'studying', 'mainact', 
                   'persinc', 'anywfh']
features_to_keep.extend([f for f in person_features if f in data.columns])

# Household features
household_features = ['hhsize', 'dwelltype', 'owndwell', 'totalbikes', 
                      'totalvehs', 'hhinc_group']
features_to_keep.extend([f for f in household_features if f in data.columns])

# Day/time features
time_features = ['starthour', 'dayType']
features_to_keep.extend([f for f in time_features if f in data.columns])

# Create feature dataframe
X = data[features_to_keep].copy()
y = data['travel_mode'].copy()

print(f"   - Number of features: {len(features_to_keep)}")
print(f"   - Sample size: {len(X)}")

# ============================================================================
# 5. HANDLE MISSING VALUES AND ENCODE CATEGORICAL VARIABLES
# ============================================================================
print("\n[5] Handling missing values and encoding categorical variables...")

# Identify numeric and categorical columns
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

print(f"   - Numeric features: {len(numeric_cols)}")
print(f"   - Categorical features: {len(categorical_cols)}")

# Handle missing values in numeric columns (fill with median)
for col in numeric_cols:
    if X[col].isnull().sum() > 0:
        X[col].fillna(X[col].median(), inplace=True)

# Handle missing values in categorical columns (fill with mode)
for col in categorical_cols:
    if X[col].isnull().sum() > 0:
        X[col].fillna(X[col].mode()[0], inplace=True)

# Encode categorical variables using Label Encoding
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

# Encode target variable
le_target = LabelEncoder()
y_encoded = le_target.fit_transform(y)

print(f"   - Missing values handled: {X.isnull().sum().sum()}")
print(f"   - All features encoded successfully")

# ============================================================================
# 6. TRAIN-TEST SPLIT
# ============================================================================
print("\n[6] Splitting data into train and test sets (80-20 split)...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"   - Training set size: {X_train.shape}")
print(f"   - Test set size: {X_test.shape}")

# ============================================================================
# 7. FEATURE SCALING
# ============================================================================
print("\n[7] Scaling features...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("   - Features scaled using StandardScaler")

# ============================================================================
# 8. MODEL 1: LOGISTIC REGRESSION
# ============================================================================
print("\n" + "="*80)
print("MODEL 1: LOGISTIC REGRESSION")
print("="*80)

print("\n[8.1] Training Logistic Regression model...")

# Train baseline model
lr_model = LogisticRegression(
    max_iter=1000, 
    multi_class='multinomial',
    random_state=42,
    n_jobs=-1
)
lr_model.fit(X_train_scaled, y_train)

# Predictions
y_pred_lr = lr_model.predict(X_test_scaled)
y_pred_proba_lr = lr_model.predict_proba(X_test_scaled)

# Evaluate
accuracy_lr = accuracy_score(y_test, y_pred_lr)
print(f"\n[8.2] Logistic Regression Performance:")
print(f"   - Test Accuracy: {accuracy_lr:.4f}")

# Cross-validation
cv_scores_lr = cross_val_score(lr_model, X_train_scaled, y_train, cv=5, n_jobs=-1)
print(f"   - Cross-validation Accuracy: {cv_scores_lr.mean():.4f} (+/- {cv_scores_lr.std():.4f})")

# Classification report
print("\n[8.3] Classification Report:")
print(classification_report(y_test, y_pred_lr, 
                          target_names=le_target.classes_))

# Confusion matrix
cm_lr = confusion_matrix(y_test, y_pred_lr)
plt.figure(figsize=(10, 8))
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues',
            xticklabels=le_target.classes_,
            yticklabels=le_target.classes_)
plt.title('Logistic Regression - Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('Actual', fontsize=12)
plt.xlabel('Predicted', fontsize=12)
plt.tight_layout()
plt.savefig('lr_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\n   - Confusion matrix saved as 'lr_confusion_matrix.png'")
plt.close()

# Feature importance (based on coefficients)
print("\n[8.4] Top 10 Most Important Features (Logistic Regression):")
feature_importance_lr = pd.DataFrame({
    'feature': X.columns,
    'importance': np.abs(lr_model.coef_).mean(axis=0)
}).sort_values('importance', ascending=False).head(10)

print(feature_importance_lr.to_string(index=False))

# Visualize feature importance
plt.figure(figsize=(12, 6))
plt.barh(range(10), feature_importance_lr['importance'].values[::-1])
plt.yticks(range(10), feature_importance_lr['feature'].values[::-1])
plt.xlabel('Absolute Coefficient Value', fontsize=12)
plt.title('Logistic Regression - Top 10 Feature Importance', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('lr_feature_importance.png', dpi=300, bbox_inches='tight')
print("   - Feature importance plot saved as 'lr_feature_importance.png'")
plt.close()

# ============================================================================
# 9. MODEL 2: RANDOM FOREST
# ============================================================================
print("\n" + "="*80)
print("MODEL 2: RANDOM FOREST")
print("="*80)

print("\n[9.1] Training Random Forest model...")

# Train baseline model
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

# Predictions
y_pred_rf = rf_model.predict(X_test)
y_pred_proba_rf = rf_model.predict_proba(X_test)

# Evaluate
accuracy_rf = accuracy_score(y_test, y_pred_rf)
print(f"\n[9.2] Random Forest Performance:")
print(f"   - Test Accuracy: {accuracy_rf:.4f}")

# Cross-validation
cv_scores_rf = cross_val_score(rf_model, X_train, y_train, cv=5, n_jobs=-1)
print(f"   - Cross-validation Accuracy: {cv_scores_rf.mean():.4f} (+/- {cv_scores_rf.std():.4f})")

# Classification report
print("\n[9.3] Classification Report:")
print(classification_report(y_test, y_pred_rf, 
                          target_names=le_target.classes_))

# Confusion matrix
cm_rf = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(10, 8))
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens',
            xticklabels=le_target.classes_,
            yticklabels=le_target.classes_)
plt.title('Random Forest - Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('Actual', fontsize=12)
plt.xlabel('Predicted', fontsize=12)
plt.tight_layout()
plt.savefig('rf_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\n   - Confusion matrix saved as 'rf_confusion_matrix.png'")
plt.close()

# Feature importance
print("\n[9.4] Top 10 Most Important Features (Random Forest):")
feature_importance_rf = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False).head(10)

print(feature_importance_rf.to_string(index=False))

# Visualize feature importance
plt.figure(figsize=(12, 6))
plt.barh(range(10), feature_importance_rf['importance'].values[::-1])
plt.yticks(range(10), feature_importance_rf['feature'].values[::-1])
plt.xlabel('Feature Importance', fontsize=12)
plt.title('Random Forest - Top 10 Feature Importance', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('rf_feature_importance.png', dpi=300, bbox_inches='tight')
print("   - Feature importance plot saved as 'rf_feature_importance.png'")
plt.close()

# ============================================================================
# 10. MODEL COMPARISON
# ============================================================================
print("\n" + "="*80)
print("MODEL COMPARISON")
print("="*80)

# Compare metrics
print("\n[10.1] Performance Comparison:")
print(f"{'Model':<25} {'Accuracy':<12} {'CV Mean':<12} {'CV Std':<12}")
print("-" * 65)
print(f"{'Logistic Regression':<25} {accuracy_lr:<12.4f} {cv_scores_lr.mean():<12.4f} {cv_scores_lr.std():<12.4f}")
print(f"{'Random Forest':<25} {accuracy_rf:<12.4f} {cv_scores_rf.mean():<12.4f} {cv_scores_rf.std():<12.4f}")

# Detailed metrics by class
print("\n[10.2] Detailed Metrics by Class:")
precision_lr, recall_lr, f1_lr, _ = precision_recall_fscore_support(y_test, y_pred_lr, average=None)
precision_rf, recall_rf, f1_rf, _ = precision_recall_fscore_support(y_test, y_pred_rf, average=None)

comparison_df = pd.DataFrame({
    'Class': le_target.classes_,
    'LR_Precision': precision_lr,
    'RF_Precision': precision_rf,
    'LR_Recall': recall_lr,
    'RF_Recall': recall_rf,
    'LR_F1': f1_lr,
    'RF_F1': f1_rf
})
print(comparison_df.to_string(index=False))

# Visualize comparison
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
metrics = ['Precision', 'Recall', 'F1']
for idx, metric in enumerate(metrics):
    lr_vals = comparison_df[f'LR_{metric}'].values
    rf_vals = comparison_df[f'RF_{metric}'].values
    x = np.arange(len(le_target.classes_))
    width = 0.35
    
    axes[idx].bar(x - width/2, lr_vals, width, label='Logistic Regression', alpha=0.8)
    axes[idx].bar(x + width/2, rf_vals, width, label='Random Forest', alpha=0.8)
    axes[idx].set_xlabel('Travel Mode', fontsize=11)
    axes[idx].set_ylabel(metric, fontsize=11)
    axes[idx].set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
    axes[idx].set_xticks(x)
    axes[idx].set_xticklabels(le_target.classes_, rotation=45, ha='right')
    axes[idx].legend()
    axes[idx].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
print("\n   - Model comparison plot saved as 'model_comparison.png'")
plt.close()

# ============================================================================
# 11. CLUSTERING ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("CLUSTERING ANALYSIS - TRAVELER SEGMENTATION")
print("="*80)

print("\n[11.1] Applying K-Means clustering to identify traveler groups...")

# Use PCA for dimensionality reduction (for visualization)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_train_scaled)

print(f"   - PCA explained variance: {pca.explained_variance_ratio_.sum():.4f}")

# Determine optimal number of clusters using elbow method
print("\n[11.2] Finding optimal number of clusters...")
inertias = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_train_scaled)
    inertias.append(kmeans.inertia_)

# Plot elbow curve
plt.figure(figsize=(10, 5))
plt.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (k)', fontsize=12)
plt.ylabel('Inertia (Within-cluster sum of squares)', fontsize=12)
plt.title('Elbow Method for Optimal k', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('clustering_elbow.png', dpi=300, bbox_inches='tight')
print("   - Elbow curve saved as 'clustering_elbow.png'")
plt.close()

# Apply K-Means with optimal k (let's use k=4 to match our 4 travel modes)
print("\n[11.3] Applying K-Means with k=4 clusters...")
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_train_scaled)

# Visualize clusters
plt.figure(figsize=(12, 8))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, 
                     cmap='viridis', alpha=0.6, s=50)
plt.colorbar(scatter, label='Cluster')
plt.xlabel(f'First Principal Component ({pca.explained_variance_ratio_[0]:.2%} variance)', fontsize=12)
plt.ylabel(f'Second Principal Component ({pca.explained_variance_ratio_[1]:.2%} variance)', fontsize=12)
plt.title('K-Means Clustering of Travelers (PCA Projection)', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('clustering_visualization.png', dpi=300, bbox_inches='tight')
print("   - Cluster visualization saved as 'clustering_visualization.png'")
plt.close()

# Analyze cluster characteristics
print("\n[11.4] Cluster Characteristics:")
cluster_data = pd.DataFrame(X_train)
cluster_data['cluster'] = clusters
cluster_data['travel_mode'] = y_train

for cluster_id in range(4):
    cluster_subset = cluster_data[cluster_data['cluster'] == cluster_id]
    print(f"\n   Cluster {cluster_id} (n={len(cluster_subset)}):")
    
    # Most common travel mode in this cluster
    mode_counts = pd.Series(cluster_subset['travel_mode']).map(
        dict(enumerate(le_target.classes_))
    ).value_counts()
    print(f"   - Dominant travel modes: {mode_counts.head(2).to_dict()}")
    
    # Key numeric features (mean values)
    if 'cumdist' in cluster_subset.columns:
        print(f"   - Avg distance: {cluster_subset['cumdist'].mean():.2f} km")
    if 'triptime' in cluster_subset.columns:
        print(f"   - Avg trip time: {cluster_subset['triptime'].mean():.2f} min")

# Visualize cluster composition by travel mode
cluster_mode_counts = pd.crosstab(
    clusters, 
    pd.Series(y_train).map(dict(enumerate(le_target.classes_)))
)

plt.figure(figsize=(12, 6))
cluster_mode_counts.plot(kind='bar', stacked=False, ax=plt.gca(), width=0.8)
plt.xlabel('Cluster', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.title('Travel Mode Distribution across Clusters', fontsize=14, fontweight='bold')
plt.legend(title='Travel Mode', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('clustering_mode_distribution.png', dpi=300, bbox_inches='tight')
print("\n   - Cluster-mode distribution saved as 'clustering_mode_distribution.png'")
plt.close()

# ============================================================================
# 12. SUMMARY AND RECOMMENDATIONS
# ============================================================================
print("\n" + "="*80)
print("SUMMARY AND KEY FINDINGS")
print("="*80)

print(f"""
[12.1] Model Performance Summary:
   - Logistic Regression achieved {accuracy_lr:.2%} test accuracy
   - Random Forest achieved {accuracy_rf:.2%} test accuracy
   - {'Random Forest' if accuracy_rf > accuracy_lr else 'Logistic Regression'} performed better overall

[12.2] Key Predictive Features:
   Logistic Regression top features:
   {', '.join(feature_importance_lr.head(5)['feature'].tolist())}
   
   Random Forest top features:
   {', '.join(feature_importance_rf.head(5)['feature'].tolist())}

[12.3] Travel Mode Insights:
   - Car is the most common mode ({mode_counts.get('Car', 0) / len(data):.1%} of trips)
   - Model performs best on {'Car' if precision_rf[0] == max(precision_rf) else 'other'} category
   - Clustering revealed 4 distinct traveler segments

[12.4] Recommendations:
   1. Consider ensemble methods combining both models
   2. Collect more data on underrepresented travel modes
   3. Feature engineering could improve performance (e.g., time of day bins)
   4. Consider SMOTE or class weighting for imbalanced classes
   5. Explore deep learning models for complex patterns

All visualizations have been saved as PNG files in the current directory.
""")

print("\n" + "="*80)
print("ANALYSIS COMPLETE!")
print("="*80)

# Save results to CSV
results_summary = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest'],
    'Test_Accuracy': [accuracy_lr, accuracy_rf],
    'CV_Mean': [cv_scores_lr.mean(), cv_scores_rf.mean()],
    'CV_Std': [cv_scores_lr.std(), cv_scores_rf.std()]
})
results_summary.to_csv('model_results_summary.csv', index=False)
print("\nResults summary saved to 'model_results_summary.csv'")

# Save feature importance
feature_importance_lr.to_csv('lr_feature_importance.csv', index=False)
feature_importance_rf.to_csv('rf_feature_importance.csv', index=False)
print("Feature importance tables saved to CSV files")

print("\n✓ All outputs generated successfully!")

