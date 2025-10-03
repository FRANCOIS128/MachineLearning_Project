import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)
from sklearn.preprocessing import label_binarize
import warnings
import os
warnings.filterwarnings('ignore')

print("="*80)
print("SECTION 4.3: MODEL TRAINING AND EVALUATION")
print("="*80)

# ============================================================================
# STEP 1: LOAD PREPROCESSED DATA
# ============================================================================
print("\n[1/6] Loading preprocessed data...")

train_data = pd.read_csv("preprocessed_data/train_data_scaled.csv")
test_data = pd.read_csv("preprocessed_data/test_data_scaled.csv")
feature_names_df = pd.read_csv("preprocessed_data/feature_names.csv")
target_encoding = pd.read_csv("preprocessed_data/target_encoding.csv")

# Separate features and target
feature_cols = feature_names_df['feature_name'].tolist()
X_train = train_data[feature_cols].values
y_train = train_data['travel_mode'].values
X_test = test_data[feature_cols].values
y_test = test_data['travel_mode'].values

# Get class names for reporting
class_names = target_encoding['travel_mode'].tolist()

print(f"   Training samples: {len(X_train)}")
print(f"   Test samples: {len(X_test)}")
print(f"   Number of features: {len(feature_cols)}")
print(f"   Classes: {class_names}")


# ============================================================================
# STEP 2: DEFINE AND TRAIN MULTIPLE MODELS
# ============================================================================
print("\n[2/6] Training multiple classification models...")

# Define models with appropriate parameters
models = {
    'Logistic Regression': LogisticRegression(
        max_iter=1000, 
        multi_class='multinomial', 
        random_state=42,
        solver='lbfgs'
    ),
    'Decision Tree': DecisionTreeClassifier(
        max_depth=15, 
        min_samples_split=50,
        min_samples_leaf=20,
        random_state=42
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=100, 
        max_depth=15,
        min_samples_split=50,
        min_samples_leaf=20,
        random_state=42,
        n_jobs=-1
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    ),
    'Support Vector Machine': SVC(
        kernel='rbf',
        C=1.0,
        probability=True,
        random_state=42
    )
}

# Train models and store results
trained_models = {}
training_results = []

for name, model in models.items():
    print(f"\n   Training {name}...")
    model.fit(X_train, y_train)
    trained_models[name] = model
    
    # Make predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Calculate metrics
    train_accuracy = accuracy_score(y_train, y_pred_train)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    
    # Weighted metrics (appropriate for imbalanced classes)
    precision = precision_score(y_test, y_pred_test, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred_test, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred_test, average='weighted', zero_division=0)
    
    print(f"      Train Accuracy: {train_accuracy:.4f}")
    print(f"      Test Accuracy:  {test_accuracy:.4f}")
    print(f"      Test Precision: {precision:.4f}")
    print(f"      Test Recall:    {recall:.4f}")
    print(f"      Test F1-Score:  {f1:.4f}")
    
    training_results.append({
        'Model': name,
        'Train_Accuracy': train_accuracy,
        'Test_Accuracy': test_accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1_Score': f1
    })


# ============================================================================
# STEP 3: DETAILED EVALUATION
# ============================================================================
print("\n[3/6] Generating detailed evaluation reports...")

# Create results directory
results_dir = "model_results"
if not os.path.exists(results_dir):
    os.makedirs(results_dir)

# Save model comparison
results_df = pd.DataFrame(training_results)
results_df = results_df.sort_values('Test_Accuracy', ascending=False)
results_df.to_csv(f"{results_dir}/model_comparison.csv", index=False)

print("\n   Model Performance Summary:")
print(results_df.to_string(index=False))

# Generate detailed classification reports for each model
for name, model in trained_models.items():
    y_pred = model.predict(X_test)
    
    # Classification report
    report = classification_report(y_test, y_pred, 
                                   target_names=class_names, 
                                   output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(f"{results_dir}/{name.replace(' ', '_').lower()}_classification_report.csv")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, 
                         index=[f"True_{c}" for c in class_names],
                         columns=[f"Pred_{c}" for c in class_names])
    cm_df.to_csv(f"{results_dir}/{name.replace(' ', '_').lower()}_confusion_matrix.csv")

print(f"   Detailed reports saved to '{results_dir}/' directory")


# ============================================================================
# STEP 4: FEATURE IMPORTANCE ANALYSIS
# ============================================================================
print("\n[4/6] Analyzing feature importance...")

# Get feature importance from tree-based models
feature_importance_results = {}

# Random Forest feature importance
rf_model = trained_models['Random Forest']
rf_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

feature_importance_results['Random Forest'] = rf_importance
rf_importance.to_csv(f"{results_dir}/random_forest_feature_importance.csv", index=False)

# Gradient Boosting feature importance
gb_model = trained_models['Gradient Boosting']
gb_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': gb_model.feature_importances_
}).sort_values('importance', ascending=False)

feature_importance_results['Gradient Boosting'] = gb_importance
gb_importance.to_csv(f"{results_dir}/gradient_boosting_feature_importance.csv", index=False)

# Decision Tree feature importance
dt_model = trained_models['Decision Tree']
dt_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': dt_model.feature_importances_
}).sort_values('importance', ascending=False)

feature_importance_results['Decision Tree'] = dt_importance
dt_importance.to_csv(f"{results_dir}/decision_tree_feature_importance.csv", index=False)

# Logistic Regression coefficients (for most influential features)
lr_model = trained_models['Logistic Regression']
# Average absolute coefficients across all classes
lr_coef_avg = np.abs(lr_model.coef_).mean(axis=0)
lr_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': lr_coef_avg
}).sort_values('importance', ascending=False)

feature_importance_results['Logistic Regression'] = lr_importance
lr_importance.to_csv(f"{results_dir}/logistic_regression_feature_importance.csv", index=False)

print("\n   Top 10 Most Important Features (Random Forest):")
print(rf_importance.head(10).to_string(index=False))

print("\n   Top 10 Most Important Features (Gradient Boosting):")
print(gb_importance.head(10).to_string(index=False))


# ============================================================================
# STEP 5: CREATE VISUALIZATIONS
# ============================================================================
print("\n[5/6] Creating visualizations...")

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# 1. Model Comparison Bar Chart
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')

# Accuracy comparison
ax1 = axes[0, 0]
models_sorted = results_df.sort_values('Test_Accuracy')
ax1.barh(models_sorted['Model'], models_sorted['Test_Accuracy'], color='steelblue')
ax1.set_xlabel('Accuracy')
ax1.set_title('Test Accuracy by Model')
ax1.set_xlim([0, 1])
for i, v in enumerate(models_sorted['Test_Accuracy']):
    ax1.text(v + 0.01, i, f'{v:.3f}', va='center')

# Precision-Recall-F1 comparison
ax2 = axes[0, 1]
x = np.arange(len(results_df))
width = 0.25
ax2.bar(x - width, results_df['Precision'], width, label='Precision', alpha=0.8)
ax2.bar(x, results_df['Recall'], width, label='Recall', alpha=0.8)
ax2.bar(x + width, results_df['F1_Score'], width, label='F1-Score', alpha=0.8)
ax2.set_xlabel('Model')
ax2.set_ylabel('Score')
ax2.set_title('Precision, Recall, and F1-Score Comparison')
ax2.set_xticks(x)
ax2.set_xticklabels(results_df['Model'], rotation=45, ha='right')
ax2.legend()
ax2.set_ylim([0, 1])

# Feature importance (Random Forest)
ax3 = axes[1, 0]
top_features_rf = rf_importance.head(15)
ax3.barh(range(len(top_features_rf)), top_features_rf['importance'], color='forestgreen')
ax3.set_yticks(range(len(top_features_rf)))
ax3.set_yticklabels(top_features_rf['feature'], fontsize=8)
ax3.set_xlabel('Importance')
ax3.set_title('Top 15 Features (Random Forest)')
ax3.invert_yaxis()

# Feature importance (Gradient Boosting)
ax4 = axes[1, 1]
top_features_gb = gb_importance.head(15)
ax4.barh(range(len(top_features_gb)), top_features_gb['importance'], color='coral')
ax4.set_yticks(range(len(top_features_gb)))
ax4.set_yticklabels(top_features_gb['feature'], fontsize=8)
ax4.set_xlabel('Importance')
ax4.set_title('Top 15 Features (Gradient Boosting)')
ax4.invert_yaxis()

plt.tight_layout()
plt.savefig(f"{results_dir}/model_comparison_overview.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {results_dir}/model_comparison_overview.png")
plt.close()

# 2. Confusion Matrix for Best Model
best_model_name = results_df.iloc[0]['Model']
best_model = trained_models[best_model_name]
y_pred_best = best_model.predict(X_test)

fig, ax = plt.subplots(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred_best)
cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

# Create annotations with both count and percentage
annotations = np.empty_like(cm, dtype=object)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        annotations[i, j] = f'{cm[i, j]}\n({cm_percentage[i, j]:.1f}%)'

sns.heatmap(cm, annot=annotations, fmt='', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Count'}, ax=ax)
ax.set_xlabel('Predicted Mode', fontsize=12)
ax.set_ylabel('True Mode', fontsize=12)
ax.set_title(f'Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{results_dir}/confusion_matrix_best_model.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {results_dir}/confusion_matrix_best_model.png")
plt.close()

# 3. Feature Importance Comparison Across Models
fig, ax = plt.subplots(figsize=(12, 8))

# Get top 20 features from Random Forest
top_20_features = rf_importance.head(20)['feature'].tolist()

# Collect importance scores for these features across models
importance_comparison = pd.DataFrame({'Feature': top_20_features})

for model_name, importance_df in feature_importance_results.items():
    importance_dict = dict(zip(importance_df['feature'], importance_df['importance']))
    importance_comparison[model_name] = [importance_dict.get(f, 0) for f in top_20_features]

# Normalize importances for comparison (0-1 scale for each model)
for col in importance_comparison.columns[1:]:
    max_val = importance_comparison[col].max()
    if max_val > 0:
        importance_comparison[col] = importance_comparison[col] / max_val

# Plot
importance_comparison.set_index('Feature').plot(kind='barh', ax=ax, width=0.8)
ax.set_xlabel('Normalized Importance', fontsize=12)
ax.set_ylabel('Feature', fontsize=12)
ax.set_title('Top 20 Features Importance Across Models', fontsize=14, fontweight='bold')
ax.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(f"{results_dir}/feature_importance_comparison.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {results_dir}/feature_importance_comparison.png")
plt.close()

# 4. Per-Class Performance for Best Model
fig, ax = plt.subplots(figsize=(10, 6))
report = classification_report(y_test, y_pred_best, 
                               target_names=class_names, 
                               output_dict=True)

class_metrics = []
for class_name in class_names:
    class_metrics.append({
        'Class': class_name,
        'Precision': report[class_name]['precision'],
        'Recall': report[class_name]['recall'],
        'F1-Score': report[class_name]['f1-score'],
        'Support': report[class_name]['support']
    })

class_metrics_df = pd.DataFrame(class_metrics)

x = np.arange(len(class_names))
width = 0.25

ax.bar(x - width, class_metrics_df['Precision'], width, label='Precision', alpha=0.8)
ax.bar(x, class_metrics_df['Recall'], width, label='Recall', alpha=0.8)
ax.bar(x + width, class_metrics_df['F1-Score'], width, label='F1-Score', alpha=0.8)

ax.set_xlabel('Travel Mode', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title(f'Per-Class Performance - {best_model_name}', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(class_names, rotation=45, ha='right')
ax.legend()
ax.set_ylim([0, 1])
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f"{results_dir}/per_class_performance.png", dpi=300, bbox_inches='tight')
print(f"   Saved: {results_dir}/per_class_performance.png")
plt.close()


# ============================================================================
# STEP 6: GENERATE SUMMARY REPORT
# ============================================================================
print("\n[6/6] Generating summary report...")

summary_report = f"""
{'='*80}
MODEL TRAINING AND EVALUATION SUMMARY REPORT
{'='*80}

DATASET INFORMATION:
-------------------
Training samples: {len(X_train)}
Test samples: {len(X_test)}
Number of features: {len(feature_cols)}
Target classes: {', '.join(class_names)}

CLASS DISTRIBUTION (Test Set):
------------------------------
"""

for i, class_name in enumerate(class_names):
    count = np.sum(y_test == i)
    percentage = count / len(y_test) * 100
    summary_report += f"{class_name}: {count} ({percentage:.2f}%)\n"

summary_report += f"""

MODEL PERFORMANCE RANKING:
--------------------------
"""

for idx, row in results_df.iterrows():
    summary_report += f"{idx+1}. {row['Model']}\n"
    summary_report += f"   Test Accuracy: {row['Test_Accuracy']:.4f}\n"
    summary_report += f"   Precision: {row['Precision']:.4f}\n"
    summary_report += f"   Recall: {row['Recall']:.4f}\n"
    summary_report += f"   F1-Score: {row['F1_Score']:.4f}\n\n"

summary_report += f"""
BEST MODEL: {best_model_name}
----------------------------
Test Accuracy: {results_df.iloc[0]['Test_Accuracy']:.4f}

Per-Class Performance:
"""

for class_name in class_names:
    summary_report += f"\n{class_name}:\n"
    summary_report += f"   Precision: {report[class_name]['precision']:.4f}\n"
    summary_report += f"   Recall: {report[class_name]['recall']:.4f}\n"
    summary_report += f"   F1-Score: {report[class_name]['f1-score']:.4f}\n"
    summary_report += f"   Support: {int(report[class_name]['support'])}\n"

summary_report += f"""

TOP 10 MOST INFLUENTIAL FEATURES (Random Forest):
--------------------------------------------------
"""

for idx, row in rf_importance.head(10).iterrows():
    summary_report += f"{row['feature']}: {row['importance']:.4f}\n"

summary_report += f"""

TOP 10 MOST INFLUENTIAL FEATURES (Gradient Boosting):
------------------------------------------------------
"""

for idx, row in gb_importance.head(10).iterrows():
    summary_report += f"{row['feature']}: {row['importance']:.4f}\n"

summary_report += f"""

KEY INSIGHTS:
-------------
1. Best performing model: {best_model_name} with {results_df.iloc[0]['Test_Accuracy']:.2%} accuracy

2. Most important features for travel mode prediction:
   - {rf_importance.iloc[0]['feature']} (Random Forest importance: {rf_importance.iloc[0]['importance']:.4f})
   - {rf_importance.iloc[1]['feature']} (Random Forest importance: {rf_importance.iloc[1]['importance']:.4f})
   - {rf_importance.iloc[2]['feature']} (Random Forest importance: {rf_importance.iloc[2]['importance']:.4f})

3. The models show {'strong' if results_df.iloc[0]['Test_Accuracy'] > 0.8 else 'moderate'} predictive performance.

4. Class imbalance (Car: {np.sum(y_test == 0) / len(y_test) * 100:.1f}%) may affect model performance 
   for minority classes.

{'='*80}
OUTPUT FILES GENERATED:
{'='*80}
- model_comparison.csv
- *_classification_report.csv (for each model)
- *_confusion_matrix.csv (for each model)
- *_feature_importance.csv (for tree-based models)
- model_comparison_overview.png
- confusion_matrix_best_model.png
- feature_importance_comparison.png
- per_class_performance.png
- summary_report.txt

All files are saved in the '{results_dir}/' directory.
{'='*80}
"""

# Save summary report
with open(f"{results_dir}/summary_report.txt", 'w') as f:
    f.write(summary_report)

print(summary_report)

print("\n" + "="*80)
print("SECTION 4.3 COMPLETED SUCCESSFULLY!")
print("="*80)
print(f"\nAll results have been saved to the '{results_dir}/' directory.")
print("You can now proceed with analysis and interpretation for your report.")

