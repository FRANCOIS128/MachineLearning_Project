# model_training.py

Train multiple classifiers, evaluate, and visualize performance and feature importance.

## Usage
```bash
python model_training.py
```

## Prerequisites
- Run `data_cleaning.py` first to create `preprocessed_data/` files

## Outputs (model_results/)
- `model_comparison.csv`
- Per-model: `*_classification_report.csv`, `*_confusion_matrix.csv`
- Figures: `model_comparison_overview.png`, `confusion_matrix_best_model.png`,
  `feature_importance_comparison.png`, `per_class_performance.png`

## Models
- Logistic Regression (multinomial)
- Random Forest
- Gradient Boosting

## Evaluation
- Accuracy, Precision, Recall, F1-score
- Confusion matrices
- Feature importance across models
