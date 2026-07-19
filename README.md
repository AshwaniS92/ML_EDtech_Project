# ExtraaLearn — Lead Conversion Prediction 🎯

A machine learning group project comparing four classification models to predict which leads will convert into paying customers for ExtraaLearn, an EdTech startup.

**Team:** Srividhya (Decision Tree) · Ganesh (KNN) · Tony (Logistic Regression) · Ashwani (Random Forest)
*University of Europe for Applied Sciences | Machine Learning Foundation, 2025–26*

## Problem

Supervised binary classification: predict lead conversion (1) vs. no conversion (0) and identify the key drivers behind it.

## Dataset

- **4,612 leads** · 14 input features · ~30% conversion rate · no missing values
- Features include age, occupation, first interaction channel, profile completion, website engagement, and marketing channel flags

## Approach

All four models trained and evaluated on the **same 70/30 stratified split** (seed=42) for a fair comparison:

1. Drop non-predictive ID column
2. One-hot encode categoricals (`drop_first=True`)
3. Stratified train/test split
4. StandardScaler (fit on train only) — applied to KNN & Logistic Regression

## Results

| Model | Accuracy | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| **Random Forest** ★ | 87.2% | 77.3% | 80.5% | **0.934** |
| Decision Tree | 85.6% | 75.4% | 78.5% | 0.912 |
| Logistic Regression | 84.1% | 67.2% | 74.7% | 0.921 |
| KNN | 83.5% | 68.9% | 75.1% | 0.891 |

**Winner: Random Forest** — highest AUC and recall, with `class_weight='balanced'` handling the class imbalance.

## Key Insights

- `time_spent_on_website` is the #1 conversion driver across all models
- Website-first interaction signals higher intent than mobile app
- ROC-AUC used as primary metric — accuracy alone is misleading with imbalanced classes

## Future Work

Threshold tuning, XGBoost/LightGBM benchmarking, SMOTE oversampling, temporal validation, and SHAP explainability.
