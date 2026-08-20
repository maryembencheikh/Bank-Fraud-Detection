# Bank Fraud Detection with Machine Learning

## Overview

This project develops an end-to-end Machine Learning system for detecting fraudulent financial transactions.

The main challenge is the highly imbalanced dataset, where fraudulent transactions represent only **0.1291%** of all transactions.

Several classification models were trained and compared, followed by decision threshold optimization to achieve a high fraud detection rate while improving precision.

## Dataset

- **Total transactions:** 6,362,620
- **Fraudulent transactions:** 8,213
- **Fraud rate:** 0.1291%
- **Features:** 11

The main transaction features include:

- `step`
- `type`
- `amount`
- `oldbalanceOrg`
- `newbalanceOrig`
- `oldbalanceDest`
- `newbalanceDest`

## Machine Learning Models

Three classification models were trained:

- Logistic Regression
- Random Forest
- XGBoost

Class imbalance was addressed using:

- `class_weight="balanced"` for Logistic Regression and Random Forest
- `scale_pos_weight` for XGBoost

## Model Evaluation

Because fraud is a highly imbalanced classification problem, accuracy alone is not sufficient.

The models were evaluated using:

- Precision
- Recall
- ROC-AUC
- Average Precision (PR-AUC)

### Results

| Model | ROC-AUC | PR-AUC |
|---|---:|---:|
| **XGBoost** | **0.9981** | **0.8606** |
| Random Forest | 0.9978 | 0.8320 |
| Logistic Regression | 0.9775 | 0.5505 |

**XGBoost achieved the best overall performance**, with a ROC-AUC of **0.9981** and a PR-AUC of **0.8606**.

## Threshold Optimization

The default classification threshold of `0.5` was not used for the final decision.

Instead, the Precision-Recall curve was used to find a threshold achieving approximately **90% fraud recall** while maximizing precision.

### Optimized threshold

Threshold = 0.9084
Precision = 34.7%
Recall = 90.0%

# The final decision rule is:

Fraud probability >= 0.9084 → Fraud
Fraud probability < 0.9084  → Legitimate

This threshold allows the model to detect approximately 9 out of 10 fraudulent transactions while limiting the number of transactions flagged for review.
## Machine Learning Workflow:
Data
 ↓
Exploratory Data Analysis
 ↓
Feature Engineering & Preprocessing
 ↓
Class Imbalance Handling
 ↓
Model Training
 ↓
Model Evaluation
 ↓
Model Comparison
 ↓
Threshold Optimization
 ↓
XGBoost Selection
 ↓
Model Export
Technologies
Python
Pandas
NumPy
Matplotlib
Seaborn
Scikit-learn
XGBoost
Joblib
Jupyter Notebook
Model Export

# The final XGBoost model and its optimized decision threshold were saved using Joblib:

joblib.dump(
    best_model_artifact,
    "best_fraud_model_tuned.pkl"
)

# The saved artifact contains:

Model name
Trained model
Optimized threshold
Feature names
Key Takeaways
The dataset is highly imbalanced, with fraud representing only 0.1291% of transactions.
XGBoost achieved the best performance among the tested models.
PR-AUC was particularly useful for comparing models under severe class imbalance.
Threshold optimization improved the balance between fraud detection and false alerts.
The final XGBoost model achieved 90% recall at an optimized threshold of 0.9084.


# Author

Maryem Ben Cheikh

Engineering student interested in Data Science, Machine Learning and Data Analytics.