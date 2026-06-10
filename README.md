# Credit Card Fraud Detection

A machine learning project to detect fraudulent credit card transactions using
Python, Scikit-learn, and data visualization libraries.

## Problem Statement

Credit card fraud is a critical risk management challenge in financial services.
This project builds and compares two classification models to identify fraudulent
transactions from a highly imbalanced real-world dataset of 284,807 transactions
where only 0.17% are fraudulent.

## Dataset

- **Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions
- **Fraud rate:** 0.17% (highly imbalanced)
- **Features:** 30 PCA-transformed features + Amount + Time

> Dataset not included in repo due to size. Download from Kaggle link above.

## Approach

1. **Exploratory Data Analysis (EDA)** — class distribution, amount patterns, correlation heatmap
2. **Preprocessing** — StandardScaler on Amount and Time columns
3. **Class Imbalance Handling** — SMOTE (Synthetic Minority Oversampling Technique)
4. **Model Training** — Logistic Regression and Random Forest Classifier
5. **Evaluation** — Classification report, Confusion Matrix, ROC Curve, AUC-ROC score

## Results

| Model | Accuracy | Fraud Precision | Fraud Recall | AUC-ROC |
|---|---|---|---|---|
| Logistic Regression | 97% | 0.06 | 0.92 | 0.9698 |
| Random Forest | 100% | 0.82 | 0.82 | 0.9688 |

**Key finding:** Random Forest significantly outperforms Logistic Regression on
fraud precision (0.82 vs 0.06), making it the better model for production use
where false positives are costly.

## Visualizations

### Class Distribution
![Class Distribution](class_distribution.png)

### Transaction Amount Distribution
![Amount Distribution](amount_distribution.png)

### Correlation Heatmap
![Correlation Heatmap](correlation_heatmap.png)

### Confusion Matrices
![Confusion Matrices](confusion_matrices.png)

### ROC Curve
![ROC Curve](roc_curve.png)

### Feature Importance
![Feature Importance](feature_importance.png)

### Model Comparison
![Model Comparison](model_comparison.png)

## Tech Stack

- Python 3.x
- Pandas, NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Matplotlib, Seaborn
- Jupyter Notebook / VS Code

## Key Concepts Demonstrated

- Handling class imbalance in fraud detection datasets
- SMOTE oversampling technique
- Binary classification with Logistic Regression and Random Forest
- Model evaluation using AUC-ROC, Precision, Recall, F1-Score
- Feature importance analysis for risk signal identification

## How to Run

```bash
# Clone the repo
git clone https://github.com/TZ-ArbaazBaig/credit-card-fraud-detection.git
cd credit-card-fraud-detection

# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn imbalanced-learn jupyter

# Download dataset from Kaggle and place creditcard.csv in the folder

# Open notebook
jupyter notebook fraud_detection.ipynb
```

## Author

**Arbaaz Baig A** — [LinkedIn](https://www.linkedin.com/in/arbaaz-baig-84b0782a6/) | [GitHub](https://github.com/TZ-ArbaazBaig) | [Portfolio](https://personal-portfolio-alpha-snowy-69.vercel.app/)