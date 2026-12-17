# Predictive Churn Analysis — Workora Task 8

A reproducible scikit-learn pipeline that forecasts customer churn probability,
built as the final task of the Workora Data Analytics virtual internship.

**All data is synthetic learning data supplied by Workora. Nothing here
represents real business results.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/boyinanaganavadeepsai-cell/workora-churn-model/blob/main/Workora_Task8_Predictive_Churn_Analysis.ipynb)


## Contents

| File | What it is |
|---|---|
| `Workora_Task8_Predictive_Churn_Analysis.ipynb` | The full analysis notebook. Self-contained — the dataset is embedded, so it runs top to bottom with no uploads. |
| `Workora_Task8_Churn_Model_Report.pdf` | 9-page report: method, model comparison, error analysis, drivers, limitations. |
| `churn_risk_scores.csv` | Per-customer churn probability, prediction and risk band for all 800 customers. |

## Dataset

`customer_churn_model_v2.csv` — 800 labelled customer records, 13 columns,
41.75% churn rate, no missing values and no duplicates. It is embedded inside
the notebook (base64 + gzip), so the notebook is fully reproducible on its own.

## Method

- **Encoding:** One-Hot for categorical fields, MinMax scaling for numerics —
  both inside a `ColumnTransformer` within a `Pipeline`, so the encoder and
  scaler are fitted on training rows only and cannot leak test information.
- **Split:** stratified 80/20, `random_state=42` → 640 train / 160 test rows at
  an identical 41.8% churn rate.
- **Models:** Logistic Regression, Decision Tree, Random Forest, each with
  `class_weight="balanced"` so the model cannot score well by defaulting to
  "will stay".
- **Metrics:** precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, and
  five-fold cross-validated ROC-AUC.

## Results (held-out test set, threshold 0.50)

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| **Logistic Regression** | 0.573 | 0.701 | 0.631 | **0.681** |
| Decision Tree | 0.538 | 0.731 | 0.620 | 0.658 |
| Random Forest | 0.597 | 0.642 | 0.619 | 0.679 |

Logistic Regression ranks best by ROC-AUC; Random Forest is within two
thousandths, and the cross-validation scores overlap within one standard
deviation, so the simpler interpretable model is preferred. The notebook selects
the winner automatically by ROC-AUC.

Predicting "no churn" for everyone would score 58.1% accuracy; the model reaches
65.6%.

## Risk bands

| Band | Probability | Customers | Actual churn |
|---|---|---|---|
| Low | 0.00 – 0.30 | 223 | 16.1% |
| Medium | 0.30 – 0.60 | 263 | 38.0% |
| High | 0.60 – 1.00 | 314 | 63.1% |

## Drivers

Late payments (+1.284 log-odds) are the strongest churn signal, followed by
contract type — Two Year (−1.395) and One Year (−1.279) are strongly protective
— and tenure (−0.471). Support tickets and the Southern region also associate
with higher churn.

## How to run

**In Colab (recommended):** click the *Open in Colab* badge above, or open
`https://colab.research.google.com/github/boyinanaganavadeepsai-cell/workora-churn-model/blob/main/Workora_Task8_Predictive_Churn_Analysis.ipynb`
then choose **Runtime → Run all**. Takes about a minute; the dataset is embedded
so nothing needs uploading.

**In Jupyter locally:** download the `.ipynb` and open it, then **Run all**. It writes
`churn_risk_scores.csv` when it finishes. Requirements: `pandas`, `numpy`,
`scikit-learn`, `matplotlib`, `seaborn`.

## Limitations

Synthetic data; a single split with 160 test rows, so ROC-AUC carries roughly
±0.08 uncertainty; no time dimension, so the model predicts *who* is at risk, not
*when*; coefficients describe association, not causation; no subgroup fairness
audit was performed. The model is a prioritisation aid, not an automated
decision tool.
