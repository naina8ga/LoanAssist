# LoanAssist — Smart Loan Approval Prediction System

A complete, runnable implementation for the *Fundamentals of Computing for
Data Science Lab (26B16CS318)* mini-project: data preprocessing, EDA,
multi-model comparison, evaluation, an interactive Streamlit app, and basic
MLOps (versioning, logging, drift monitoring).

## ⚠️ About the dataset

This code was built in a sandbox with **no internet access**, so it ships
with a **synthetic dataset** (`data/generate_data.py`) that mimics the
schema and statistical relationships of the real Kaggle "Loan Prediction"
dataset (credit history is the dominant predictor, income/loan-amount
interact, etc.) — so all the numbers below (ROC-AUC ≈ 0.82, etc.) are
representative but not from real applicants.

**Before you submit, swap in the real dataset:**
1. Download it from Kaggle: https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset
   (or UCI Credit Approval: https://archive.ics.uci.edu/dataset/27/credit+approval)
2. Save it as `data/loan_data.csv` with the same column names shown below.
3. Re-run `python src/eda.py` and `python src/train_models.py` — nothing
   else needs to change.

## Project structure

```
LoanAssist/
├── data/
│   ├── generate_data.py     # synthetic data generator (replace with real Kaggle CSV)
│   └── loan_data.csv        # the dataset used
├── src/
│   ├── preprocessing.py     # cleaning, imputation, feature engineering, encoding
│   ├── eda.py                # exploratory analysis + statistical tests -> figures/
│   ├── train_models.py      # trains & compares 4 models, saves best -> models/
│   └── mlops_utils.py       # prediction logging + drift detection
├── app.py                    # Streamlit deployment app
├── figures/                  # EDA plots, confusion matrix, ROC curve, feature importance
├── models/                   # saved model bundles (versioned) + metrics
├── logs/                     # prediction log (created when app.py is used)
└── requirements.txt
```

## Dataset columns

| Column | Description |
|---|---|
| Gender, Married, Dependents | Demographics |
| Education, Self_Employed | Education level, employment type |
| ApplicantIncome, CoapplicantIncome | Monthly income |
| LoanAmount, Loan_Amount_Term | Requested loan (in thousands) and term (days) |
| Credit_History | 1 = good credit history, 0 = poor/none |
| Property_Area | Urban / Semiurban / Rural |
| Loan_Status | Target: Y = approved, N = not approved |

## How to run

```bash
pip install -r requirements.txt

# 1. (Re)generate the dataset — or drop your own loan_data.csv in data/
python data/generate_data.py

# 2. Exploratory Data Analysis (saves plots to figures/, prints stats tests)
python src/eda.py

# 3. Train, compare, and save the best model (saves to models/)
python src/train_models.py

# 4. Launch the interactive app
streamlit run app.py
```

## What each stage does

**Preprocessing** (`src/preprocessing.py`) — median/mode imputation,
IQR-based outlier capping on income and loan amount, feature engineering
(`Total_Income`, `Loan_to_Income_Ratio`, `EMI`, `Has_Coapplicant`), and
one-hot encoding. The exact fitted imputation values and column schema are
saved alongside the model so the Streamlit app applies an *identical*
transform to new applicants.

**EDA** (`src/eda.py`) — distribution plots, approval rate by credit
history / education / property area, a correlation heatmap, plus a
chi-square test (categorical association) and t-test (income difference
between approved/rejected groups) to confirm the patterns are
statistically significant, not noise.

**Modelling** (`src/train_models.py`) — trains and compares Logistic
Regression, Decision Tree, Random Forest, and Gradient Boosting (a
scikit-learn stand-in for XGBoost — see the note in that file if you have
internet access and want to swap in real XGBoost). Class imbalance is
handled with random oversampling of the minority class on the training
split only. Model selection is by test-set ROC-AUC, confirmed with 5-fold
stratified cross-validation. Saves a versioned model bundle plus a
comparison table, confusion matrix, ROC curve, and feature-importance plot.

**Deployment** (`app.py`) — a Streamlit form where a loan officer enters
applicant details and gets an instant Approved/Not Approved prediction
with a confidence score and the top features driving the model overall.

**MLOps** (`src/mlops_utils.py`) — every prediction made through the app
is logged to `logs/prediction_log.csv` (inputs, prediction, confidence,
model version, timestamp). A `check_drift()` function runs a
Kolmogorov–Smirnov test comparing the income distribution of recent live
predictions against the training data, flagging when retraining should be
considered. Each training run saves a timestamped model version alongside
a stable `loan_model_latest.joblib` pointer, so you can roll back to any
previous version if needed.

## Results (on the synthetic dataset)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Gradient Boosting | 0.775 | 0.821 | 0.878 | 0.849 | **0.816** |
| Logistic Regression | 0.762 | 0.824 | 0.852 | 0.838 | 0.809 |
| Random Forest | 0.775 | 0.811 | 0.896 | 0.851 | 0.797 |
| Decision Tree | 0.706 | 0.809 | 0.774 | 0.791 | 0.697 |

Gradient Boosting was selected (highest ROC-AUC), with 5-fold CV
ROC-AUC = 0.924 ± 0.020, confirming stable performance across folds.
Full numbers are in `models/model_comparison.csv` and
`models/metrics_*.json`; re-run the scripts on the real dataset to get
your own results for the synopsis/report.

## Ethical notes (see synopsis for full discussion)

The model can only be as fair as its training data. Before presenting
results, check approval-rate parity across Gender / Property_Area in
`figures/04_approval_by_education_area.png`-style breakdowns, and always
treat the model's output as a decision-support signal for a human
reviewer — not an automated final decision.
