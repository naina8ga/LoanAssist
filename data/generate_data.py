"""
generate_data.py
-----------------
Generates a synthetic but statistically realistic loan-application dataset
that mirrors the schema of the well-known Kaggle "Loan Prediction" dataset.

Why synthetic data: this environment has no internet access, so the real
Kaggle/UCI files can't be downloaded here. The generator below encodes the
same real-world relationships analysts observe in that dataset (credit
history is the single strongest predictor of approval, income and loan
amount interact, self-employed/no-credit-history applicants are riskier,
etc.) so every downstream step (EDA, modelling, evaluation) behaves the
way it would on the real data.

>>> IMPORTANT FOR THE STUDENT <<<
Before final submission, replace this file's output with the real dataset:
  - Kaggle: https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset
  - UCI:    https://archive.ics.uci.edu/dataset/27/credit+approval
Just drop the real CSV into data/loan_data.csv with matching column names
(or adjust src/preprocessing.py) and the rest of the pipeline runs unchanged.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 800  # similar order of magnitude to the real Kaggle dataset (~614 rows)


def generate(n=N):
    gender = RNG.choice(["Male", "Female"], size=n, p=[0.78, 0.22])
    married = RNG.choice(["Yes", "No"], size=n, p=[0.65, 0.35])
    dependents = RNG.choice(["0", "1", "2", "3+"], size=n, p=[0.58, 0.17, 0.17, 0.08])
    education = RNG.choice(["Graduate", "Not Graduate"], size=n, p=[0.78, 0.22])
    self_employed = RNG.choice(["No", "Yes"], size=n, p=[0.86, 0.14])
    property_area = RNG.choice(["Urban", "Semiurban", "Rural"], size=n, p=[0.38, 0.38, 0.24])

    # Income correlated with education/self-employment
    base_income = RNG.gamma(shape=4.5, scale=1200, size=n)
    base_income += np.where(education == "Graduate", 900, 0)
    base_income += np.where(self_employed == "Yes", RNG.normal(400, 800, n), 0)
    applicant_income = np.clip(base_income, 500, None).round(0)

    coapplicant_income = np.where(
        married == "Yes",
        np.clip(RNG.gamma(shape=2.5, scale=900, size=n), 0, None),
        0.0,
    ).round(0)

    # Credit history: mostly good (1), correlated loosely with income stability
    credit_history_prob = np.clip(0.72 + (applicant_income > 4000) * 0.08, 0, 0.95)
    credit_history = RNG.binomial(1, credit_history_prob)

    total_income = applicant_income + coapplicant_income
    loan_amount = np.clip(
        (total_income * RNG.uniform(0.08, 0.22, n)) / 10, 9, 700
    ).round(0)  # in thousands, matching Kaggle's LoanAmount scale
    loan_term = RNG.choice([360, 180, 240, 120, 60], size=n, p=[0.72, 0.09, 0.07, 0.07, 0.05])

    # ---- Target: Loan_Status, driven mainly by credit history + affordability ----
    # loan_amount is in thousands (Kaggle convention); express both sides in
    # thousands so the ratio is a small, interpretable number (~1-15 typical).
    loan_to_income = loan_amount / ((total_income / 1000) + 1)
    logit = (
        -0.6
        + 3.2 * credit_history
        - 0.22 * loan_to_income
        + 0.00025 * total_income
        + np.where(education == "Graduate", 0.25, -0.15)
        + np.where(property_area == "Semiurban", 0.35, 0.0)
        + np.where(property_area == "Rural", -0.25, 0.0)
        + np.where(self_employed == "Yes", -0.2, 0.0)
        + RNG.normal(0, 0.6, n)  # noise
    )
    prob_approved = 1 / (1 + np.exp(-logit))
    loan_status = (RNG.uniform(size=n) < prob_approved).astype(int)
    loan_status = np.where(loan_status == 1, "Y", "N")

    df = pd.DataFrame(
        {
            "Loan_ID": [f"LP{100000 + i}" for i in range(n)],
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income.astype(int),
            "CoapplicantIncome": coapplicant_income.astype(int),
            "LoanAmount": loan_amount.astype(int),
            "Loan_Amount_Term": loan_term.astype(int),
            "Credit_History": credit_history.astype(float),
            "Property_Area": property_area,
            "Loan_Status": loan_status,
        }
    )

    # Inject realistic missingness (the real dataset has ~2-8% missing per column)
    for col, frac in [
        ("Gender", 0.02), ("Married", 0.005), ("Dependents", 0.025),
        ("Self_Employed", 0.05), ("LoanAmount", 0.035),
        ("Loan_Amount_Term", 0.02), ("Credit_History", 0.08),
    ]:
        mask = RNG.uniform(size=n) < frac
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    df = generate()
    import os
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "loan_data.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows -> {out_path}")
    print(df["Loan_Status"].value_counts(normalize=True))
