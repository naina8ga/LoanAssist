"""
eda.py
------
Exploratory Data Analysis for LoanAssist. Produces and saves plots to
figures/, and prints statistical test results used in the synopsis.
"""

import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, "src"))
from preprocessing import load_raw, clean_and_impute, engineer_features

sns.set_theme(style="whitegrid")
FIG_DIR = os.path.join(BASE_DIR, "figures")


def main():
    df = load_raw()
    df, _ = clean_and_impute(df)
    df = engineer_features(df)

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(5, 4))
    df["Loan_Status"].value_counts().plot(kind="bar", color=["#2E7D32", "#C62828"], ax=ax)
    ax.set_title("Loan Approval Distribution")
    ax.set_xlabel("Loan Status")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/01_target_distribution.png", dpi=130)
    plt.close()

    # 2. Income distributions
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(df["ApplicantIncome"], kde=True, ax=axes[0], color="#1565C0")
    axes[0].set_title("Applicant Income Distribution")
    sns.histplot(df["LoanAmount"], kde=True, ax=axes[1], color="#6A1B9A")
    axes[1].set_title("Loan Amount Distribution")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/02_income_loan_distributions.png", dpi=130)
    plt.close()

    # 3. Approval rate by Credit History
    fig, ax = plt.subplots(figsize=(5, 4))
    rate = df.groupby("Credit_History")["Loan_Status"].apply(lambda x: (x == "Y").mean())
    rate.plot(kind="bar", color="#00838F", ax=ax)
    ax.set_title("Approval Rate by Credit History")
    ax.set_ylabel("Approval Rate")
    ax.set_xlabel("Credit History (1 = good)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/03_approval_by_credit_history.png", dpi=130)
    plt.close()

    # 4. Approval rate by Education & Property Area
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    df.groupby("Education")["Loan_Status"].apply(lambda x: (x == "Y").mean()).plot(
        kind="bar", ax=axes[0], color="#EF6C00")
    axes[0].set_title("Approval Rate by Education")
    axes[0].set_ylabel("Approval Rate")
    df.groupby("Property_Area")["Loan_Status"].apply(lambda x: (x == "Y").mean()).plot(
        kind="bar", ax=axes[1], color="#2E7D32")
    axes[1].set_title("Approval Rate by Property Area")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/04_approval_by_education_area.png", dpi=130)
    plt.close()

    # 5. Correlation heatmap (numeric features)
    num_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
                "Loan_Amount_Term", "Credit_History", "Total_Income",
                "Loan_to_Income_Ratio", "EMI"]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/05_correlation_heatmap.png", dpi=130)
    plt.close()

    # ---- Statistical tests ----
    print("=" * 60)
    print("STATISTICAL SIGNIFICANCE TESTS")
    print("=" * 60)

    # Chi-square: Credit History vs Loan Status
    ct = pd.crosstab(df["Credit_History"], df["Loan_Status"])
    chi2, p, _, _ = stats.chi2_contingency(ct)
    print(f"Chi-square (Credit_History vs Loan_Status): chi2={chi2:.2f}, p={p:.2e}")

    # Chi-square: Education vs Loan Status
    ct2 = pd.crosstab(df["Education"], df["Loan_Status"])
    chi2b, pb, _, _ = stats.chi2_contingency(ct2)
    print(f"Chi-square (Education vs Loan_Status): chi2={chi2b:.2f}, p={pb:.3f}")

    # t-test: Total Income for approved vs not approved
    approved = df.loc[df["Loan_Status"] == "Y", "Total_Income"]
    rejected = df.loc[df["Loan_Status"] == "N", "Total_Income"]
    t, pt = stats.ttest_ind(approved, rejected, equal_var=False)
    print(f"t-test (Total_Income, approved vs rejected): t={t:.2f}, p={pt:.3f}")

    print("\nSaved 5 figures to figures/")


if __name__ == "__main__":
    main()
