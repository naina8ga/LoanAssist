"""
preprocessing.py
-----------------
Cleaning, imputation, feature engineering, and encoding for LoanAssist.
Used by both training (train_models.py) and inference (app.py / predict.py).
"""

import pandas as pd
import numpy as np

NUMERIC_COLS = [
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
    "Loan_Amount_Term", "Credit_History",
]
CATEGORICAL_COLS = [
    "Gender", "Married", "Dependents", "Education",
    "Self_Employed", "Property_Area",
]
TARGET_COL = "Loan_Status"


import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_raw(path=None):
    if path is None:
        path = os.path.join(BASE_DIR, "data", "loan_data.csv")
    return pd.read_csv(path)


def clean_and_impute(df: pd.DataFrame, fit_values: dict | None = None):
    """
    Impute missing values. If fit_values is None, compute them from this df
    (training time) and return them alongside the cleaned df so the exact
    same values can be reused at inference time (avoids train/test leakage
    and keeps inference consistent with training).
    """
    df = df.copy()
    computed = {}

    for col in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]:
        val = fit_values[col] if fit_values else df[col].median()
        df[col] = df[col].fillna(val)
        computed[col] = val

    for col in ["Gender", "Married", "Dependents", "Self_Employed"]:
        val = fit_values[col] if fit_values else df[col].mode(dropna=True)[0]
        df[col] = df[col].fillna(val)
        computed[col] = val

    # Credit_History missing is itself informative (often means "unknown" /
    # thin credit file) — impute with the mode but flag it as a feature.
    df["Credit_History_Missing"] = df["Credit_History"].isna().astype(int)
    val = fit_values["Credit_History"] if fit_values else df["Credit_History"].mode(dropna=True)[0]
    df["Credit_History"] = df["Credit_History"].fillna(val)
    computed["Credit_History"] = val

    return df, computed


def cap_outliers(df: pd.DataFrame, bounds: dict | None = None):
    """IQR-based capping on income and loan amount."""
    df = df.copy()
    computed = {}
    for col in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]:
        if bounds and col in bounds:
            low, high = bounds[col]
        else:
            q1, q3 = df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        df[col] = df[col].clip(lower=max(low, 0), upper=high)
        computed[col] = (max(low, 0), high)
    return df, computed


def engineer_features(df: pd.DataFrame):
    df = df.copy()
    df["Total_Income"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["Loan_to_Income_Ratio"] = df["LoanAmount"] / ((df["Total_Income"] / 1000) + 1)
    df["EMI"] = df["LoanAmount"] / (df["Loan_Amount_Term"].replace(0, np.nan))
    df["EMI"] = df["EMI"].fillna(df["EMI"].median())
    df["Has_Coapplicant"] = (df["CoapplicantIncome"] > 0).astype(int)
    return df


def encode(df: pd.DataFrame, columns=None):
    """One-hot encode categoricals; align columns to a fixed schema at inference."""
    df = df.copy()
    df["Dependents"] = df["Dependents"].replace("3+", "3")
    encoded = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)
    if columns is not None:
        for c in columns:
            if c not in encoded.columns:
                encoded[c] = 0
        encoded = encoded[columns]
    return encoded


def full_pipeline_fit(df: pd.DataFrame):
    """Run the full pipeline on training data; returns X, y, and a dict of
    fitted parameters needed to replicate this exact transform at inference."""
    df, impute_vals = clean_and_impute(df)
    df, outlier_bounds = cap_outliers(df)
    df = engineer_features(df)

    y = (df[TARGET_COL] == "Y").astype(int)
    drop_cols = [TARGET_COL, "Loan_ID"]
    feat_df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    encoded = encode(feat_df)
    feature_columns = list(encoded.columns)

    artifacts = {
        "impute_vals": impute_vals,
        "outlier_bounds": outlier_bounds,
        "feature_columns": feature_columns,
    }
    return encoded, y, artifacts


def full_pipeline_transform(df: pd.DataFrame, artifacts: dict):
    """Apply a previously-fitted pipeline (from full_pipeline_fit) to new data,
    e.g. a single applicant submitted through the Streamlit app."""
    df, _ = clean_and_impute(df, fit_values=artifacts["impute_vals"])
    df, _ = cap_outliers(df, bounds=artifacts["outlier_bounds"])
    df = engineer_features(df)

    drop_cols = [TARGET_COL, "Loan_ID"]
    feat_df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    encoded = encode(feat_df, columns=artifacts["feature_columns"])
    return encoded
