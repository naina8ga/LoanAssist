"""
mlops_utils.py
---------------
Minimal MLOps helpers for LoanAssist:
  - log_prediction(): appends every prediction made by the app to a CSV log
    (inputs, prediction, confidence, model version, timestamp) for audit.
  - check_drift(): compares the feature distribution of recently logged
    predictions against the training distribution using a simple statistical
    test, and flags a retraining recommendation if drift is detected.
  - list_model_versions(): shows all saved model versions (for rollback).

This is intentionally lightweight (CSV + scipy) so it runs anywhere without
extra infrastructure (no MLflow/Airflow required) while still demonstrating
the core MLOps ideas asked for in the assignment: versioning, logging,
monitoring, and a retraining trigger.
"""

import os
import glob
import json
import datetime
import pandas as pd
from scipy import stats

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_PATH = os.path.join(BASE_DIR, "logs", "prediction_log.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")


def log_prediction(applicant_input: dict, prediction: str, confidence: float, model_version: str):
    row = {
        **applicant_input,
        "prediction": prediction,
        "confidence": round(float(confidence), 4),
        "model_version": model_version,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    df_row = pd.DataFrame([row])
    if os.path.exists(LOG_PATH):
        df_row.to_csv(LOG_PATH, mode="a", header=False, index=False)
    else:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        df_row.to_csv(LOG_PATH, mode="w", header=True, index=False)
    return row


def check_drift(train_df: pd.DataFrame, feature="ApplicantIncome", alpha=0.05):
    """
    Kolmogorov-Smirnov two-sample test comparing the distribution of `feature`
    in the training data vs. the logged live-prediction inputs. A low p-value
    (< alpha) suggests the incoming applicant population has drifted from the
    population the model was trained on, and retraining should be considered.
    """
    if not os.path.exists(LOG_PATH):
        return {"status": "no_logs_yet", "recommendation": "Not enough live data to assess drift."}

    log_df = pd.read_csv(LOG_PATH)
    if len(log_df) < 30:
        return {"status": "insufficient_samples", "n_logged": len(log_df),
                "recommendation": f"Need >= 30 logged predictions to test for drift (have {len(log_df)})."}

    stat, p_value = stats.ks_2samp(train_df[feature].dropna(), log_df[feature].dropna())
    drifted = p_value < alpha
    return {
        "status": "drift_detected" if drifted else "stable",
        "feature": feature,
        "ks_statistic": round(float(stat), 4),
        "p_value": round(float(p_value), 4),
        "n_logged": len(log_df),
        "recommendation": (
            "Retraining recommended: incoming applicant distribution has "
            "significantly shifted from the training distribution."
            if drifted else
            "No significant drift detected; current model remains valid."
        ),
    }


def list_model_versions():
    files = sorted(glob.glob(f"{MODEL_DIR}/metrics_*.json"))
    versions = []
    for f in files:
        with open(f) as fh:
            versions.append(json.load(fh))
    return versions


if __name__ == "__main__":
    print("Saved model versions:")
    for v in list_model_versions():
        print(f"  {v['version']}  |  {v['best_model']}  |  "
              f"ROC-AUC={v['metrics']['roc_auc']:.3f}")
