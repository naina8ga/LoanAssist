"""
train_models.py
----------------
Trains and compares Logistic Regression, Decision Tree, Random Forest, and
Gradient Boosting classifiers for loan-approval prediction. Handles class
imbalance, evaluates with multiple metrics, picks the best model by ROC-AUC,
and saves it + its preprocessing artifacts + a metrics report.

Note on XGBoost: this sandbox has no internet access so the `xgboost`
package couldn't be installed. `GradientBoostingClassifier` (scikit-learn)
is used as a drop-in substitute — it is the same family of algorithm
(sequential boosted trees). Swap in `xgboost.XGBClassifier` with the same
.fit()/.predict_proba() calls once you're in an environment with the
package installed; the rest of the pipeline is unaffected.
"""

import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, classification_report,
)

import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, "src"))
from preprocessing import load_raw, full_pipeline_fit

MODEL_DIR = os.path.join(BASE_DIR, "models")
FIG_DIR = os.path.join(BASE_DIR, "figures")
RANDOM_STATE = 42


def manual_oversample(X, y, random_state=42):
    """Simple minority-class random oversampling (imbalanced-learn / SMOTE
    is unavailable offline in this sandbox). Applied to TRAIN data only."""
    rng = np.random.default_rng(random_state)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    counts = y.value_counts()
    minority_class = counts.idxmin()
    n_to_add = counts.max() - counts.min()
    minority_idx = y[y == minority_class].index.to_numpy()
    sample_idx = rng.choice(minority_idx, size=n_to_add, replace=True)
    X_over = pd.concat([X, X.loc[sample_idx]], ignore_index=True)
    y_over = pd.concat([y, y.loc[sample_idx]], ignore_index=True)
    return X_over, y_over


def evaluate(name, model, X_test, y_test, scaled=False, scaler=None):
    X_eval = scaler.transform(X_test) if scaled else X_test
    y_pred = model.predict(X_eval)
    y_proba = model.predict_proba(X_eval)[:, 1]
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


def main():
    df = load_raw()
    X, y, artifacts = full_pipeline_fit(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    X_train_bal, y_train_bal = manual_oversample(X_train, y_train, RANDOM_STATE)
    print(f"Train size before balancing: {len(y_train)}  after: {len(y_train_bal)}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_bal)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=250, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE
        ),
    }

    results = []
    fitted = {}
    for name, model in models.items():
        uses_scaled = name == "Logistic Regression"
        if uses_scaled:
            model.fit(X_train_scaled, y_train_bal)
        else:
            model.fit(X_train_bal, y_train_bal)
        fitted[name] = model
        res = evaluate(name, model, X_test, y_test, scaled=uses_scaled, scaler=scaler)
        results.append(res)
        print(f"\n--- {name} ---")
        print(f"Accuracy={res['accuracy']:.3f}  Precision={res['precision']:.3f}  "
              f"Recall={res['recall']:.3f}  F1={res['f1']:.3f}  ROC-AUC={res['roc_auc']:.3f}")

    # 5-fold cross-validation (stability check) on the best-by-ROC-AUC model, on balanced train set
    best = max(results, key=lambda r: r["roc_auc"])
    best_name = best["model"]
    best_model = fitted[best_name]
    print(f"\nBest model by ROC-AUC: {best_name}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_data = X_train_scaled if best_name == "Logistic Regression" else X_train_bal
    cv_scores = cross_val_score(best_model, cv_data, y_train_bal, cv=cv, scoring="roc_auc")
    print(f"5-fold CV ROC-AUC: mean={cv_scores.mean():.3f}  std={cv_scores.std():.3f}")

    # ---- Save comparison table ----
    comp_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k not in ("y_pred", "y_proba")} for r in results]
    ).sort_values("roc_auc", ascending=False)
    comp_df.to_csv(f"{MODEL_DIR}/model_comparison.csv", index=False)
    print("\nModel comparison:\n", comp_df.to_string(index=False))

    # ---- Confusion matrix + ROC curve for best model ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    cm = confusion_matrix(y_test, best["y_pred"])
    im = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_title(f"Confusion Matrix — {best_name}")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["Not Approved", "Approved"])
    axes[0].set_yticks([0, 1]); axes[0].set_yticklabels(["Not Approved", "Approved"])
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, str(cm[i, j]), ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)

    fpr, tpr, _ = roc_curve(y_test, best["y_proba"])
    axes[1].plot(fpr, tpr, label=f"{best_name} (AUC={best['roc_auc']:.3f})", color="#1565C0")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="grey")
    axes[1].set_title("ROC Curve — Best Model")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/06_confusion_matrix_roc.png", dpi=130)
    plt.close()

    # ---- Feature importance (best model, if tree-based; else coefficients) ----
    fig, ax = plt.subplots(figsize=(7, 6))
    if hasattr(best_model, "feature_importances_"):
        importances = pd.Series(best_model.feature_importances_, index=X.columns)
    else:
        importances = pd.Series(np.abs(best_model.coef_[0]), index=X.columns)
    importances = importances.sort_values(ascending=True).tail(12)
    importances.plot(kind="barh", ax=ax, color="#00838F")
    ax.set_title(f"Top Feature Importances — {best_name}")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/07_feature_importance.png", dpi=130)
    plt.close()

    print("\nClassification report (best model):")
    print(classification_report(y_test, best["y_pred"], target_names=["Not Approved", "Approved"]))

    # ---- Persist model + artifacts (versioned, for basic MLOps) ----
    import datetime
    version = datetime.datetime.now().strftime("v%Y%m%d_%H%M%S")
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "scaler": scaler if best_name == "Logistic Regression" else None,
        "uses_scaler": best_name == "Logistic Regression",
        "feature_columns": artifacts["feature_columns"],
        "impute_vals": artifacts["impute_vals"],
        "outlier_bounds": artifacts["outlier_bounds"],
        "version": version,
        "metrics": {k: v for k, v in best.items() if k not in ("y_pred", "y_proba")},
    }
    joblib.dump(bundle, f"{MODEL_DIR}/loan_model_{version}.joblib")
    joblib.dump(bundle, f"{MODEL_DIR}/loan_model_latest.joblib")  # stable pointer for the app

    with open(f"{MODEL_DIR}/metrics_{version}.json", "w") as f:
        json.dump(
            {"version": version, "best_model": best_name,
             "metrics": {k: v for k, v in best.items() if k not in ("y_pred", "y_proba")},
             "cv_roc_auc_mean": cv_scores.mean(), "cv_roc_auc_std": cv_scores.std()},
            f, indent=2,
        )

    print(f"\nSaved model bundle: models/loan_model_{version}.joblib "
          f"(and loan_model_latest.joblib)")


if __name__ == "__main__":
    main()
