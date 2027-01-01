# -*- coding: utf-8 -*-
"""
Tahap Data Preparation -> Modeling -> Evaluation (CRISP-DM).

Menghasilkan:
- output/*.png          : grafik EDA & evaluasi
- models/best_model.pkl : pipeline terbaik (preprocessor + classifier)
- models/metrics.json   : ringkasan metrik untuk ditampilkan di app
- models/feature_importance.json

Perbandingan model: Logistic Regression vs Random Forest vs (XGBoost jika
terpasang; fallback ke GradientBoosting scikit-learn). Kriteria pemilihan
sesuai Business Understanding: prioritaskan RECALL (tekan False Negative)
dengan dukungan ROC-AUC.
"""
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn import __version__ as sklearn_version
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, make_scorer, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import (ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES,
                           TARGET, build_training_frame, drop_clinical_duplicates,
                           load_raw, make_preprocessor)

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
MODELS_DIR = ROOT / "models"
os.makedirs(OUT, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def run_eda(df_clean: pd.DataFrame, df_raw: pd.DataFrame) -> None:
    """Grafik EDA dasar disimpan ke output/eda_*.png."""
    fig, ax = plt.subplots(figsize=(8, 5))
    df_clean.groupby(TARGET)["age"].plot(kind="hist", ax=ax, alpha=0.6, legend=True)
    ax.set_title("Distribusi Usia per Target")
    fig.tight_layout(); fig.savefig(OUT / "eda_age_by_target.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    df_clean[TARGET].value_counts().plot(kind="bar", ax=ax, color=["#2ca02c", "#d62728"])
    ax.set_xticklabels(["Sehat (0)", "Sakit (1)"], rotation=0)
    ax.set_title("Kelas Target (setelah binerisasi num>0)")
    fig.tight_layout(); fig.savefig(OUT / "eda_target_balance.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    corr = df_clean.corr(numeric_only=True)[TARGET].drop(TARGET).sort_values()
    corr.plot(kind="barh", ax=ax, color=np.where(corr > 0, "#d62728", "#2ca02c"))
    ax.set_title("Korelasi Fitur numerik dengan Target")
    fig.tight_layout(); fig.savefig(OUT / "eda_correlation.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, col in zip(axes, ["thalach", "chol"]):
        df_clean.boxplot(column=col, by=TARGET, ax=a)
        a.set_title(f"{col} vs Target")
    fig.suptitle(""); fig.tight_layout(); fig.savefig(OUT / "eda_boxplots.png"); plt.close(fig)


def _write_json(path: Path, payload: dict) -> None:
    """Write JSON atomically so readers never observe a partial artifact."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    os.replace(temporary, path)


def _selection_score(y_true, y_prob) -> float:
    """Prioritize recall while retaining discriminative performance."""
    y_pred = (y_prob >= 0.5).astype(int)
    return 0.6 * recall_score(y_true, y_pred) + 0.4 * roc_auc_score(y_true, y_prob)


def _metric_bundle(y_true, y_prob, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _choose_threshold(y_true, y_prob, min_recall: float = 0.90) -> float:
    """Choose a threshold from training OOF scores, never from the hold-out test."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    candidates = []
    for threshold, prec, rec in zip(thresholds, precision[:-1], recall[:-1]):
        if rec < min_recall:
            continue
        y_pred = (y_prob >= threshold).astype(int)
        candidates.append((
            float(prec),
            float(f1_score(y_true, y_pred, zero_division=0)),
            -abs(float(threshold) - 0.5),
            float(threshold),
        ))
    return max(candidates)[3] if candidates else 0.5


def get_search_spaces() -> dict:
    candidates = {
        "logistic_regression": (
            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE),
            {"clf__C": [0.1, 0.3, 1.0, 3.0]},
        ),
        "random_forest": (
            RandomForestClassifier(
                n_estimators=400, class_weight="balanced_subsample",
                random_state=RANDOM_STATE, n_jobs=1),
            {
                "clf__n_estimators": [300, 500],
                "clf__max_depth": [6, 8, 10],
                "clf__min_samples_leaf": [2, 3, 5],
                "clf__max_features": ["sqrt", 0.7],
            },
        ),
    }
    try:
        from xgboost import XGBClassifier
        candidates["xgboost"] = (
            XGBClassifier(
                n_estimators=400, max_depth=4, learning_rate=0.08,
                subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
                random_state=RANDOM_STATE, n_jobs=1),
            {
                "clf__n_estimators": [300, 500],
                "clf__max_depth": [3, 4],
                "clf__learning_rate": [0.05, 0.10],
                "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.8, 1.0],
                "clf__reg_lambda": [1.0, 5.0],
            },
        )
    except ImportError:
        candidates["gradient_boosting"] = (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "clf__n_estimators": [200, 400],
                "clf__max_depth": [3, 4],
                "clf__learning_rate": [0.05, 0.10],
                "clf__subsample": [0.8, 1.0],
            },
        )
    return candidates


def _feature_importance(pipe: Pipeline) -> tuple[dict, str]:
    clf = pipe.named_steps["clf"]
    names = pipe.named_steps["prep"].get_feature_names_out()
    if hasattr(clf, "feature_importances_"):
        values = np.asarray(clf.feature_importances_, dtype=float)
        method = "impurity"
    elif hasattr(clf, "coef_"):
        values = np.abs(np.asarray(clf.coef_, dtype=float)[0])
        method = "absolute_logistic_coefficient"
    else:
        return {}, "unsupported"
    order = np.argsort(values)[::-1][:15]
    return {str(names[i]): round(float(values[i]), 6) for i in order}, method


def main() -> None:
    metrics_path = MODELS_DIR / "metrics.json"
    previous = {}
    if metrics_path.exists():
        try:
            with open(metrics_path, encoding="utf-8") as fh:
                previous = json.load(fh)
        except (OSError, ValueError):
            previous = {}

    dataset_path = ROOT / "data" / "heart_disease.csv"
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    df_raw = load_raw(str(dataset_path))
    rows_raw = int(len(df_raw))
    df_raw = drop_clinical_duplicates(df_raw)
    duplicates_removed = rows_raw - len(df_raw)
    df = build_training_frame(df_raw)
    run_eda(df, df_raw)

    X, y = df[ALL_FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    selection_scorer = make_scorer(_selection_score, response_method="predict_proba")
    scoring = {
        "selection_score": selection_scorer,
        "recall": "recall",
        "roc_auc": "roc_auc",
        "f1": "f1",
        "precision": "precision",
        "accuracy": "accuracy",
    }
    results = {}
    fitted = {}
    for name, (clf, param_grid) in get_search_spaces().items():
        print(f"Tuning {name}...", flush=True)
        pipe = Pipeline([("prep", make_preprocessor()), ("clf", clf)])
        search = GridSearchCV(
            pipe, param_grid, scoring=scoring, refit="selection_score",
            cv=cv, n_jobs=-1, error_score="raise")
        search.fit(X_tr, y_tr)
        best_index = search.best_index_
        results[name] = {
            "selection_score": round(float(search.cv_results_["mean_test_selection_score"][best_index]), 4),
            "cv_recall": round(float(search.cv_results_["mean_test_recall"][best_index]), 4),
            "cv_roc_auc": round(float(search.cv_results_["mean_test_roc_auc"][best_index]), 4),
            "cv_f1": round(float(search.cv_results_["mean_test_f1"][best_index]), 4),
            "cv_precision": round(float(search.cv_results_["mean_test_precision"][best_index]), 4),
            "cv_accuracy": round(float(search.cv_results_["mean_test_accuracy"][best_index]), 4),
            "best_params": search.best_params_,
            "n_candidates": len(search.cv_results_["params"]),
        }
        fitted[name] = search.best_estimator_

    best_name = max(results, key=lambda k: results[k]["selection_score"])
    best_pipe = fitted[best_name]
    print("Hasil tuning CV 5-Fold:")
    print(pd.DataFrame(results).T.round(4).to_string())
    print(f"\nModel terpilih: {best_name}")

    oof_prob = cross_val_predict(
        best_pipe, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    rec_threshold = _choose_threshold(y_tr, oof_prob, min_recall=0.90)

    test_prob = best_pipe.predict_proba(X_te)[:, 1]
    test_default = _metric_bundle(y_te, test_prob, 0.5)
    test_recommended = _metric_bundle(y_te, test_prob, rec_threshold)
    oof_default = _metric_bundle(y_tr, oof_prob, 0.5)
    oof_recommended = _metric_bundle(y_tr, oof_prob, rec_threshold)
    importance, importance_method = _feature_importance(best_pipe)
    _write_json(MODELS_DIR / "feature_importance.json", importance)

    fig, ax = plt.subplots(figsize=(8, 6))
    names, vals = list(importance.keys())[::-1], list(importance.values())[::-1]
    ax.barh(names, vals, color="#1f77b4")
    ax.set_title(f"Top-15 Feature Importance ({best_name})")
    fig.tight_layout(); fig.savefig(OUT / "model_feature_importance.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_te, test_prob >= 0.5, ax=axes[0], cmap="Blues")
    axes[0].set_title(f"Confusion Matrix @0.5 ({best_name})")
    ConfusionMatrixDisplay.from_predictions(
        y_te, test_prob >= rec_threshold, ax=axes[1], cmap="Oranges")
    axes[1].set_title(f"Confusion Matrix @{rec_threshold:.3f}")
    fpr, tpr, _ = roc_curve(y_te, test_prob)
    axes[2].plot(fpr, tpr, label=f"ROC-AUC={roc_auc_score(y_te, test_prob):.3f}")
    axes[2].plot([0, 1], [0, 1], "k--")
    axes[2].legend(); axes[2].set_title("Kurva ROC")
    fig.tight_layout(); fig.savefig(OUT / "model_evaluation.png"); plt.close(fig)

    trained_at = datetime.now(timezone.utc).isoformat()
    run_id = hashlib.sha256(
        f"{dataset_hash}:{trained_at}:{best_name}".encode("utf-8")).hexdigest()[:12]
    best_pipe.training_metadata_ = {
        "model_version": run_id,
        "trained_at": trained_at,
        "dataset_sha256": dataset_hash,
        "input_features": ALL_FEATURES,
        "recommended_threshold": round(rec_threshold, 4),
    }
    model_path = MODELS_DIR / "best_model.pkl"
    temporary_model = model_path.with_suffix(".pkl.tmp")
    joblib.dump(best_pipe, temporary_model)
    os.replace(temporary_model, model_path)
    artifact_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()

    raw_for_audit = df_raw
    metrics = {
        "schema_version": 2,
        "model_version": run_id,
        "trained_at": trained_at,
        "artifact_sha256": artifact_hash,
        "dataset_sha256": dataset_hash,
        "best_model": best_name,
        "selection_policy": "0.6 * CV recall + 0.4 * CV ROC-AUC at threshold 0.5",
        "cv_results": results,
        "test": test_default,
        "test_at_recommended_threshold": test_recommended,
        "recommended_threshold": round(rec_threshold, 4),
        "threshold_selection": {
            "method": "training_out_of_fold_precision_recall",
            "minimum_recall": 0.90,
            "oof_at_0_5": oof_default,
            "oof_at_recommended_threshold": oof_recommended,
        },
        "feature_importance_method": importance_method,
        "feature_schema": {
            "input": ALL_FEATURES,
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "target": TARGET,
        },
        "data_audit": {
            "rows_raw": rows_raw,
            "duplicate_clinical_rows_removed": duplicates_removed,
            "rows_used": int(len(df)),
            "binary_class_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
            "missing_values": {k: int(v) for k, v in raw_for_audit.isna().sum().items() if v},
            "zero_chol_treated_as_missing": int((raw_for_audit["chol"] == 0).sum()),
            "dataset_counts": {str(k): int(v) for k, v in raw_for_audit["dataset"].value_counts().items()},
        },
        "model_params": best_pipe.named_steps["clf"].get_params(),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn_version,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "previous_run": {
            "best_model": previous.get("best_model"),
            "test": previous.get("test"),
            "recommended_threshold": previous.get("recommended_threshold"),
        } if previous else None,
    }
    _write_json(metrics_path, metrics)
    print(f"\nEvaluasi hold-out @0.5: {json.dumps(test_default, indent=2)}")
    print(f"Evaluasi hold-out @{rec_threshold:.3f}: {json.dumps(test_recommended, indent=2)}")
    print(f"Threshold OOF (recall>=0.90): {rec_threshold:.3f}")
    print(f"Artefak tersimpan di {model_path}")


if __name__ == "__main__":
    main()
