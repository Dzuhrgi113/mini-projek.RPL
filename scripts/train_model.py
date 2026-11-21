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
import json
import os
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import (ALL_FEATURES, TARGET, build_training_frame,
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


def get_candidates() -> dict:
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=400, max_depth=8, min_samples_leaf=3,
            class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1),
    }
    try:
        from xgboost import XGBClassifier
        candidates["xgboost"] = XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1)
    except ImportError:
        candidates["gradient_boosting"] = GradientBoostingClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.08,
            subsample=0.9, random_state=RANDOM_STATE)
    return candidates


def main() -> None:
    df_raw = load_raw(str(ROOT / "data" / "heart_disease.csv"))
    df = build_training_frame(df_raw)
    run_eda(df, df_raw)

    X, y = df[ALL_FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"recall": "recall", "roc_auc": "roc_auc", "f1": "f1"}
    results = {}
    for name, clf in get_candidates().items():
        pipe = Pipeline([("prep", make_preprocessor()), ("clf", clf)])
        cvres = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=-1)
        results[name] = {
            "cv_recall": cvres["test_recall"].mean(),
            "cv_roc_auc": cvres["test_roc_auc"].mean(),
            "cv_f1": cvres["test_f1"].mean(),
        }

    # Pemilihan: skor gabungan = 0.6*Recall + 0.4*ROC-AUC (prioritas False Negative)
    for name, r in results.items():
        r["selection_score"] = 0.6 * r["cv_recall"] + 0.4 * r["cv_roc_auc"]
    best_name = max(results, key=lambda k: results[k]["selection_score"])
    print("Hasil CV 5-Fold:")
    print(pd.DataFrame(results).T.round(4))
    print(f"\nModel terpilih: {best_name}")

    # Fit ulang model terpilih pada train, evaluasi pada hold-out test
    best_pipe = Pipeline([("prep", make_preprocessor()), ("clf", get_candidates()[best_name])])
    best_pipe.fit(X_tr, y_tr)

    y_prob = best_pipe.predict_proba(X_te)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    report = classification_report(y_te, y_pred, output_dict=True)
    tn, fp, fn, tp = confusion_matrix(y_te, y_pred).ravel()

    # Analisis ambang: cari threshold yang recall >= 0.90 dengan presisi terbaik
    fpr, tpr, thr = roc_curve(y_te, y_prob)
    mask = tpr >= 0.90
    rec_threshold = float(thr[mask].max()) if mask.any() else 0.5

    metrics = {
        "best_model": best_name,
        "cv_results": {k: {m: round(v, 4) for m, v in r.items()} for k, r in results.items()},
        "test": {
            "recall": round(report["1"]["recall"], 4),
            "precision": round(report["1"]["precision"], 4),
            "f1": round(report["1"]["f1-score"], 4),
            "roc_auc": round(roc_auc_score(y_te, y_prob), 4),
            "accuracy": round(report["accuracy"], 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
        "recommended_threshold": round(rec_threshold, 3),
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # Feature importance (RF / boosted: impurity-based)
    clf = best_pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        feat_names = best_pipe.named_steps["prep"].get_feature_names_out()
        imp = dict(sorted(zip(feat_names, clf.feature_importances_.round(4)),
                          key=lambda kv: -kv[1])[:15])
        with open(MODELS_DIR / "feature_importance.json", "w", encoding="utf-8") as f:
            json.dump(imp, f, indent=2, ensure_ascii=False)

        fig, ax = plt.subplots(figsize=(8, 6))
        names, vals = list(imp.keys())[::-1], list(imp.values())[::-1]
        ax.barh(names, vals, color="#1f77b4")
        ax.set_title(f"Top-15 Feature Importance ({best_name})")
        fig.tight_layout(); fig.savefig(OUT / "model_feature_importance.png"); plt.close(fig)

    # Grafik evaluasi hold-out
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_te, y_pred, ax=axes[0], cmap="Blues")
    axes[0].set_title(f"Confusion Matrix @0.5 ({best_name})")
    fpr, tpr, _ = roc_curve(y_te, y_prob)
    axes[1].plot(fpr, tpr, label=f"ROC-AUC={roc_auc_score(y_te, y_prob):.3f}")
    axes[1].plot([0, 1], [0, 1], "k--"); axes[1].legend(); axes[1].set_title("Kurva ROC")
    fig.tight_layout(); fig.savefig(OUT / "model_evaluation.png"); plt.close(fig)

    # Simpan artefak
    joblib.dump(best_pipe, MODELS_DIR / "best_model.pkl")
    print(f"\nEvaluasi hold-out: {json.dumps(metrics['test'], indent=2)}")
    print(f"Threshold disarankan (recall>=0.90): {rec_threshold:.3f}")
    print(f"Artefak tersimpan di {MODELS_DIR / 'best_model.pkl'}")


if __name__ == "__main__":
    main()
