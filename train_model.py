#!/usr/bin/env python3
"""
train_model.py — Task 3: train and compare classifiers.

Reads data/clean_data.csv, trains three models (logistic regression, random
forest, gradient boosting — more than the required minimum of two), compares
them with macro-averaged metrics (the classes are imbalanced: the smallest
types have single-digit counts), and saves every artifact the dashboard
needs:
  - model.pkl, scaler.pkl, label_encoder.pkl
  - model_metrics.json (results, confusion matrix, feature importance)

Usage: python train_model.py
"""
import json

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

RANDOM_STATE = 42
CLEAN_PATH = "data/clean_data.csv"
TARGET = "primary_type"


def main():
    df = pd.read_csv(CLEAN_PATH)

    # every remaining column except the target and 'id' is a feature
    # (numeric stats, total_stats, is_legendary, number_of_types, and the
    # one-hot color / generation dummy columns produced by eda.py).
    # 'id' is excluded: it is an arbitrary row identifier, not a real
    # predictive feature, and keeping it would make live prediction on a
    # new/imaginary Pokémon meaningless (there is no "correct" id to enter).
    features = [c for c in df.columns if c not in (TARGET, "id")]

    X = df[features]
    y = df[TARGET]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # stratify: rare classes must be represented in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=RANDOM_STATE,
        stratify=y_encoded
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced"
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500, max_depth=12, class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05, random_state=RANDOM_STATE
        ),
    }

    results = {}
    best_name, best_model, best_preds, best_f1 = None, None, None, -1.0

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, preds)
        # macro averages: every class counts the same, so the score is not
        # dominated by the biggest types (water, normal...)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, preds, average="macro", zero_division=0
        )
        results[name] = {
            "accuracy": acc, "precision_macro": prec,
            "recall_macro": rec, "f1_macro": f1,
        }
        print(f"{name:25s} acc={acc:.3f}  f1_macro={f1:.3f}")
        if f1 > best_f1:
            best_name, best_model, best_preds, best_f1 = name, model, preds, f1

    # explicit labels=: one row/column per class even if a rare class
    # happens to be absent from the test split
    cm = confusion_matrix(y_test, best_preds, labels=range(len(le.classes_)))

    if hasattr(best_model, "feature_importances_"):
        importances = dict(zip(features, best_model.feature_importances_.tolist()))
    else:
        importances = dict(zip(features, abs(best_model.coef_).mean(axis=0).tolist()))

    joblib.dump(best_model, "model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(le, "label_encoder.pkl")

    with open("model_metrics.json", "w") as f:
        json.dump({
            "all_model_results": results,
            "best_model": best_name,
            "confusion_matrix": cm.tolist(),
            "class_labels": le.classes_.tolist(),
            "feature_importance": importances,
            "features": features,
        }, f, indent=2)

    print(f"\nBest model: {best_name} (f1_macro={best_f1:.3f})")
    print("Artifacts saved: model.pkl, scaler.pkl, label_encoder.pkl, "
          "model_metrics.json")


if __name__ == "__main__":
    main()
