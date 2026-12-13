"""Train, tune, evaluate, and persist customer churn classifiers."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_prediction.features import split_features_target


def build_preprocessor(features):
    numeric = features.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in features.columns if c not in numeric]
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("numeric", numeric_pipe, numeric), ("categorical", categorical_pipe, categorical)])


def train(data_path, output_dir="artifacts", random_state=42):
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. See data/README.md.")
    raw = pd.read_csv(path)
    X, y = split_features_target(raw)
    if y.nunique() != 2:
        raise ValueError("The target must contain both churn classes (Yes and No).")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y)
    preprocessor = build_preprocessor(X_train)
    candidates = [
        ("logistic_regression", LogisticRegression(max_iter=2000, class_weight="balanced"),
         {"classifier__C": [0.1, 1.0, 10.0], "classifier__solver": ["liblinear"]}),
        ("random_forest", RandomForestClassifier(random_state=random_state, class_weight="balanced", n_jobs=-1),
         {"classifier__n_estimators": [200, 400], "classifier__max_depth": [None, 12], "classifier__min_samples_leaf": [1, 3]})
    ]
    searches, best_search, best_name = {}, None, None
    for name, estimator, grid in candidates:
        pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])
        search = GridSearchCV(pipeline, grid, scoring="roc_auc", cv=5, n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        searches[name] = {"best_cv_roc_auc": float(search.best_score_), "best_params": search.best_params_}
        if best_search is None or search.best_score_ > best_search.best_score_:
            best_search, best_name = search, name
    model = best_search.best_estimator_
    pred, prob = model.predict(X_test), model.predict_proba(X_test)[:, 1]
    metrics = {
        "selected_model": best_name, "model_comparison": searches,
        "test_metrics": {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, prob)),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0)
        },
        "training_rows": int(len(X_train)), "test_rows": int(len(X_test)), "random_state": random_state
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_columns": X.columns.tolist(), "model_name": best_name}, out / "churn_model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved model to {out / 'churn_model.joblib'}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train the customer churn model.")
    parser.add_argument("--data", default="data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    train(args.data, args.output_dir, args.random_state)


if __name__ == "__main__":
    main()
