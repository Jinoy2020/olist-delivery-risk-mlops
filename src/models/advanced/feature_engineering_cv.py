
from pathlib import Path
from datetime import datetime, timezone

import json
import mlflow
import pandas as pd

from sklearn.base import clone

from src.models.train import load_data, prepare_features
from src.models.advanced.models import get_model_candidates
from src.models.advanced.cross_validation import evaluate_time_series_cv
from src.models.advanced.feature_engineering_experiment import (
    add_engineered_features,
)


ROOT_DIR = Path(__file__).resolve().parents[3]

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT_NAME = "olist-advanced-modeling"

N_SPLITS = 5


def run_feature_engineering_cv():

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    print("Loading training data...")

    train_df, _ = load_data()

    (
        X_train,
        _,
        y_train,
        _,
        categorical_features,
        numerical_features,
    ) = prepare_features(train_df, train_df)

    # Build the second feature set without changing source data.
    X_engineered = add_engineered_features(X_train)

    engineered_numerical_features = (
        numerical_features
        + [
            column
            for column in X_engineered.columns
            if column not in numerical_features
            and column not in categorical_features
        ]
    )

    models = get_model_candidates()

    # Focus this confirmation experiment on Logistic Regression,
    # which was the only model to improve in validation.
    estimator = clone(models["logistic_regression"])

    estimator.set_params(
        C=0.1,
        solver="lbfgs",
    )

    feature_sets = [
        (
            "baseline",
            X_train,
            numerical_features,
        ),
        (
            "engineered",
            X_engineered,
            engineered_numerical_features,
        ),
    ]

    results = []

    print(f"Training rows: {len(X_train):,}")
    print(f"Time-series folds: {N_SPLITS}")

    for feature_set, X, numeric_columns in feature_sets:

        print(f"\n========== {feature_set.upper()} ==========")

        with mlflow.start_run(
            run_name=f"feature_engineering_cv_{feature_set}"
        ):

            mlflow.set_tags({
                "experiment_type": "feature_engineering_cross_validation",
                "feature_set": feature_set,
                "model": "logistic_regression",
            })

            mlflow.log_params({
                "model": "logistic_regression",
                "feature_set": feature_set,
                "n_splits": N_SPLITS,
                "feature_count": len(X.columns),
                "C": 0.1,
                "solver": "lbfgs",
                "cv_method": "TimeSeriesSplit",
            })

            result = evaluate_time_series_cv(
                model_name=f"logistic_regression_{feature_set}",
                estimator=clone(estimator),
                X=X,
                y=y_train,
                categorical_features=categorical_features,
                numerical_features=numeric_columns,
                n_splits=N_SPLITS,
            )

            summary = result["summary"]
            folds = result["fold_results"]

            mlflow.log_metrics({
                "mean_pr_auc": summary["mean_pr_auc"],
                "std_pr_auc": summary["std_pr_auc"],
                "mean_roc_auc": summary["mean_roc_auc"],
                "std_roc_auc": summary["std_roc_auc"],
                "mean_precision": summary["mean_precision"],
                "mean_recall": summary["mean_recall"],
                "mean_f1": summary["mean_f1"],
                "total_duration_seconds": summary[
                    "total_duration_seconds"
                ],
            })

            mlflow.log_dict(
                {
                    "summary": summary,
                    "fold_results": folds.to_dict(
                        orient="records"
                    ),
                },
                "cross_validation_results.json",
            )

            results.append({
                "feature_set": feature_set,
                "feature_count": len(X.columns),
                **summary,
            })

    comparison = pd.DataFrame(results)

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    report_dir = (
        ROOT_DIR
        / "reports"
        / f"feature_engineering_cv_{timestamp}"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    comparison_path = (
        report_dir / "cv_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False,
    )

    summary_path = (
        report_dir / "cv_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            results,
            indent=4,
        ),
        encoding="utf-8",
    )

    with mlflow.start_run(
        run_name="feature_engineering_cv_comparison"
    ):

        mlflow.set_tag(
            "experiment_type",
            "feature_engineering_cv_comparison",
        )

        mlflow.log_artifact(str(comparison_path))
        mlflow.log_artifact(str(summary_path))

    print("\n========== CV COMPARISON ==========")

    print(
        comparison[
            [
                "feature_set",
                "feature_count",
                "mean_pr_auc",
                "std_pr_auc",
                "mean_roc_auc",
                "mean_f1",
            ]
        ].to_string(index=False)
    )

    print(f"\nReports saved to: {report_dir}")
    print("Cross-validation runs tracked in MLflow.")

    return comparison


if __name__ == "__main__":
    run_feature_engineering_cv()
