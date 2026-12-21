
from pathlib import Path

import mlflow
import pandas as pd

from src.models.train import (
    load_data,
    prepare_features,
)

from src.models.advanced.models import (
    get_model_candidates,
)

from src.models.advanced.cross_validation import (
    evaluate_time_series_cv,
)


ROOT_DIR = Path(__file__).resolve().parents[3]

REPORT_DIR = (
    ROOT_DIR
    / "reports"
    / "advanced_model_comparison"
)

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT_NAME = "olist-advanced-modeling"


def load_training_features():
    """
    Load only the existing training dataset.

    Verify chronological ordering before removing
    the timestamp from model features.
    """

    train_df, _ = load_data()

    timestamps = pd.to_datetime(
        train_df["order_purchase_timestamp"],
        errors="coerce",
    )

    if timestamps.isna().any():
        raise ValueError(
            "Invalid purchase timestamps in training data."
        )

    if not timestamps.is_monotonic_increasing:
        raise ValueError(
            "Training data is not chronologically sorted."
        )

    (
        X_train,
        _,
        y_train,
        _,
        categorical_features,
        numerical_features,
    ) = prepare_features(
        train_df,
        train_df,
    )

    return (
        X_train,
        y_train,
        categorical_features,
        numerical_features,
    )


def log_model_parameters(estimator):
    """Log the estimator's top-level hyperparameters."""

    parameters = estimator.get_params(deep=False)

    for name, value in parameters.items():
        mlflow.log_param(
            name,
            str(value),
        )


def log_cv_results(result):
    """Log summary and individual fold metrics."""

    summary = result["summary"]
    folds = result["fold_results"]

    # Aggregate metrics.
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

    # Individual fold metrics.
    for _, fold in folds.iterrows():

        fold_number = int(fold["fold"])

        mlflow.log_metrics({
            f"fold_{fold_number}_pr_auc": float(
                fold["pr_auc"]
            ),
            f"fold_{fold_number}_roc_auc": float(
                fold["roc_auc"]
            ),
            f"fold_{fold_number}_precision": float(
                fold["precision"]
            ),
            f"fold_{fold_number}_recall": float(
                fold["recall"]
            ),
            f"fold_{fold_number}_f1": float(
                fold["f1"]
            ),
        })

    # Store complete results as a run artifact.
    artifact_data = {
        "summary": summary,
        "fold_results": folds.to_dict(orient="records"),
    }

    mlflow.log_dict(
        artifact_data,
        "cv_results.json",
    )


def run_all_experiments(n_splits=5):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Explicitly use the existing tracking database.
    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    # Separate advanced experiments from the original pipeline.
    mlflow.set_experiment(
        MLFLOW_EXPERIMENT_NAME
    )

    print("Loading training data...")

    (
        X_train,
        y_train,
        categorical_features,
        numerical_features,
    ) = load_training_features()

    print(f"Training samples: {len(X_train):,}")
    print(f"Features: {len(X_train.columns)}")
    print(f"Delayed rate: {y_train.mean():.4f}")

    models = get_model_candidates()

    summaries = []
    all_fold_results = []

    for model_name, estimator in models.items():

        print("\n" + "=" * 60)
        print(f"Running experiment: {model_name}")
        print("=" * 60)

        # Each algorithm gets its own MLflow run.
        with mlflow.start_run(
            run_name=f"cv_{model_name}"
        ):

            mlflow.set_tags({
                "experiment_type": "advanced_cross_validation",
                "model_name": model_name,
                "dataset_split": "train_only",
                "cv_strategy": "TimeSeriesSplit",
                "preprocessing": "fold_specific_pipeline",
                "threshold": "0.5",
                "model_registration": "disabled",
            })

            mlflow.log_params({
                "n_splits": n_splits,
                "training_samples": len(X_train),
                "feature_count": len(X_train.columns),
                "positive_class_rate": float(
                    y_train.mean()
                ),
                "categorical_feature_count": len(
                    categorical_features
                ),
                "numerical_feature_count": len(
                    numerical_features
                ),
                "random_state": 42,
            })

            log_model_parameters(estimator)

            result = evaluate_time_series_cv(
                model_name=model_name,
                estimator=estimator,
                X=X_train,
                y=y_train,
                categorical_features=categorical_features,
                numerical_features=numerical_features,
                n_splits=n_splits,
            )

            # Log summary, fold metrics and JSON artifact.
            log_cv_results(result)

            summaries.append(result["summary"])

            all_fold_results.append(
                result["fold_results"]
            )

            print(
                f"\nMLflow run completed: {model_name}"
            )

        # Preserve the existing incremental CSV reporting.
        summary_df = pd.DataFrame(summaries)

        folds_df = pd.concat(
            all_fold_results,
            ignore_index=True,
        )

        summary_df = summary_df.sort_values(
            "mean_pr_auc",
            ascending=False,
        )

        summary_df.to_csv(
            REPORT_DIR / "cv_summary.csv",
            index=False,
        )

        folds_df.to_csv(
            REPORT_DIR / "cv_fold_results.csv",
            index=False,
        )

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    print(
        summary_df.to_string(index=False)
    )

    print("\nReports saved to:")
    print(REPORT_DIR)

    print("\nMLflow experiment:")
    print(MLFLOW_EXPERIMENT_NAME)

    return summary_df


if __name__ == "__main__":
    run_all_experiments()
