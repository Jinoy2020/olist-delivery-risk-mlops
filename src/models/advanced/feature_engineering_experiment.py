
from pathlib import Path
from datetime import datetime, timezone
import json
import time

import mlflow
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.pipeline import Pipeline

from src.models.train import (
    load_data,
    prepare_features,
    build_preprocessor,
)

from src.models.advanced.models import get_model_candidates
from src.models.advanced.cross_validation import DenseTransformer


ROOT_DIR = Path(__file__).resolve().parents[3]

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT_NAME = "olist-advanced-modeling"


def add_engineered_features(X):
    """
    Add deterministic features derived only from
    information already present in the input dataset.

    Original columns are preserved.
    """

    X = X.copy()

    # Cyclical time features.
    cyclical_features = {
        "purchase_month": 12,
        "purchase_day_of_week": 7,
        "purchase_hour": 24,
    }

    for column, period in cyclical_features.items():

        values = X[column].astype(float)

        X[f"{column}_sin"] = np.sin(
            2 * np.pi * values / period
        )

        X[f"{column}_cos"] = np.cos(
            2 * np.pi * values / period
        )

    # Log transformations for right-skewed variables.
    log_features = [
        "estimated_lead_days",
        "item_count",
        "total_price",
        "total_freight_value",
    ]

    for column in log_features:

        values = X[column].astype(float)

        if (values < 0).any():
            raise ValueError(
                f"Negative values found in {column}; "
                "cannot safely apply log1p."
            )

        X[f"{column}_log1p"] = np.log1p(values)

    # Freight as a proportion of combined order and freight value.
    denominator = (
        X["total_price"] + X["total_freight_value"]
    )

    X["freight_share"] = np.divide(
        X["total_freight_value"],
        denominator,
        out=np.zeros(len(X), dtype=float),
        where=denominator.to_numpy() != 0,
    )

    if X.isna().any().any():
        raise ValueError(
            "Engineered feature dataset contains missing values."
        )

    return X


def build_experiment_pipeline(
    estimator,
    categorical_features,
    numerical_features,
):

    steps = [
        (
            "preprocessor",
            build_preprocessor(
                categorical_features,
                numerical_features,
            ),
        )
    ]

    if isinstance(
        estimator,
        HistGradientBoostingClassifier,
    ):
        steps.append(
            ("to_dense", DenseTransformer())
        )

    steps.append(
        ("classifier", estimator)
    )

    return Pipeline(steps)


def fit_experiment_pipeline(
    pipeline,
    X_train,
    y_train,
):

    classifier = pipeline.named_steps["classifier"]

    fit_params = {}

    # XGBoost imbalance handling.
    if "scale_pos_weight" in classifier.get_params():

        positives = int((y_train == 1).sum())
        negatives = int((y_train == 0).sum())

        if positives == 0:
            raise ValueError(
                "Training data contains no positive samples."
            )

        classifier.set_params(
            scale_pos_weight=negatives / positives
        )

    # Balanced sample weights for boosting models.
    if isinstance(
        classifier,
        (
            GradientBoostingClassifier,
            HistGradientBoostingClassifier,
        ),
    ):

        counts = y_train.value_counts()

        sample_weights = y_train.map({
            0: len(y_train) / (2 * counts[0]),
            1: len(y_train) / (2 * counts[1]),
        })

        fit_params[
            "classifier__sample_weight"
        ] = sample_weights.to_numpy()

    pipeline.fit(
        X_train,
        y_train,
        **fit_params,
    )

    return pipeline


def evaluate_model(
    model_name,
    feature_set,
    estimator,
    X_train,
    X_validation,
    y_train,
    y_validation,
    categorical_features,
    numerical_features,
):

    pipeline = build_experiment_pipeline(
        estimator,
        categorical_features,
        numerical_features,
    )

    started = time.perf_counter()

    with mlflow.start_run(
        run_name=f"feature_engineering_{feature_set}_{model_name}"
    ):

        mlflow.set_tags({
            "experiment_type": "feature_engineering_comparison",
            "feature_set": feature_set,
            "model": model_name,
        })

        mlflow.log_param("feature_set", feature_set)
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("train_samples", len(X_train))
        mlflow.log_param(
            "validation_samples",
            len(X_validation),
        )
        mlflow.log_param(
            "feature_count",
            len(X_train.columns),
        )

        for name, value in estimator.get_params(
            deep=False
        ).items():

            mlflow.log_param(
                f"model_{name}",
                str(value),
            )

        pipeline = fit_experiment_pipeline(
            pipeline,
            X_train,
            y_train,
        )

        probabilities = pipeline.predict_proba(
            X_validation
        )[:, 1]

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        duration = time.perf_counter() - started

        metrics = {
            "pr_auc": float(
                average_precision_score(
                    y_validation,
                    probabilities,
                )
            ),
            "roc_auc": float(
                roc_auc_score(
                    y_validation,
                    probabilities,
                )
            ),
            "precision": float(
                precision_score(
                    y_validation,
                    predictions,
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    y_validation,
                    predictions,
                    zero_division=0,
                )
            ),
            "f1": float(
                f1_score(
                    y_validation,
                    predictions,
                    zero_division=0,
                )
            ),
            "duration_seconds": float(duration),
        }

        mlflow.log_metrics(metrics)

        mlflow.log_dict(
            {
                "model": model_name,
                "feature_set": feature_set,
                "metrics": metrics,
                "feature_names": list(X_train.columns),
            },
            "validation_results.json",
        )

    return {
        "model": model_name,
        "feature_set": feature_set,
        "feature_count": len(X_train.columns),
        **metrics,
    }


def run_feature_engineering_experiment():

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    mlflow.set_experiment(
        MLFLOW_EXPERIMENT_NAME
    )

    print("Loading existing train and validation data...")

    train_df, validation_df = load_data()

    # Verify chronological separation.
    train_dates = pd.to_datetime(
        train_df["order_purchase_timestamp"]
    )

    validation_dates = pd.to_datetime(
        validation_df["order_purchase_timestamp"]
    )

    if train_dates.max() > validation_dates.min():
        raise ValueError(
            "Training and validation periods overlap."
        )

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        categorical_features,
        numerical_features,
    ) = prepare_features(
        train_df,
        validation_df,
    )

    print(f"Training rows: {len(X_train):,}")
    print(f"Validation rows: {len(X_validation):,}")
    print(f"Baseline feature count: {len(X_train.columns)}")

    # Generate a separate engineered feature set.
    X_train_engineered = add_engineered_features(
        X_train
    )

    X_validation_engineered = add_engineered_features(
        X_validation
    )

    engineered_features = (
        list(X_train_engineered.columns)
    )

    if list(X_validation_engineered.columns) != engineered_features:
        raise ValueError(
            "Training and validation engineered columns differ."
        )

    engineered_numerical_features = (
        numerical_features
        + [
            column
            for column in engineered_features
            if column not in numerical_features
            and column not in categorical_features
        ]
    )

    # Verify both datasets contain identical feature columns.
    if list(X_train.columns) != list(X_validation.columns):
        raise ValueError(
            "Baseline training and validation columns differ."
        )

    models = get_model_candidates()

    results = []

    feature_sets = [
        (
            "baseline",
            X_train,
            X_validation,
            numerical_features,
        ),
        (
            "engineered",
            X_train_engineered,
            X_validation_engineered,
            engineered_numerical_features,
        ),
    ]

    total_runs = len(models) * len(feature_sets)

    print(f"\nModels: {len(models)}")
    print(f"Feature sets: {len(feature_sets)}")
    print(f"Expected MLflow training runs: {total_runs}")

    for feature_set, X_tr, X_val, num_features in feature_sets:

        print(f"\n========== {feature_set.upper()} ==========")

        for model_name, estimator in models.items():

            print(f"\nTraining: {model_name}")

            result = evaluate_model(
                model_name=model_name,
                feature_set=feature_set,
                estimator=estimator,
                X_train=X_tr,
                X_validation=X_val,
                y_train=y_train,
                y_validation=y_validation,
                categorical_features=categorical_features,
                numerical_features=num_features,
            )

            results.append(result)

            print(
                f"PR-AUC: {result['pr_auc']:.6f} | "
                f"ROC-AUC: {result['roc_auc']:.6f} | "
                f"F1: {result['f1']:.6f}"
            )

    comparison = pd.DataFrame(results)

    baseline = comparison[
        comparison["feature_set"] == "baseline"
    ].set_index("model")

    engineered = comparison[
        comparison["feature_set"] == "engineered"
    ].set_index("model")

    comparison["pr_auc_change"] = comparison.apply(
        lambda row: (
            engineered.loc[row["model"], "pr_auc"]
            - baseline.loc[row["model"], "pr_auc"]
        ),
        axis=1,
    )

    comparison["roc_auc_change"] = comparison.apply(
        lambda row: (
            engineered.loc[row["model"], "roc_auc"]
            - baseline.loc[row["model"], "roc_auc"]
        ),
        axis=1,
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    report_dir = (
        ROOT_DIR
        / "reports"
        / f"feature_engineering_experiment_{timestamp}"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    comparison_path = (
        report_dir
        / "feature_engineering_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False,
    )

    summary_path = (
        report_dir
        / "feature_engineering_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            results,
            indent=4,
        ),
        encoding="utf-8",
    )

    # Track the comparison report in MLflow too.
    with mlflow.start_run(
        run_name="feature_engineering_comparison_summary"
    ):

        mlflow.set_tag(
            "experiment_type",
            "feature_engineering_comparison_summary",
        )

        mlflow.log_artifact(
            str(comparison_path)
        )

        mlflow.log_artifact(
            str(summary_path)
        )

        mlflow.log_param(
            "training_runs",
            total_runs,
        )

    print("\n========== FINAL COMPARISON ==========")

    print(
        comparison[
            [
                "model",
                "feature_set",
                "pr_auc",
                "roc_auc",
                "f1",
                "pr_auc_change",
                "roc_auc_change",
            ]
        ].to_string(index=False)
    )

    print(f"\nReports saved to: {report_dir}")
    print("All model training runs tracked in MLflow.")

    return comparison


if __name__ == "__main__":
    run_feature_engineering_experiment()
