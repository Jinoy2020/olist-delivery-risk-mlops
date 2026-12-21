
from pathlib import Path
import json

import mlflow
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from src.models.train import prepare_features
from src.models.advanced.ensembles import (
    get_tuned_base_models,
    build_pipeline,
    fit_pipeline,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT_DIR / "data" / "processed"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

REPORT_DIR = (
    ROOT_DIR
    / "reports"
    / "advanced_modeling_final"
)

REPORT_PATH = REPORT_DIR / "final_test_evaluation.json"
PREDICTIONS_PATH = REPORT_DIR / "final_test_predictions.csv"

TARGET = "is_delayed"
THRESHOLD = 0.65


# --------------------------------------------------
# Load data
# --------------------------------------------------

def load_train_test_data():

    print("Loading training dataset...")
    train_df = pd.read_csv(TRAIN_PATH)

    print("Loading untouched test dataset...")
    test_df = pd.read_csv(TEST_PATH)

    for name, df in [
        ("training", train_df),
        ("test", test_df),
    ]:

        if df.empty:
            raise ValueError(f"{name} dataset is empty.")

        if TARGET not in df.columns:
            raise ValueError(
                f"{TARGET} missing from {name} dataset."
            )

        if df[TARGET].isna().any():
            raise ValueError(
                f"Missing target values in {name} dataset."
            )

        if not set(df[TARGET].unique()).issubset({0, 1}):
            raise ValueError(
                f"Unexpected target values in {name} dataset."
            )

    # Verify chronological separation.
    train_dates = pd.to_datetime(
        train_df["order_purchase_timestamp"]
    )

    test_dates = pd.to_datetime(
        test_df["order_purchase_timestamp"]
    )

    if train_dates.max() > test_dates.min():
        raise ValueError(
            "Training and test periods overlap."
        )

    (
        X_train,
        X_test,
        y_train,
        y_test,
        categorical_features,
        numerical_features,
    ) = prepare_features(
        train_df,
        test_df,
    )

    y_train = y_train.astype(int)
    y_test = y_test.astype(int)

    if y_train.nunique() != 2:
        raise ValueError(
            "Training data must contain both classes."
        )

    if y_test.nunique() != 2:
        raise ValueError(
            "Test data must contain both classes."
        )

    return (
        train_df,
        test_df,
        X_train,
        X_test,
        y_train,
        y_test,
        categorical_features,
        numerical_features,
    )


# --------------------------------------------------
# Final evaluation
# --------------------------------------------------

def evaluate():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        train_df,
        test_df,
        X_train,
        X_test,
        y_train,
        y_test,
        categorical_features,
        numerical_features,
    ) = load_train_test_data()

    print("\n========== DATASET INFORMATION ==========")

    print("Training samples:", len(X_train))
    print("Test samples:", len(X_test))
    print(f"Training delayed rate: {y_train.mean():.4f}")
    print(f"Test delayed rate: {y_test.mean():.4f}")
    print("Number of features:", X_train.shape[1])

    # --------------------------------------------------
    # Fit selected model using training data only
    # --------------------------------------------------

    print("\nPreparing selected Logistic Regression model...")

    candidates = get_tuned_base_models()

    estimator = candidates["logistic_regression"]

    estimator.set_params(
        C=0.1,
        solver="lbfgs",
        class_weight="balanced",
    )

    pipeline = build_pipeline(
        estimator,
        categorical_features,
        numerical_features,
    )

    print("Training model using train.csv only...")

    pipeline = fit_pipeline(
        pipeline,
        X_train,
        y_train,
    )

    # --------------------------------------------------
    # Evaluate untouched test dataset
    # --------------------------------------------------

    print("\nGenerating test predictions...")

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["On Time", "Delayed"],
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "evaluation_type": "final_held_out_test",
        "model_name": "logistic_regression",
        "model_configuration": {
            "C": 0.1,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": 42,
        },
        "training_strategy": "train_only",
        "threshold": THRESHOLD,
        "training_samples": len(y_train),
        "test_samples": len(y_test),
        "training_delayed_rate": float(y_train.mean()),
        "test_delayed_rate": float(y_test.mean()),
        "actual_delayed": int(y_test.sum()),
        "actual_on_time": int((y_test == 0).sum()),
        "pr_auc": float(
            average_precision_score(
                y_test,
                probabilities,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_test,
                probabilities,
            )
        ),
        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
    }

    # --------------------------------------------------
    # Save separate reports
    # --------------------------------------------------

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
        )

    predictions_df = pd.DataFrame({
        "actual": y_test.to_numpy(),
        "predicted_probability": probabilities,
        "predicted_class": predictions,
    })

    if "order_id" in test_df.columns:
        predictions_df.insert(
            0,
            "order_id",
            test_df["order_id"].to_numpy(),
        )

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    # --------------------------------------------------
    # MLflow tracking
    # --------------------------------------------------

    mlflow.set_tracking_uri(
        "sqlite:///mlflow.db"
    )

    mlflow.set_experiment(
        "olist-advanced-modeling"
    )

    with mlflow.start_run(
        run_name="final_test_logistic_regression"
    ):

        mlflow.set_tags({
            "experiment_type": "final_test_evaluation",
            "model_method": "logistic_regression",
            "training_data": "train_only",
            "evaluation_data": "test",
            "threshold_source": "previous_validation_analysis",
            "model_registration": "disabled",
            "test_used_for_tuning": "false",
        })

        mlflow.log_params({
            "C": 0.1,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "threshold": THRESHOLD,
            "training_samples": len(y_train),
            "test_samples": len(y_test),
            "number_of_features": X_train.shape[1],
        })

        mlflow.log_metrics({
            "test_pr_auc": metrics["pr_auc"],
            "test_roc_auc": metrics["roc_auc"],
            "test_precision": metrics["precision"],
            "test_recall": metrics["recall"],
            "test_f1": metrics["f1"],
        })

        mlflow.log_artifact(
            str(REPORT_PATH)
        )

        mlflow.log_artifact(
            str(PREDICTIONS_PATH)
        )

        print("\nFinal test evaluation logged to MLflow.")

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL HELD-OUT TEST EVALUATION")
    print("=" * 60)

    for key, value in metrics.items():

        if key not in [
            "classification_report",
            "model_configuration",
        ]:

            print(f"{key}: {value}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["On Time", "Delayed"],
            zero_division=0,
        )
    )

    print("\nReports saved:")
    print(REPORT_PATH)
    print(PREDICTIONS_PATH)

    return metrics


if __name__ == "__main__":
    evaluate()
