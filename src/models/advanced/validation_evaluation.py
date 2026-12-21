
from pathlib import Path

import numpy as np
import pandas as pd
import mlflow

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
)
from sklearn.model_selection import TimeSeriesSplit

from src.models.train import (
    load_data,
    prepare_features,
)

from src.models.advanced.ensembles import (
    get_tuned_base_models,
    build_pipeline,
    fit_pipeline,
    VOTING_WEIGHTS,
)


ROOT_DIR = Path(__file__).resolve().parents[3]

REPORT_DIR = (
    ROOT_DIR
    / "reports"
    / "validation_evaluation"
)

INNER_SPLITS = 3

THRESHOLDS = [
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
]


def load_train_validation_data():

    train_df, validation_df = load_data()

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

    if y_train.nunique() != 2:
        raise ValueError(
            "Training data must contain both classes."
        )

    if y_validation.nunique() != 2:
        raise ValueError(
            "Validation data must contain both classes."
        )

    return (
        X_train,
        X_validation,
        y_train,
        y_validation,
        categorical_features,
        numerical_features,
    )


def generate_stacking_training_data(
    models,
    X_train,
    y_train,
    categorical_features,
    numerical_features,
):
    """
    Generate chronological out-of-fold predictions
    for training the stacking meta-model.
    """

    splitter = TimeSeriesSplit(
        n_splits=INNER_SPLITS
    )

    oof_features = []
    oof_targets = []

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(X_train),
        start=1,
    ):

        X_inner_train = X_train.iloc[train_idx]
        X_inner_val = X_train.iloc[val_idx]

        y_inner_train = y_train.iloc[train_idx]
        y_inner_val = y_train.iloc[val_idx]

        if (
            y_inner_train.nunique() != 2
            or y_inner_val.nunique() != 2
        ):
            raise ValueError(
                f"Stacking inner fold {fold} "
                "does not contain both classes."
            )

        fold_probabilities = []

        for estimator in models.values():

            pipeline = build_pipeline(
                estimator,
                categorical_features,
                numerical_features,
            )

            pipeline = fit_pipeline(
                pipeline,
                X_inner_train,
                y_inner_train,
            )

            fold_probabilities.append(
                pipeline.predict_proba(
                    X_inner_val
                )[:, 1]
            )

        oof_features.append(
            np.column_stack(fold_probabilities)
        )

        oof_targets.append(
            y_inner_val.to_numpy()
        )

    return (
        np.vstack(oof_features),
        np.concatenate(oof_targets),
    )


def calculate_metrics(
    y_true,
    probabilities,
    threshold,
):
    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
    }


def evaluate_thresholds(
    method,
    y_validation,
    probabilities,
):
    rows = []

    for threshold in THRESHOLDS:

        metrics = calculate_metrics(
            y_validation,
            probabilities,
            threshold,
        )

        rows.append({
            "method": method,
            "threshold": threshold,
            **metrics,
        })

    return rows


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading training and validation datasets...")

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        categorical_features,
        numerical_features,
    ) = load_train_validation_data()

    print(f"Training samples: {len(X_train):,}")
    print(f"Validation samples: {len(X_validation):,}")
    print(f"Training delayed rate: {y_train.mean():.4f}")
    print(
        "Validation delayed rate: "
        f"{y_validation.mean():.4f}"
    )

    models = get_tuned_base_models()

    validation_probabilities = {}

    # Fit individual models using training data only.
    print("\nFitting individual candidate models...")

    for name, estimator in models.items():

        print(f"Training {name}...")

        pipeline = build_pipeline(
            estimator,
            categorical_features,
            numerical_features,
        )

        pipeline = fit_pipeline(
            pipeline,
            X_train,
            y_train,
        )

        validation_probabilities[name] = (
            pipeline.predict_proba(
                X_validation
            )[:, 1]
        )

    # Combine individual model probabilities.
    probability_matrix = np.column_stack([
        validation_probabilities[name]
        for name in models
    ])

    validation_probabilities[
        "soft_voting_equal"
    ] = probability_matrix.mean(axis=1)

    validation_probabilities[
        "soft_voting_weighted"
    ] = np.average(
        probability_matrix,
        axis=1,
        weights=VOTING_WEIGHTS,
    )

    # Train stacking meta-model using chronological OOF
    # predictions from training data only.
    print("\nPreparing time-aware stacking...")

    meta_X, meta_y = generate_stacking_training_data(
        models,
        X_train,
        y_train,
        categorical_features,
        numerical_features,
    )

    meta_model = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42,
    )

    meta_model.fit(
        meta_X,
        meta_y,
    )

    validation_probabilities[
        "time_aware_stacking"
    ] = meta_model.predict_proba(
        probability_matrix
    )[:, 1]

    # Calculate primary comparison at threshold 0.5.
    summary_rows = []

    threshold_rows = []

    for method, probabilities in validation_probabilities.items():

        metrics = calculate_metrics(
            y_validation,
            probabilities,
            0.5,
        )

        summary_rows.append({
            "method": method,
            "threshold": 0.5,
            **metrics,
        })

        threshold_rows.extend(
            evaluate_thresholds(
                method,
                y_validation,
                probabilities,
            )
        )

    summary_df = pd.DataFrame(
        summary_rows
    ).sort_values(
        "pr_auc",
        ascending=False,
    )

    threshold_df = pd.DataFrame(
        threshold_rows
    )

    summary_df.to_csv(
        REPORT_DIR / "validation_summary.csv",
        index=False,
    )

    threshold_df.to_csv(
        REPORT_DIR / "validation_threshold_metrics.csv",
        index=False,
    )

    # Save raw validation probabilities for reproducibility.
    probability_df = pd.DataFrame(
        validation_probabilities
    )

    probability_df.insert(
        0,
        "actual",
        y_validation.to_numpy(),
    )

    probability_df.to_csv(
        REPORT_DIR / "validation_predictions.csv",
        index=False,
    )

    # --------------------------------------------------
    # MLflow tracking - one run per validation method
    # --------------------------------------------------

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("olist-advanced-modeling")

    summary_artifact = REPORT_DIR / "validation_summary.csv"
    threshold_artifact = (
        REPORT_DIR / "validation_threshold_metrics.csv"
    )
    predictions_artifact = (
        REPORT_DIR / "validation_predictions.csv"
    )

    for _, row in summary_df.iterrows():

        method = row["method"]

        with mlflow.start_run(
            run_name=f"validation_{method}"
        ):

            # Experiment identification
            mlflow.set_tags({
                "experiment_type": "validation_evaluation",
                "model_method": method,
                "training_data": "train_only",
                "evaluation_data": "validation",
                "validation_strategy": "chronological_holdout",
                "default_threshold": "0.5",
                "threshold_analysis": "0.10_to_0.90",
                "model_registration": "disabled",
                "test_data_used": "false",
            })

            # Dataset and model configuration
            mlflow.log_params({
                "training_samples": len(X_train),
                "validation_samples": len(X_validation),
                "training_positive_rate": float(y_train.mean()),
                "validation_positive_rate": float(
                    y_validation.mean()
                ),
                "base_models": (
                    "logistic_regression,xgboost,"
                    "gradient_boosting"
                ),
                "logistic_regression_C": 0.1,
                "xgboost_n_estimators": 200,
                "xgboost_max_depth": 3,
                "gradient_boosting_n_estimators": 200,
                "voting_weights": str(VOTING_WEIGHTS),
                "stacking_inner_splits": INNER_SPLITS,
            })

            # Metrics at the default threshold of 0.5
            mlflow.log_metrics({
                "validation_pr_auc": float(row["pr_auc"]),
                "validation_roc_auc": float(row["roc_auc"]),
                "validation_precision": float(row["precision"]),
                "validation_recall": float(row["recall"]),
                "validation_f1": float(row["f1"]),
            })

            # Best F1 within the tested threshold grid.
            # This is exploratory threshold analysis,
            # not an independent estimate of performance.
            method_thresholds = threshold_df[
                threshold_df["method"] == method
            ]

            best_row = method_thresholds.loc[
                method_thresholds["f1"].idxmax()
            ]

            mlflow.log_metrics({
                "best_grid_f1": float(best_row["f1"]),
                "best_grid_threshold": float(
                    best_row["threshold"]
                ),
                "best_grid_precision": float(
                    best_row["precision"]
                ),
                "best_grid_recall": float(
                    best_row["recall"]
                ),
            })

            # Save all existing evaluation reports
            mlflow.log_artifact(str(summary_artifact))
            mlflow.log_artifact(str(threshold_artifact))
            mlflow.log_artifact(str(predictions_artifact))

            print(f"MLflow logged: validation_{method}")


    print("\n" + "=" * 65)
    print("VALIDATION MODEL COMPARISON")
    print("=" * 65)

    print(
        summary_df.to_string(index=False)
    )

    print("\nThreshold metrics saved for all candidates.")

    print("\nReports saved to:")
    print(REPORT_DIR)

    return summary_df


if __name__ == "__main__":
    main()
