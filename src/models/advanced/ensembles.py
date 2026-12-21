
from pathlib import Path
import time

import mlflow
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from src.models.train import build_preprocessor
from src.models.advanced.models import get_model_candidates
from src.models.advanced.experiment_runner import load_training_features


ROOT_DIR = Path(__file__).resolve().parents[3]

REPORT_DIR = (
    ROOT_DIR
    / "reports"
    / "advanced_ensembles"
)

N_OUTER_SPLITS = 5
N_INNER_SPLITS = 3

# Exploratory weights, based on the individual model
# comparison. These are not claimed to be optimal.
VOTING_WEIGHTS = [0.40, 0.35, 0.25]


def get_tuned_base_models():
    """Return the three tuned base estimators."""

    candidates = get_model_candidates()

    logistic = clone(
        candidates["logistic_regression"]
    )
    logistic.set_params(
        C=0.1,
        solver="lbfgs",
    )

    xgboost = clone(
        candidates["xgboost"]
    )
    xgboost.set_params(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
    )

    gradient_boosting = clone(
        candidates["gradient_boosting"]
    )
    gradient_boosting.set_params(
        n_estimators=200,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.9,
    )

    return {
        "logistic_regression": logistic,
        "xgboost": xgboost,
        "gradient_boosting": gradient_boosting,
    }


def build_pipeline(
    estimator,
    categorical_features,
    numerical_features,
):
    preprocessor = build_preprocessor(
        categorical_features,
        numerical_features,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", clone(estimator)),
    ])


def fit_pipeline(
    pipeline,
    X_train,
    y_train,
):
    """Fit with fold-specific imbalance handling."""

    classifier = pipeline.named_steps["classifier"]

    fit_params = {}

    if hasattr(classifier, "get_params"):
        params = classifier.get_params()

        if "scale_pos_weight" in params:
            positives = int((y_train == 1).sum())
            negatives = int((y_train == 0).sum())

            if positives == 0:
                raise ValueError(
                    "Training fold contains no positive samples."
                )

            classifier.set_params(
                scale_pos_weight=negatives / positives
            )

        if isinstance(
            classifier,
            GradientBoostingClassifier,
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


def predict_base_probabilities(
    models,
    X,
    categorical_features,
    numerical_features,
):
    """Return positive-class probabilities from each model."""

    probabilities = []

    for estimator in models.values():
        pipeline = build_pipeline(
            estimator,
            categorical_features,
            numerical_features,
        )

        # This helper is used only after the pipeline
        # has already been fitted by the caller.
        probabilities.append(
            pipeline.predict_proba(X)[:, 1]
        )

    return np.column_stack(probabilities)


def calculate_metrics(
    y_true,
    probabilities,
    method,
    fold,
    duration,
):
    predictions = (
        probabilities >= 0.5
    ).astype(int)

    return {
        "method": method,
        "fold": fold,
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
        "validation_positive_rate": float(
            y_true.mean()
        ),
        "duration_seconds": round(
            duration,
            3,
        ),
    }


def run_ensemble_experiments():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        X,
        y,
        categorical_features,
        numerical_features,
    ) = load_training_features()

    models = get_tuned_base_models()

    outer_cv = TimeSeriesSplit(
        n_splits=N_OUTER_SPLITS
    )

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        outer_cv.split(X),
        start=1,
    ):

        print("\n" + "=" * 65)
        print(f"OUTER FOLD {fold}/{N_OUTER_SPLITS}")
        print("=" * 65)

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        if y_train.nunique() != 2 or y_val.nunique() != 2:
            raise ValueError(
                f"Fold {fold} does not contain both classes."
            )

        # Fit each base model once on the outer training data.
        fitted_models = {}

        start = time.perf_counter()

        for name, estimator in models.items():

            pipeline = build_pipeline(
                estimator,
                categorical_features,
                numerical_features,
            )

            fitted_models[name] = fit_pipeline(
                pipeline,
                X_train,
                y_train,
            )

        base_probabilities = np.column_stack([
            fitted_models[name].predict_proba(X_val)[:, 1]
            for name in models
        ])

        # 1. Equal-weight soft voting.
        equal_probabilities = base_probabilities.mean(
            axis=1
        )

        duration = time.perf_counter() - start

        fold_results.append(
            calculate_metrics(
                y_val,
                equal_probabilities,
                "soft_voting_equal",
                fold,
                duration,
            )
        )

        # 2. Weighted soft voting.
        weighted_probabilities = np.average(
            base_probabilities,
            axis=1,
            weights=VOTING_WEIGHTS,
        )

        fold_results.append(
            calculate_metrics(
                y_val,
                weighted_probabilities,
                "soft_voting_weighted",
                fold,
                duration,
            )
        )

        # 3. Time-aware stacking.
        # Generate inner chronological OOF probabilities
        # exclusively from the outer training partition.

        inner_cv = TimeSeriesSplit(
            n_splits=N_INNER_SPLITS
        )

        oof_features = []
        oof_targets = []

        for inner_train_idx, inner_val_idx in inner_cv.split(
            X_train
        ):

            X_inner_train = X_train.iloc[inner_train_idx]
            X_inner_val = X_train.iloc[inner_val_idx]

            y_inner_train = y_train.iloc[inner_train_idx]
            y_inner_val = y_train.iloc[inner_val_idx]

            if (
                y_inner_train.nunique() != 2
                or y_inner_val.nunique() != 2
            ):
                raise ValueError(
                    "An inner fold does not contain both classes."
                )

            inner_probabilities = []

            for estimator in models.values():

                inner_pipeline = build_pipeline(
                    estimator,
                    categorical_features,
                    numerical_features,
                )

                inner_pipeline = fit_pipeline(
                    inner_pipeline,
                    X_inner_train,
                    y_inner_train,
                )

                inner_probabilities.append(
                    inner_pipeline.predict_proba(
                        X_inner_val
                    )[:, 1]
                )

            oof_features.append(
                np.column_stack(inner_probabilities)
            )

            oof_targets.append(
                y_inner_val.to_numpy()
            )

        meta_X = np.vstack(oof_features)
        meta_y = np.concatenate(oof_targets)

        meta_model = LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        )

        meta_model.fit(
            meta_X,
            meta_y,
        )

        # The outer validation predictions come from
        # base models fitted on the complete outer training set.
        stacked_probabilities = meta_model.predict_proba(
            base_probabilities
        )[:, 1]

        stacking_duration = (
            time.perf_counter() - start
        )

        fold_results.append(
            calculate_metrics(
                y_val,
                stacked_probabilities,
                "time_aware_stacking",
                fold,
                stacking_duration,
            )
        )

        print(
            f"Equal voting PR-AUC: "
            f"{fold_results[-3]['pr_auc']:.4f}"
        )

        print(
            f"Weighted voting PR-AUC: "
            f"{fold_results[-2]['pr_auc']:.4f}"
        )

        print(
            f"Time-aware stacking PR-AUC: "
            f"{fold_results[-1]['pr_auc']:.4f}"
        )

    results_df = pd.DataFrame(
        fold_results
    )

    summary_df = (
        results_df
        .groupby("method")
        .agg(
            mean_pr_auc=("pr_auc", "mean"),
            std_pr_auc=("pr_auc", "std"),
            mean_roc_auc=("roc_auc", "mean"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_f1=("f1", "mean"),
            total_duration_seconds=(
                "duration_seconds",
                "sum",
            ),
        )
        .reset_index()
        .sort_values(
            "mean_pr_auc",
            ascending=False,
        )
    )

    results_df.to_csv(
        REPORT_DIR / "ensemble_fold_results.csv",
        index=False,
    )

    summary_df.to_csv(
        REPORT_DIR / "ensemble_summary.csv",
        index=False,
    )
        # --------------------------------------------------
    # MLflow tracking - one run per ensemble method
    # --------------------------------------------------

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("olist-advanced-modeling")

    fold_artifact = REPORT_DIR / "ensemble_fold_results.csv"
    summary_artifact = REPORT_DIR / "ensemble_summary.csv"

    for _, row in summary_df.iterrows():

        method = row["method"]

        with mlflow.start_run(
            run_name=f"ensemble_{method}"
        ):

            # Experiment identification
            mlflow.set_tags({
                "experiment_type": "ensemble_evaluation",
                "ensemble_method": method,
                "dataset_split": "train_only",
                "validation_strategy": "TimeSeriesSplit",
                "n_outer_splits": str(N_OUTER_SPLITS),
                "n_inner_splits": str(
                    N_INNER_SPLITS
                    if method == "time_aware_stacking"
                    else 0
                ),
                "decision_threshold": "0.5",
                "model_registration": "disabled",
            })

            # Ensemble configuration
            mlflow.log_params({
                "base_models": (
                    "logistic_regression,xgboost,"
                    "gradient_boosting"
                ),
                "logistic_regression_C": 0.1,
                "xgboost_n_estimators": 200,
                "xgboost_max_depth": 3,
                "gradient_boosting_n_estimators": 200,
                "voting_weights": str(VOTING_WEIGHTS),
            })

            # Evaluation metrics
            mlflow.log_metrics({
                "mean_pr_auc": float(row["mean_pr_auc"]),
                "std_pr_auc": float(row["std_pr_auc"]),
                "mean_roc_auc": float(row["mean_roc_auc"]),
                "mean_precision": float(row["mean_precision"]),
                "mean_recall": float(row["mean_recall"]),
                "mean_f1": float(row["mean_f1"]),
                "total_duration_seconds": float(
                    row["total_duration_seconds"]
                ),
            })

            # Preserve the existing evaluation reports
            mlflow.log_artifact(str(fold_artifact))
            mlflow.log_artifact(str(summary_artifact))

            print(
                f"MLflow logged: ensemble_{method}"
            )

    print("\n" + "=" * 65)
    print("ENSEMBLE COMPARISON")
    print("=" * 65)

    print(
        summary_df.to_string(index=False)
    )

    print("\nReports saved to:")
    print(REPORT_DIR)

    return summary_df


if __name__ == "__main__":
    run_ensemble_experiments()
