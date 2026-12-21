
import time

import numpy as np
import pandas as pd

from scipy import sparse
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)

from src.models.train import build_preprocessor

class DenseTransformer(BaseEstimator, TransformerMixin):
    """Convert sparse preprocessing output to dense arrays."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if sparse.issparse(X):
            return X.toarray()

        return X

def evaluate_time_series_cv(
    model_name,
    estimator,
    X,
    y,
    categorical_features,
    numerical_features,
    n_splits=5,
):
    """
    Evaluate a classifier using expanding-window
    chronological cross-validation.

    Preprocessing is fitted independently inside
    every fold to prevent preprocessing leakage.
    """

    if len(X) != len(y):
        raise ValueError("X and y have different lengths.")

    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    if len(X) <= n_splits:
        raise ValueError("Not enough rows for cross-validation.")

    if y.isna().any():
        raise ValueError("Target contains missing values.")

    if set(y.unique()) != {0, 1}:
        raise ValueError(
            "Cross-validation requires both target classes."
        )

    splitter = TimeSeriesSplit(n_splits=n_splits)

    fold_results = []

    print(f"\nCross-validation: {model_name}")
    print(f"Number of folds: {n_splits}")

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(X),
        start=1,
    ):

        X_train_fold = X.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]

        y_train_fold = y.iloc[train_idx]
        y_val_fold = y.iloc[val_idx]

        if y_train_fold.nunique() < 2:
            raise ValueError(
                f"Fold {fold}: training data has only one class."
            )

        if y_val_fold.nunique() < 2:
            raise ValueError(
                f"Fold {fold}: validation data has only one class."
            )

        # Clone the estimator so folds remain independent.
        fold_estimator = clone(estimator)

        # Calculate class imbalance using only this fold's
        # training data.
        if "scale_pos_weight" in fold_estimator.get_params():

            positives = int((y_train_fold == 1).sum())
            negatives = int((y_train_fold == 0).sum())

            if positives == 0:
                raise ValueError(
                    f"Fold {fold}: no positive training samples."
                )

            fold_estimator.set_params(
                scale_pos_weight=negatives / positives
            )

        # Build a fresh preprocessing pipeline for this fold.
        preprocessor = build_preprocessor(
            categorical_features,
            numerical_features,
        )

        steps = [
            ("preprocessor", preprocessor),
        ]

        # HistGradientBoosting requires dense input.
        if isinstance(
            fold_estimator,
            HistGradientBoostingClassifier,
        ):
            steps.append(
                ("to_dense", DenseTransformer())
            )

        steps.append(
            ("classifier", fold_estimator)
        )

        pipeline = Pipeline(steps)

        start_time = time.perf_counter()

        fit_params = {}

        # These boosting models don't expose class_weight.
        # Calculate balanced sample weights from this fold's
        # training labels only.
        if isinstance(
            fold_estimator,
            (GradientBoostingClassifier, HistGradientBoostingClassifier),
        ):
            class_counts = y_train_fold.value_counts()

            sample_weights = y_train_fold.map({
                0: len(y_train_fold) / (2 * class_counts[0]),
                1: len(y_train_fold) / (2 * class_counts[1]),
            })

            fit_params["classifier__sample_weight"] = sample_weights.to_numpy()

        pipeline.fit(
            X_train_fold,
            y_train_fold,
            **fit_params,
        )

        probabilities = pipeline.predict_proba(
            X_val_fold
        )[:, 1]

        predictions = (probabilities >= 0.5).astype(int)

        duration = time.perf_counter() - start_time

        metrics = {
            "model": model_name,
            "fold": fold,
            "train_samples": len(train_idx),
            "validation_samples": len(val_idx),
            "train_positive_rate": float(y_train_fold.mean()),
            "validation_positive_rate": float(y_val_fold.mean()),
            "pr_auc": float(
                average_precision_score(
                    y_val_fold,
                    probabilities,
                )
            ),
            "roc_auc": float(
                roc_auc_score(
                    y_val_fold,
                    probabilities,
                )
            ),
            "precision": float(
                precision_score(
                    y_val_fold,
                    predictions,
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    y_val_fold,
                    predictions,
                    zero_division=0,
                )
            ),
            "f1": float(
                f1_score(
                    y_val_fold,
                    predictions,
                    zero_division=0,
                )
            ),
            "duration_seconds": round(duration, 3),
        }

        fold_results.append(metrics)

        print(
            f"Fold {fold}: "
            f"PR-AUC={metrics['pr_auc']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f} | "
            f"Delayed rate={metrics['validation_positive_rate']:.3f}"
        )

    results_df = pd.DataFrame(fold_results)

    summary = {
        "model": model_name,
        "folds": n_splits,
        "mean_pr_auc": float(results_df["pr_auc"].mean()),
        "std_pr_auc": float(results_df["pr_auc"].std(ddof=1)),
        "mean_roc_auc": float(results_df["roc_auc"].mean()),
        "std_roc_auc": float(results_df["roc_auc"].std(ddof=1)),
        "mean_precision": float(results_df["precision"].mean()),
        "mean_recall": float(results_df["recall"].mean()),
        "mean_f1": float(results_df["f1"].mean()),
        "total_duration_seconds": float(
            results_df["duration_seconds"].sum()
        ),
    }

    print("\nCross-validation summary:")
    print(pd.Series(summary).to_string())

    return {
        "fold_results": results_df,
        "summary": summary,
    }
