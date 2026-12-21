import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression

from src.models.advanced import cross_validation as cv


def make_dataset(n_rows=40):
    """Create a chronological, binary-classification test dataset."""
    X = pd.DataFrame({
        "numeric_feature": np.arange(n_rows, dtype=float),
        "categorical_feature": [
            "A" if i % 2 == 0 else "B"
            for i in range(n_rows)
        ],
    })

    y = pd.Series(
        [0, 1] * (n_rows // 2),
        name="is_delayed",
    )

    return X, y


def test_time_series_cv_returns_expected_fold_results():
    X, y = make_dataset()

    result = cv.evaluate_time_series_cv(
        model_name="test_logistic_regression",
        estimator=LogisticRegression(max_iter=500),
        X=X,
        y=y,
        categorical_features=["categorical_feature"],
        numerical_features=["numeric_feature"],
        n_splits=3,
    )

    folds = result["fold_results"]
    summary = result["summary"]

    assert len(folds) == 3
    assert summary["folds"] == 3

    expected_columns = {
        "model",
        "fold",
        "train_samples",
        "validation_samples",
        "train_positive_rate",
        "validation_positive_rate",
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "duration_seconds",
    }

    assert expected_columns.issubset(folds.columns)

    for metric in ["pr_auc", "roc_auc", "precision", "recall", "f1"]:
        assert folds[metric].between(0, 1).all()
        assert np.isfinite(summary[f"mean_{metric}"])


def test_time_series_cv_uses_expanding_training_windows():
    X, y = make_dataset()

    result = cv.evaluate_time_series_cv(
        model_name="test_logistic_regression",
        estimator=LogisticRegression(max_iter=500),
        X=X,
        y=y,
        categorical_features=["categorical_feature"],
        numerical_features=["numeric_feature"],
        n_splits=3,
    )

    folds = result["fold_results"]

    train_sizes = folds["train_samples"].tolist()
    validation_sizes = folds["validation_samples"].tolist()

    assert train_sizes == sorted(train_sizes)
    assert len(set(validation_sizes)) == 1

    for i in range(len(folds)):
        assert train_sizes[i] < len(X)


def test_preprocessor_is_created_independently_for_each_fold(monkeypatch):
    X, y = make_dataset()

    original_builder = cv.build_preprocessor
    created_preprocessors = []

    def tracked_builder(categorical_features, numerical_features):
        preprocessor = original_builder(
            categorical_features,
            numerical_features,
        )
        created_preprocessors.append(preprocessor)
        return preprocessor

    monkeypatch.setattr(cv, "build_preprocessor", tracked_builder)

    cv.evaluate_time_series_cv(
        model_name="test_logistic_regression",
        estimator=LogisticRegression(max_iter=500),
        X=X,
        y=y,
        categorical_features=["categorical_feature"],
        numerical_features=["numeric_feature"],
        n_splits=3,
    )

    assert len(created_preprocessors) == 3
    assert len({id(item) for item in created_preprocessors}) == 3


@pytest.mark.parametrize(
    "n_splits",
    [0, 1],
)
def test_rejects_invalid_number_of_splits(n_splits):
    X, y = make_dataset()

    with pytest.raises(ValueError, match="n_splits must be at least 2"):
        cv.evaluate_time_series_cv(
            "test",
            LogisticRegression(),
            X,
            y,
            ["categorical_feature"],
            ["numeric_feature"],
            n_splits=n_splits,
        )


def test_rejects_mismatched_feature_and_target_lengths():
    X, y = make_dataset()

    with pytest.raises(ValueError, match="different lengths"):
        cv.evaluate_time_series_cv(
            "test",
            LogisticRegression(),
            X,
            y.iloc[:-1],
            ["categorical_feature"],
            ["numeric_feature"],
        )


def test_rejects_missing_target_values():
    X, y = make_dataset()
    y.iloc[0] = np.nan

    with pytest.raises(ValueError, match="Target contains missing values"):
        cv.evaluate_time_series_cv(
            "test",
            LogisticRegression(),
            X,
            y,
            ["categorical_feature"],
            ["numeric_feature"],
        )


def test_rejects_target_with_only_one_class():
    X, _ = make_dataset()
    y = pd.Series([0] * len(X))

    with pytest.raises(ValueError, match="requires both target classes"):
        cv.evaluate_time_series_cv(
            "test",
            LogisticRegression(),
            X,
            y,
            ["categorical_feature"],
            ["numeric_feature"],
        )

from scipy import sparse
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)


@pytest.mark.parametrize(
    "estimator",
    [
        GradientBoostingClassifier(n_estimators=5, random_state=42),
        HistGradientBoostingClassifier(max_iter=5, random_state=42),
    ],
)
def test_boosting_models_run_with_fold_specific_sample_weights(estimator):
    X, y = make_dataset()

    result = cv.evaluate_time_series_cv(
        model_name=type(estimator).__name__,
        estimator=estimator,
        X=X,
        y=y,
        categorical_features=["categorical_feature"],
        numerical_features=["numeric_feature"],
        n_splits=2,
    )

    assert len(result["fold_results"]) == 2
    assert np.isfinite(result["summary"]["mean_pr_auc"])


def test_dense_transformer_converts_sparse_input():
    transformer = cv.DenseTransformer()

    matrix = sparse.csr_matrix([
        [1, 0, 2],
        [0, 3, 0],
    ])

    result = transformer.fit_transform(matrix)

    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(
        result,
        np.array([
            [1, 0, 2],
            [0, 3, 0],
        ]),
    )


def test_dense_transformer_keeps_dense_input():
    transformer = cv.DenseTransformer()

    matrix = np.array([
        [1, 2],
        [3, 4],
    ])

    result = transformer.transform(matrix)

    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, matrix)


def test_rejects_training_fold_with_only_one_class():
    X, y = make_dataset()

    # The first training window contains only class 0.
    y.iloc[:10] = 0

    with pytest.raises(
        ValueError,
        match="training data has only one class",
    ):
        cv.evaluate_time_series_cv(
            "test",
            LogisticRegression(),
            X,
            y,
            ["categorical_feature"],
            ["numeric_feature"],
            n_splits=3,
        )


def test_rejects_validation_fold_with_only_one_class():
    X, y = make_dataset()

    # First validation window (rows 10–19) contains only class 0.
    y.iloc[10:20] = 0

    with pytest.raises(
        ValueError,
        match="validation data has only one class",
    ):
        cv.evaluate_time_series_cv(
            "test",
            LogisticRegression(),
            X,
            y,
            ["categorical_feature"],
            ["numeric_feature"],
            n_splits=3,
        )


def test_xgboost_scale_pos_weight_is_calculated_per_fold(monkeypatch):
    from xgboost import XGBClassifier
    from sklearn.base import clone as sklearn_clone

    X, _ = make_dataset()

    y = pd.Series(
        [0] * 8 + [1] * 2
        + [0] * 5 + [1] * 5
        + [0] * 2 + [1] * 8
        + [0] * 5 + [1] * 5
    )

    cloned_estimators = []

    def tracked_clone(estimator):
        cloned = sklearn_clone(estimator)
        cloned_estimators.append(cloned)
        return cloned

    monkeypatch.setattr(cv, "clone", tracked_clone)

    estimator = XGBClassifier(
        n_estimators=5,
        max_depth=2,
        learning_rate=0.1,
        eval_metric="logloss",
        n_jobs=1,
        random_state=42,
    )

    result = cv.evaluate_time_series_cv(
        model_name="test_xgboost",
        estimator=estimator,
        X=X,
        y=y,
        categorical_features=["categorical_feature"],
        numerical_features=["numeric_feature"],
        n_splits=3,
    )

    actual_weights = [
        model.get_params()["scale_pos_weight"]
        for model in cloned_estimators
    ]

    expected_weights = [
        8 / 2,
        13 / 7,
        15 / 15,
    ]

    assert len(actual_weights) == 3
    np.testing.assert_allclose(actual_weights, expected_weights)
    assert len(result["fold_results"]) == 3
