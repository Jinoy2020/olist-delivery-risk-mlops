import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from contextlib import nullcontext

from src.models.advanced import ensembles


def test_voting_weights_are_valid():
    weights = np.asarray(ensembles.VOTING_WEIGHTS)

    assert len(weights) == 3
    assert np.all(weights >= 0)
    assert weights.sum() == pytest.approx(1.0)


def test_get_tuned_base_models_returns_expected_models():
    models = ensembles.get_tuned_base_models()

    assert set(models) == {
        "logistic_regression",
        "xgboost",
        "gradient_boosting",
    }

    assert models["logistic_regression"].get_params()["C"] == 0.1
    assert models["logistic_regression"].get_params()["solver"] == "lbfgs"

    xgb_params = models["xgboost"].get_params()
    assert xgb_params["n_estimators"] == 200
    assert xgb_params["max_depth"] == 3
    assert xgb_params["learning_rate"] == 0.05

    gb_params = models["gradient_boosting"].get_params()
    assert gb_params["n_estimators"] == 200
    assert gb_params["max_depth"] == 3
    assert gb_params["learning_rate"] == 0.03


def test_build_pipeline_uses_preprocessor_and_clones_estimator(monkeypatch):
    estimator = LogisticRegression()

    monkeypatch.setattr(
        ensembles,
        "build_preprocessor",
        lambda categorical, numerical: "passthrough",
    )

    pipeline = ensembles.build_pipeline(
        estimator,
        categorical_features=["category"],
        numerical_features=["value"],
    )

    assert isinstance(pipeline, Pipeline)
    assert pipeline.named_steps["preprocessor"] == "passthrough"
    assert pipeline.named_steps["classifier"] is not estimator


def test_fit_pipeline_fits_classifier():
    X = pd.DataFrame({
        "feature": [1, 2, 3, 4, 5, 6],
    })
    y = pd.Series([0, 1, 0, 1, 0, 1])

    pipeline = Pipeline([
        ("preprocessor", "passthrough"),
        ("classifier", LogisticRegression()),
    ])

    fitted = ensembles.fit_pipeline(pipeline, X, y)

    assert fitted is pipeline
    assert hasattr(fitted.named_steps["classifier"], "classes_")
    assert fitted.predict_proba(X).shape == (6, 2)


def test_fit_pipeline_rejects_training_fold_without_positive_samples():
    X = pd.DataFrame({
        "feature": [1, 2, 3, 4],
    })
    y = pd.Series([0, 0, 0, 0])

    pipeline = Pipeline([
        ("preprocessor", "passthrough"),
        ("classifier", ensembles.get_model_candidates()["xgboost"]),
    ])

    with pytest.raises(ValueError, match="no positive samples"):
        ensembles.fit_pipeline(pipeline, X, y)


def test_gradient_boosting_receives_balanced_sample_weights():
    X = pd.DataFrame({
        "feature": [1, 2, 3, 4, 5, 6],
    })
    y = pd.Series([0, 0, 0, 0, 1, 1])

    class RecordingPipeline:
        def __init__(self):
            self.named_steps = {
                "classifier": GradientBoostingClassifier()
            }
            self.fit_kwargs = None

        def fit(self, X, y, **kwargs):
            self.fit_kwargs = kwargs
            return self

    pipeline = RecordingPipeline()

    result = ensembles.fit_pipeline(pipeline, X, y)

    assert result is pipeline

    weights = pipeline.fit_kwargs["classifier__sample_weight"]

    assert len(weights) == len(y)
    assert weights[y.to_numpy() == 0].tolist() == pytest.approx(
        [0.75] * 4
    )
    assert weights[y.to_numpy() == 1].tolist() == pytest.approx(
        [1.5] * 2
    )


def test_calculate_metrics_returns_expected_values():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.6, 0.9])

    result = ensembles.calculate_metrics(
        y_true=y_true,
        probabilities=probabilities,
        method="test_voting",
        fold=1,
        duration=1.23456,
    )

    assert result["method"] == "test_voting"
    assert result["fold"] == 1
    assert result["pr_auc"] == pytest.approx(1.0)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)
    assert result["f1"] == pytest.approx(1.0)
    assert result["validation_positive_rate"] == pytest.approx(0.5)
    assert result["duration_seconds"] == 1.235

def test_ensemble_experiment_preserves_chronological_order(
    tmp_path, monkeypatch
):
    X = pd.DataFrame({
        "time": np.arange(60),
    })
    y = pd.Series([0, 1] * 30)

    monkeypatch.setattr(
        ensembles,
        "load_training_features",
        lambda: (X, y, [], ["time"]),
    )

    class FakeEstimator:
        pass

    monkeypatch.setattr(
        ensembles,
        "get_tuned_base_models",
        lambda: {
            "logistic_regression": FakeEstimator(),
            "xgboost": FakeEstimator(),
            "gradient_boosting": FakeEstimator(),
        },
    )

    class FakePipeline:
        def __init__(self):
            self.max_train_index = None

        def predict_proba(self, X_val):
            assert self.max_train_index is not None

            # Every prediction must be for observations
            # later than the observations used for fitting.
            assert X_val.index.min() > self.max_train_index

            probability = (
                0.2 + 0.6 * X_val["time"].to_numpy() / 60
            )

            return np.column_stack([
                1 - probability,
                probability,
            ])

    def fake_build_pipeline(
        estimator,
        categorical_features,
        numerical_features,
    ):
        return FakePipeline()

    monkeypatch.setattr(
        ensembles,
        "build_pipeline",
        fake_build_pipeline,
    )

    fit_records = []

    def fake_fit_pipeline(pipeline, X_train, y_train):
        pipeline.max_train_index = X_train.index.max()

        fit_records.append({
            "train_min": X_train.index.min(),
            "train_max": X_train.index.max(),
            "train_rows": len(X_train),
        })

        return pipeline

    monkeypatch.setattr(
        ensembles,
        "fit_pipeline",
        fake_fit_pipeline,
    )

    monkeypatch.setattr(
        ensembles,
        "REPORT_DIR",
        tmp_path,
    )

    mlflow_runs = []

    monkeypatch.setattr(
        ensembles.mlflow,
        "set_tracking_uri",
        lambda uri: None,
    )
    monkeypatch.setattr(
        ensembles.mlflow,
        "set_experiment",
        lambda name: None,
    )

    def fake_start_run(run_name):
        mlflow_runs.append(run_name)
        return nullcontext()

    monkeypatch.setattr(
        ensembles.mlflow,
        "start_run",
        fake_start_run,
    )
    monkeypatch.setattr(
        ensembles.mlflow,
        "set_tags",
        lambda tags: None,
    )
    monkeypatch.setattr(
        ensembles.mlflow,
        "log_params",
        lambda params: None,
    )
    monkeypatch.setattr(
        ensembles.mlflow,
        "log_metrics",
        lambda metrics: None,
    )
    monkeypatch.setattr(
        ensembles.mlflow,
        "log_artifact",
        lambda path: None,
    )

    summary = ensembles.run_ensemble_experiments()

    assert len(fit_records) > 0

    # Confirm that the experiment evaluated all methods.
    assert set(summary["method"]) == {
        "soft_voting_equal",
        "soft_voting_weighted",
        "time_aware_stacking",
    }

    # Five outer folds, three base models per fold,
    # plus inner stacking model fits.
    assert len(fit_records) > 15

    # One MLflow run per ensemble method.
    assert len(mlflow_runs) == 3
    assert all(
        name.startswith("ensemble_")
        for name in mlflow_runs
    )

    assert (tmp_path / "ensemble_fold_results.csv").exists()
    assert (tmp_path / "ensemble_summary.csv").exists()
