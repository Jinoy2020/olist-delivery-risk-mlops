import json
from contextlib import nullcontext

import pandas as pd
import pytest

from src.models.advanced import hyperparameter_tuning as tuning


def test_tuning_configurations_are_complete_and_valid():
    assert set(tuning.TUNING_CONFIGS) == {
        "logistic_regression",
        "xgboost",
        "gradient_boosting",
    }

    for model_name, configurations in tuning.TUNING_CONFIGS.items():
        assert len(configurations) == 5
        assert len({
            json.dumps(config, sort_keys=True)
            for config in configurations
        }) == 5

    for config in tuning.TUNING_CONFIGS["logistic_regression"]:
        assert config["C"] > 0
        assert config["solver"] in {"lbfgs", "liblinear"}

    for config in tuning.TUNING_CONFIGS["xgboost"]:
        assert config["n_estimators"] > 0
        assert config["max_depth"] > 0
        assert 0 < config["learning_rate"] <= 1
        assert 0 < config["subsample"] <= 1
        assert 0 < config["colsample_bytree"] <= 1

    for config in tuning.TUNING_CONFIGS["gradient_boosting"]:
        assert config["n_estimators"] > 0
        assert config["max_depth"] > 0
        assert 0 < config["learning_rate"] <= 1
        assert 0 < config["subsample"] <= 1


def test_log_trial_results_logs_metrics_and_artifact(monkeypatch):
    recorded = {
        "tags": None,
        "params": {},
        "metrics": {},
        "artifact": None,
        "artifact_path": None,
    }

    monkeypatch.setattr(
        tuning.mlflow,
        "set_tags",
        lambda tags: recorded.update(tags=tags),
    )

    monkeypatch.setattr(
        tuning.mlflow,
        "log_params",
        lambda params: recorded["params"].update(params),
    )

    monkeypatch.setattr(
        tuning.mlflow,
        "log_metrics",
        lambda metrics: recorded["metrics"].update(metrics),
    )

    monkeypatch.setattr(
        tuning.mlflow,
        "log_dict",
        lambda data, path: recorded.update(
            artifact=data,
            artifact_path=path,
        ),
    )

    estimator = tuning.get_model_candidates()["logistic_regression"]

    result = {
        "summary": {
            "mean_pr_auc": 0.18,
            "std_pr_auc": 0.02,
            "mean_roc_auc": 0.65,
            "std_roc_auc": 0.03,
            "mean_precision": 0.15,
            "mean_recall": 0.40,
            "mean_f1": 0.22,
            "total_duration_seconds": 10.0,
        },
        "fold_results": pd.DataFrame([
            {
                "fold": 1,
                "pr_auc": 0.17,
                "roc_auc": 0.64,
                "precision": 0.14,
                "recall": 0.39,
                "f1": 0.21,
            }
        ]),
    }

    tuning.log_trial_results(
        model_name="logistic_regression",
        trial_number=1,
        config_number=1,
        config={"C": 0.1, "solver": "lbfgs"},
        estimator=estimator,
        result=result,
        training_samples=100,
        feature_count=8,
        n_splits=5,
    )

    assert recorded["tags"]["experiment_type"] == (
        "hyperparameter_tuning"
    )
    assert recorded["params"]["n_splits"] == 5
    assert recorded["metrics"]["mean_pr_auc"] == pytest.approx(0.18)
    assert recorded["metrics"]["fold_1_pr_auc"] == pytest.approx(0.17)
    assert recorded["artifact_path"] == "tuning_results.json"
    assert recorded["artifact"]["model"] == "logistic_regression"


def test_run_hyperparameter_tuning_tracks_every_trial(
    tmp_path, monkeypatch
):
    candidates = tuning.get_model_candidates()

    monkeypatch.setattr(tuning, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(
        tuning,
        "load_training_features",
        lambda: (
            pd.DataFrame({"feature": range(20)}),
            pd.Series([0, 1] * 10),
            [],
            ["feature"],
        ),
    )
    monkeypatch.setattr(
        tuning,
        "get_model_candidates",
        lambda: candidates,
    )

    trial_runs = []
    logged_trial_numbers = []

    def fake_start_run(run_name):
        trial_runs.append(run_name)
        return nullcontext()

    monkeypatch.setattr(
        tuning.mlflow,
        "set_tracking_uri",
        lambda uri: None,
    )
    monkeypatch.setattr(
        tuning.mlflow,
        "set_experiment",
        lambda name: None,
    )
    monkeypatch.setattr(
        tuning.mlflow,
        "start_run",
        fake_start_run,
    )

    def fake_evaluate(**kwargs):
        config = kwargs["estimator"].get_params()

        return {
            "summary": {
                "model": kwargs["model_name"],
                "folds": kwargs["n_splits"],
                "mean_pr_auc": 0.15,
                "std_pr_auc": 0.02,
                "mean_roc_auc": 0.65,
                "std_roc_auc": 0.03,
                "mean_precision": 0.14,
                "mean_recall": 0.40,
                "mean_f1": 0.20,
                "total_duration_seconds": 1.0,
            },
            "fold_results": pd.DataFrame([
                {
                    "model": kwargs["model_name"],
                    "fold": 1,
                    "pr_auc": 0.15,
                    "roc_auc": 0.65,
                    "precision": 0.14,
                    "recall": 0.40,
                    "f1": 0.20,
                    "duration_seconds": 1.0,
                }
            ]),
        }

    monkeypatch.setattr(
        tuning,
        "evaluate_time_series_cv",
        fake_evaluate,
    )

    def fake_log_trial_results(**kwargs):
        logged_trial_numbers.append(kwargs["trial_number"])

    monkeypatch.setattr(
        tuning,
        "log_trial_results",
        fake_log_trial_results,
    )

    result = tuning.run_hyperparameter_tuning(n_splits=2)

    expected_trials = sum(
        len(configs)
        for configs in tuning.TUNING_CONFIGS.values()
    )

    assert len(trial_runs) == expected_trials == 15
    assert len(logged_trial_numbers) == expected_trials
    assert sorted(logged_trial_numbers) == list(range(1, 16))

    assert len(result) == 15
    assert result["mean_pr_auc"].notna().all()

    assert (tmp_path / "tuning_results.csv").exists()
    assert (tmp_path / "tuning_fold_results.csv").exists()
