
from pathlib import Path
import json

import mlflow
import pandas as pd
from sklearn.base import clone

from src.models.advanced.models import get_model_candidates
from src.models.advanced.experiment_runner import load_training_features
from src.models.advanced.cross_validation import evaluate_time_series_cv


ROOT_DIR = Path(__file__).resolve().parents[3]

REPORT_DIR = (
    ROOT_DIR
    / "reports"
    / "advanced_hyperparameter_tuning"
)

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT_NAME = "olist-advanced-modeling"


# Five deliberately selected configurations per model.
TUNING_CONFIGS = {
    "logistic_regression": [
        {"C": 0.01, "solver": "lbfgs"},
        {"C": 0.1, "solver": "lbfgs"},
        {"C": 1.0, "solver": "lbfgs"},
        {"C": 10.0, "solver": "lbfgs"},
        {"C": 1.0, "solver": "liblinear"},
    ],

    "xgboost": [
        {
            "n_estimators": 100,
            "max_depth": 3,
            "learning_rate": 0.03,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        {
            "n_estimators": 200,
            "max_depth": 3,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        {
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        {
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.03,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
        },
        {
            "n_estimators": 300,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
    ],

    "gradient_boosting": [
        {
            "n_estimators": 100,
            "learning_rate": 0.03,
            "max_depth": 2,
            "subsample": 0.8,
        },
        {
            "n_estimators": 100,
            "learning_rate": 0.05,
            "max_depth": 3,
            "subsample": 0.8,
        },
        {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 2,
            "subsample": 0.8,
        },
        {
            "n_estimators": 200,
            "learning_rate": 0.03,
            "max_depth": 3,
            "subsample": 0.9,
        },
        {
            "n_estimators": 150,
            "learning_rate": 0.1,
            "max_depth": 2,
            "subsample": 0.9,
        },
    ],
}


def log_trial_results(
    model_name,
    trial_number,
    config_number,
    config,
    estimator,
    result,
    training_samples,
    feature_count,
    n_splits,
):
    """Log one tuning configuration to the active MLflow run."""

    summary = result["summary"]
    folds = result["fold_results"]

    mlflow.set_tags({
        "experiment_type": "hyperparameter_tuning",
        "model_name": model_name,
        "trial_number": str(trial_number),
        "configuration_number": str(config_number),
        "dataset_split": "train_only",
        "cv_strategy": "TimeSeriesSplit",
        "model_registration": "disabled",
    })

    # Record the complete estimator configuration.
    parameters = estimator.get_params(deep=False)

    mlflow.log_params({
        key: str(value)
        for key, value in parameters.items()
    })

    mlflow.log_params({
        "trial_number": trial_number,
        "configuration_number": config_number,
        "n_splits": n_splits,
        "training_samples": training_samples,
        "feature_count": feature_count,
        "tuned_configuration": json.dumps(
            config,
            sort_keys=True,
        ),
    })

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

    # Save the full configuration and fold results.
    artifact_data = {
        "model": model_name,
        "trial_number": trial_number,
        "configuration_number": config_number,
        "configuration": config,
        "summary": summary,
        "fold_results": folds.to_dict(orient="records"),
    }

    mlflow.log_dict(
        artifact_data,
        "tuning_results.json",
    )


def run_hyperparameter_tuning(n_splits=5):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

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

    candidates = get_model_candidates()

    all_summaries = []
    all_fold_results = []

    total_trials = sum(
        len(configs)
        for configs in TUNING_CONFIGS.values()
    )

    trial_number = 0

    print(f"Total configurations: {total_trials}")
    print(f"Cross-validation folds: {n_splits}")

    for model_name, configurations in TUNING_CONFIGS.items():

        base_estimator = candidates[model_name]

        for config_number, config in enumerate(
            configurations,
            start=1,
        ):

            trial_number += 1

            run_name = (
                f"tuning_{model_name}_trial_{trial_number:02d}"
            )

            print("\n" + "=" * 65)
            print(
                f"Trial {trial_number}/{total_trials}: "
                f"{model_name} - Configuration {config_number}"
            )
            print("=" * 65)

            print("Parameters:", config)

            estimator = clone(base_estimator)
            estimator.set_params(**config)

            # Each configuration gets its own MLflow run.
            with mlflow.start_run(run_name=run_name):

                result = evaluate_time_series_cv(
                    model_name=model_name,
                    estimator=estimator,
                    X=X_train,
                    y=y_train,
                    categorical_features=categorical_features,
                    numerical_features=numerical_features,
                    n_splits=n_splits,
                )

                log_trial_results(
                    model_name=model_name,
                    trial_number=trial_number,
                    config_number=config_number,
                    config=config,
                    estimator=estimator,
                    result=result,
                    training_samples=len(X_train),
                    feature_count=len(X_train.columns),
                    n_splits=n_splits,
                )

            print(f"MLflow run completed: {run_name}")

            config_json = json.dumps(
                config,
                sort_keys=True,
            )

            summary = result["summary"].copy()

            summary["trial"] = trial_number
            summary["configuration"] = config_json

            fold_results = result["fold_results"].copy()

            fold_results["trial"] = trial_number
            fold_results["configuration"] = config_json

            all_summaries.append(summary)
            all_fold_results.append(fold_results)

            # Preserve incremental CSV reporting.
            summary_df = pd.DataFrame(all_summaries)

            fold_df = pd.concat(
                all_fold_results,
                ignore_index=True,
            )

            summary_df = summary_df.sort_values(
                "mean_pr_auc",
                ascending=False,
            )

            summary_df.to_csv(
                REPORT_DIR / "tuning_results.csv",
                index=False,
            )

            fold_df.to_csv(
                REPORT_DIR / "tuning_fold_results.csv",
                index=False,
            )

    print("\n" + "=" * 65)
    print("HYPERPARAMETER TUNING RESULTS")
    print("=" * 65)

    print(
        summary_df[
            [
                "trial",
                "model",
                "mean_pr_auc",
                "std_pr_auc",
                "mean_roc_auc",
                "mean_recall",
                "mean_f1",
                "configuration",
            ]
        ].to_string(index=False)
    )

    print("\nBest configuration:")
    print(summary_df.iloc[0].to_string())

    print("\nReports saved to:")
    print(REPORT_DIR)

    print("\nMLflow experiment:")
    print(MLFLOW_EXPERIMENT_NAME)

    return summary_df


if __name__ == "__main__":
    run_hyperparameter_tuning()
