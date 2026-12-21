
from src.models.train import (
    load_data,
    prepare_features,
)

from src.models.advanced.models import get_model_candidates

from src.models.advanced.cross_validation import (
    evaluate_time_series_cv,
)


def main():
    train_df, _ = load_data()

    (
        X_train,
        _,
        y_train,
        _,
        categorical,
        numerical,
    ) = prepare_features(train_df, train_df)

    models = get_model_candidates()

    result = evaluate_time_series_cv(
        model_name="logistic_regression",
        estimator=models["logistic_regression"],
        X=X_train,
        y=y_train,
        categorical_features=categorical,
        numerical_features=numerical,
        n_splits=5,
    )

    print("\nFINAL RESULT:")
    print(result["summary"])


if __name__ == "__main__":
    main()
