
**Project:** Olist Delivery Risk Prediction MLOps
**Audit date:** 21 December 2026

## 1. Scope

The advanced modeling work focuses on four priorities:

1. Feature engineering
2. Ensemble learning
3. Hyperparameter tuning
4. Time-series cross-validation

All experiments are tracked in MLflow under the `olist-advanced-modeling` experiment.

The advanced work is experimental. It does not automatically replace the existing production model, API, Feast configuration, or registered model versions.

## 2. Dataset and Evaluation Strategy

The processed dataset contains 96,470 orders, divided chronologically:

| Split | Rows | Delayed rate |
|---|---:|---:|
| Training | 67,529 | 9.03% |
| Validation | 14,470 | 5.34% |
| Test | 14,471 | 6.61% |

The primary evaluation metric is PR-AUC because delayed orders are the minority class. ROC-AUC, precision, recall and F1-score are also recorded.

Time-series cross-validation uses expanding training windows. Preprocessing is fitted independently within each fold.

The final test set is kept separate from hyperparameter selection and experimental model development.

## 3. Feature Engineering

The existing baseline uses eight model features:

- purchase_month
- purchase_day_of_week
- purchase_hour
- estimated_lead_days
- item_count
- total_price
- total_freight_value
- customer_state

An experimental feature-engineering study evaluated 11 additional transformations, producing a 19-feature candidate set.

### Findings

The engineered feature set produced a small improvement for Logistic Regression during cross-validation:

| Metric | Baseline | Engineered |
|---|---:|---:|
| Mean PR-AUC | 0.179186 | 0.179542 |
| PR-AUC standard deviation | 0.098956 | 0.107882 |

The PR-AUC improvement was very small and variability increased. Validation results also did not show consistent improvement across models.

**Decision:** Retain the existing eight-feature baseline. The expanded feature set remains experimental and is not promoted to the production pipeline.

Feature availability assumptions are documented separately in [Feature Availability and Data Leakage Assessment](feature_availability.md).

## 4. Model Candidates and Cross-Validation

Six model candidates were evaluated:

- Logistic Regression
- Random Forest
- Extra Trees
- Gradient Boosting
- HistGradientBoosting
- XGBoost

Five-fold chronological cross-validation produced the following results:

| Model | Mean PR-AUC | PR-AUC std |
|---|---:|---:|
| Logistic Regression | 0.178799 | 0.097517 |
| Random Forest | 0.146383 | 0.087161 |
| Extra Trees | 0.133022 | 0.080980 |
| Gradient Boosting | 0.172846 | 0.111747 |
| HistGradientBoosting | 0.165683 | 0.101579 |
| XGBoost | 0.177531 | 0.111285 |

Logistic Regression and XGBoost were close in mean PR-AUC. The results do not establish a statistically significant difference between them.

### Cross-validation safeguards

The implementation in `src/models/advanced/cross_validation.py`:

- Uses `TimeSeriesSplit`.
- Clones estimators for independent folds.
- Fits preprocessing separately inside each fold.
- Calculates XGBoost `scale_pos_weight` using only fold training labels.
- Calculates balanced sample weights for Gradient Boosting and HistGradientBoosting using only fold training labels.
- Rejects folds without both target classes.
- Records fold-level and aggregate metrics.

## 5. Ensemble Learning

Three ensemble approaches were evaluated:

- Weighted soft voting
- Equal-weight soft voting
- Stacking with Logistic Regression as the meta-model

### Cross-validation results

| Ensemble | Mean PR-AUC | PR-AUC std |
|---|---:|---:|
| Weighted voting | 0.186136 | 0.112276 |
| Equal voting | 0.185663 | 0.113100 |
| Stacking | 0.181648 | 0.108143 |

Weighted voting achieved the highest mean PR-AUC, but its improvement over equal voting was very small. The selected weights should therefore be treated as experimental rather than proven optimal.

Stacking achieved higher recall in the reported cross-validation results but did not achieve the highest PR-AUC.

### Validation results

| Model | PR-AUC | ROC-AUC |
|---|---:|---:|
| Weighted voting | 0.137900 | 0.730686 |
| Logistic Regression | 0.137313 | 0.749754 |
| Stacking | 0.137240 | 0.729816 |
| Equal voting | 0.135008 | 0.726362 |

The validation results show that the ensemble methods do not dominate every metric.

**Decision:** Keep the ensemble approaches as experimental candidates. Do not assume that the highest cross-validation PR-AUC establishes a production winner.

## 6. Hyperparameter Tuning

A controlled search evaluated 15 configurations:

| Model | Configurations |
|---|---:|
| Logistic Regression | 5 |
| XGBoost | 5 |
| Gradient Boosting | 5 |
| **Total** | **15** |

Each configuration was evaluated using five-fold chronological cross-validation and logged as an individual MLflow run.

### Leading configurations

| Model | Configuration | Mean PR-AUC |
|---|---|---:|
| Logistic Regression | C=0.1, lbfgs | 0.179186 |
| XGBoost | 200 estimators, depth 3, learning rate 0.05, subsample 0.8, column sample 0.8 | 0.179118 |
| Gradient Boosting | Best evaluated configuration | 0.176922 |

The top Logistic Regression and XGBoost configurations differ by approximately 0.000068 mean PR-AUC. This difference is negligible for practical selection without further statistical evidence.

The same cross-validation folds were used to compare configurations, so some selection optimism is possible. Validation evaluation remains important. The held-out test set must not be used to select hyperparameters.

## 7. Additional Diagnostic Investigations

Three diagnostic scripts were also developed:

- `phase12_analysis.py`: test prediction error analysis and drift investigation.
- `phase13_calibration.py`: validation probability-calibration diagnostics.
- `phase14_robustness.py`: validation segment and threshold sensitivity analysis.

These investigations were diagnostic only. They did not retrain or replace the registered production model, and they did not modify the deployed API or Feast configuration.

The test-set analysis was kept separate from model selection.

## 8. MLflow Tracking

Tracking URI:

```text
sqlite:///mlflow.db
```

Advanced experiment: `olist-advanced-modeling`

Latest MLflow audit:

| Status | Runs |
|---|---:|
| FINISHED | 50 |
| FAILED | 0 |

The original experiment `olist-delivery-risk` is separate from the advanced experiment.

### Registered model

- Model: `olist-delivery-risk-classifier`
- Version 1: READY
- Version 2: READY

Advanced experiments do not automatically promote a candidate into the registered model.

## 9. Automated Testing

The final local test verification on 21 December 2026 produced:

| Test environment | Result |
|---|---:|
| Main test suite, excluding Feast-specific tests | 68 passed |
| Feast CI and historical feature tests | 2 passed |
| **Total** | **70 passed** |

Dedicated advanced-modeling tests cover:

- Ensemble configuration and orchestration.
- Hyperparameter configuration, trial execution and MLflow logging.
- Cross-validation metrics, expanding windows, fold-specific preprocessing, class balancing and invalid-fold handling.

The main suite reported 12 dependency deprecation warnings. No test failures occurred.

## 10. Current Status and Boundaries

The four advanced-modeling priorities have been audited and tested.

The work preserves the existing production training workflow, API, Feast integration, model registry and monitoring implementation.

No advanced candidate should be treated as a production replacement without a separate, explicitly approved evaluation and promotion process.
