# AAPL Price Direction Model Card

## Model overview

- **Model:** Random Forest
- **Experiment:** `random_forest_seed_42`
- **Asset:** AAPL
- **Problem:** Binary classification of next open-to-open price direction.
- **Validation log loss:** 0.692623

## Intended uses

- Educational study of time-series classification.
- Comparing model families and validation results.
- Practicing model explainability and reproducible experiment tracking.
- Demonstrating responsible model documentation.

## Out-of-scope uses

- Autonomous trading or automated order execution.
- Personalized investment recommendations.
- Guaranteeing future stock-price direction or returns.
- Using the model as the sole basis for investment decisions.

## Evaluation

### Test metrics

- **log_loss:** 0.695442
- **brier_score:** 0.251135
- **accuracy:** 0.502439
- **balanced_accuracy:** 0.498412
- **precision:** 0.566820
- **recall:** 0.527897
- **f1:** 0.546667
- **roc_auc:** 0.501394

### Prevalence baseline

- **log_loss:** 0.684907
- **brier_score:** 0.245888

## Explainability

Permutation importance was measured on the validation set. Individual and grouped importance were examined. These values measure predictive reliance, not causation.

## Temporal robustness

Three expanding-window Random Forest evaluations were used to examine changes in predictive performance and feature importance over time.

## Limitations and risks

- The model uses historical AAPL daily data only.
- Historical relationships may not persist in future market conditions.
- The dataset does not represent other stocks or asset classes.
- The target is price direction, not the size of a price movement.
- The model does not include transaction costs, slippage, taxes, or execution constraints.
- The model has not been validated through live trading or paper trading.
- The historical test period has been examined in earlier project experiments and is not a pristine untouched future period.
- Permutation importance measures predictive reliance, not causation.
- Correlated features can distort or distribute feature-importance estimates.
- The experiment uses a limited set of model families and hyperparameters.
- Reproducibility may vary across software and hardware environments.

## Reproducibility

- Dataset SHA-256: `94283c49d944aba2d1b3083755a555b52c567be9d940f07cebef49c3b1a0485b`
- Python: `3.14.6`
- Scikit-learn: `1.9.1`
- Seeds: `[21, 42, 84]`
- Same-seed reproducibility check: passed
- Saved-model reload check: passed

## Feature list

- `return_1d`
- `return_2d`
- `return_5d`
- `volatility_5d`
- `volatility_20d`
- `sma_5_ratio`
- `sma_20_ratio`
- `intraday_range`
- `volume_change`
- `volume_ratio`
