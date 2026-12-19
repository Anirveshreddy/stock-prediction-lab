# Week 11 Capstone: Explainability and Reproducibility

## Objective

Build and document a reproducible AAPL price-direction classification experiment.

## Selected model

- Model: Random Forest
- Run ID: `random_forest_seed_42`
- Seed: 42
- Validation log loss: 0.692623

## Test evaluation

| Metric | Value |
|---|---:|
| log_loss | 0.695442 |
| brier_score | 0.251135 |
| accuracy | 0.502439 |
| balanced_accuracy | 0.498412 |
| precision | 0.566820 |
| recall | 0.527897 |
| f1 | 0.546667 |
| roc_auc | 0.501394 |

## Prevalence baseline

| Metric | Value |
|---|---:|
| log_loss | 0.684907 |
| brier_score | 0.245888 |

## Leading validation features

- sma_20_ratio
- return_5d
- sma_5_ratio
- volume_change
- return_1d

## Leading feature groups

- Volatility
- Price and volume activity
- Moving averages

## Temporal stability

The model was evaluated over three expanding training windows. The final 20% of the dataset was excluded from this temporal analysis.



## Reproducibility

- Dataset SHA-256: `94283c49d944aba2d1b3083755a555b52c567be9d940f07cebef49c3b1a0485b`
- Same-seed model comparison: passed
- Saved-model reload verification: passed
- Experiment seeds: [21, 42, 84]

## Limitations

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

## Generated artifacts

- Model: `c:\Users\padam\stock-prediction-lab\models\week11_day7_best_explainable_model.joblib`
- Model card: `c:\Users\padam\stock-prediction-lab\docs\model_cards\aapl_week11_day7_capstone_model_card.md`
- Model card JSON: `c:\Users\padam\stock-prediction-lab\docs\model_cards\aapl_week11_day7_capstone_model_card.json`
- Summary JSON: `c:\Users\padam\stock-prediction-lab\reports\week11_day7_capstone_summary.json`
