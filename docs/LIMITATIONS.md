# Stock Prediction Lab – Limitations

## 1. Market uncertainty

Financial markets are affected by economic conditions,
company announcements, investor behavior, geopolitical events,
and other factors that cannot be fully represented by
historical price features.

## 2. Historical data limitations

The project focuses on historical AAPL daily market data.
Results from one company and one historical period may not
generalize to other companies, markets, or future periods.

## 3. Classification limitations

The model estimates a price-direction class. It does not
directly establish the size of a future price movement or
whether a trade would be profitable.

## 4. Model probability limitations

Predicted probabilities are model estimates. They may be
miscalibrated and should not be treated as guaranteed
probabilities of future market outcomes.

## 5. Backtesting limitations

Historical backtesting can be affected by assumptions about
execution, transaction costs, slippage, liquidity, and
position sizing. A historical result does not guarantee
live trading performance.

## 6. Data and feature limitations

The model depends on the quality, availability, and consistency
of historical data and engineered features. Missing values,
corporate actions, and changes in market behavior can affect
inference.

## 7. Model drift

Relationships learned from historical data may change over
time. The current application does not establish a complete
production model-monitoring and automatic retraining system.

## 8. Deployment scope

The Streamlit application is a demonstration interface.
It is not a high-availability financial service or a
broker-connected execution platform.

## Intended use

Educational exploration, model evaluation, explainability,
and portfolio demonstration only.

This project does not provide investment advice or a
recommendation to buy or sell securities.
