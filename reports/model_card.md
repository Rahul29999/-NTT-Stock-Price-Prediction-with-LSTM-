# Model Card — NTT Closing-Price LSTM

## Summary
A univariate LSTM maps the previous 60 closing-price observations to the next closing-price estimate. The supplied reproducible training script uses a chronological holdout and fits MinMax scaling on the training segment only.

## Intended use
Educational experimentation, time-series modeling practice, and research into historical stock-price sequences.

## Not intended for
Automated trading, investment decisions, portfolio allocation, financial advice, or claims of guaranteed future performance.

## Source notebook results
- 9,202 observations in the workbook examined by the notebook.
- Original LSTM architecture: LSTM(50, return_sequences=True) → LSTM(50) → Dense(25) → Dense(1).
- Original fit: 10 epochs, batch size 1, Adam, MSE.
- Original reported RMSE: 3.09398 price units.
- Important qualification: original code fits the scaler to the full series and evaluates on the same sequences used for training. This is an in-sample reconstruction metric, not a reliable out-of-sample estimate.
- Classical-regression R² values in the notebook come from synthetic generated data, not the NTT dataset.

## Evaluation in supplied pipeline
Run `python -m src.train_lstm ...` to create `reports/metrics.json` and `reports/holdout_predictions.csv`. Those outputs are data-dependent and intentionally not pre-filled. Compare the result against simple baselines and use walk-forward validation before interpreting it.

## Limitations
- Univariate input excludes market, macroeconomic, corporate-action, and news context.
- Recursive forecasts can accumulate errors.
- No confidence intervals or calibrated uncertainty estimates are provided.
- The notebook's generated 30-day dates are calendar-day steps, not exchange trading sessions.
- No live feed, API serving, drift detection, alerting, or deployment infrastructure is included.

## Ethical and financial considerations
Stock prices are noisy and affected by events not represented in this model. Forecasts are uncertain. Do not treat model output as a recommendation or as a substitute for qualified financial advice.
