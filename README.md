<div align="center">

# NTT Stock Price Prediction with LSTM

**Time-Series Forecasting · Exploratory Data Analysis · Deep Learning · Reproducible ML**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![scikit--learn](https://img.shields.io/badge/scikit--learn-modeling-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-data%20analysis-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Status](https://img.shields.io/badge/Status-research%20prototype-blue)]()

*A reproducible research project for analyzing historical NTT stock prices and generating a recursive 30-step LSTM forecast.*

</div>

---

## Project Overview

This project explores historical NTT stock-price data and evaluates a Long Short-Term Memory (LSTM) neural network for sequence-based price forecasting. The workflow covers dataset inspection, exploratory data analysis (EDA), feature and target inspection, a comparison of classical regression estimators, LSTM sequence construction, model training, evaluation, and recursive multi-step forecasting.

The original notebook reports an LSTM **in-sample reconstruction RMSE of approximately 3.094 price units** and generates a recursive 30-step forecast. The notebook also contains a separate classical-regression experiment on randomly generated synthetic data; those R² scores are not NTT-stock benchmark results and are identified separately below.

> **Scope and usage:** This repository is a research/learning prototype, not a validated financial product or investment signal. Forecasts are model outputs, not guarantees or recommendations.

## Key Results

### LSTM experiment on the NTT closing-price series

| Item | Reported result |
|---|---:|
| Dataset observations | 9,202 rows |
| Dataset columns | 7 |
| Historical date coverage | 12 February 1987 – 1 August 2024 |
| Input lookback window | 60 observations |
| LSTM architecture | 50 → 50 LSTM units, Dense(25), Dense(1) |
| Training epochs | 10 |
| Batch size | 1 |
| Optimizer / loss | Adam / Mean Squared Error |
| Final training loss | 1.0089 × 10⁻⁴ (scaled target space) |
| Reported RMSE | 3.09398 price units |
| Recursive forecast horizon | 30 steps |
| First / final forecast values | 178.97072 → 102.04060 |

The forecast values above are copied from the saved notebook output. The notebook creates 30 consecutive calendar dates for plotting; these should not be interpreted as an exchange trading calendar. No uncertainty interval is produced.

### Classical regression experiment — separate synthetic-data benchmark

The notebook creates a synthetic dataset with `x ~ Uniform(0, 10)` and `y = 2.5x + noise`, then trains eight regressors on that synthetic sample. The reported R² scores are therefore **not computed on NTT stock data**.

| Model | Reported synthetic-data R² |
|---|---:|
| Linear Regression | 95.46% |
| Gradient Boosting | 95.05% |
| CatBoost | 94.97% |
| AdaBoost | 94.78% |
| Random Forest | 94.67% |
| K-Neighbors Regressor | 93.80% |
| Decision Tree | 93.74% |
| Support Vector Regressor | 93.59% |

These values are retained for faithful documentation of the notebook, not as evidence of NTT forecasting accuracy.

## Technical Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly Express |
| Classical ML | scikit-learn, CatBoost |
| Deep learning | TensorFlow / Keras (LSTM) |
| Data source format | Excel (`.xlsx`) |
| Experiment environment | Jupyter Notebook / Kaggle-compatible workflow |

## Repository Structure

```text
.
├── README.md
├── ntt-stock-price-prediction-using-lstm-model.ipynb
├── requirements.txt
├── .gitignore
├── LICENSE
├── data/
│   └── README.md                 # Dataset placement and provenance notes
├── models/
│   └── .gitkeep                 # Saved model artifacts (not committed by default)
├── reports/
│   └── model_card.md             # Metrics, intended use, limitations
├── src/
│   ├── __init__.py
│   ├── train_lstm.py              # Reproducible chronological LSTM pipeline
│   └── predict.py                 # Load model and generate recursive forecasts
└── tests/
    └── test_pipeline.py           # Lightweight pipeline tests
```

## Dataset

The notebook reads an Excel file named `stock_price.xlsx` with the following columns:

| Column | Description |
|---|---|
| `Date` | Observation date |
| `Closing Price` | Daily closing price; LSTM target series |
| `Opening Price` | Opening price |
| `High Price` | Daily high |
| `Low Price` | Daily low |
| `Volume` | Trading volume (stored as text in the inspected notebook) |
| `Percentage Change` | Percentage-change field included in the workbook |

The notebook reports **9,202 observations**, no null values in the inspected columns, and date coverage from **1987-02-12 through 2024-08-01**. The original notebook references a Kaggle input location:

```text
/kaggle/input/ntt-stock-price-prediction/stock_price.xlsx
```

For local execution, place the licensed/source dataset at `data/stock_price.xlsx` or pass its path through `--data`. The dataset itself is not included in this repository by default. Add dataset attribution, source URL, and license terms to `data/README.md` before redistributing it.

## Methodology

### 1. Data inspection and EDA

- Load the Excel dataset and inspect its dimensions, column types, descriptive statistics, and missing values.
- Visualize feature distributions and correlations.
- Inspect the historical closing-price series before sequence modeling.

### 2. LSTM sequence preparation

- Parse dates and sort observations in ascending chronological order.
- Use the closing-price series as the univariate forecasting target.
- Fit the MinMax scaler on the training period only in the reproducible pipeline.
- Construct rolling sequences with a 60-observation lookback window.

### 3. Model architecture

```text
60 historical closing prices
           │
           ▼
     LSTM(50, return_sequences=True)
           │
           ▼
             LSTM(50)
           │
           ▼
          Dense(25)
           │
           ▼
           Dense(1)
           │
           ▼
    Next-step closing-price estimate
```

The original notebook trains this architecture for 10 epochs with batch size 1, Adam optimization, and mean squared error loss. The additional `src/` pipeline supplied with this repository uses a chronological holdout and training-only scaling so that its evaluation protocol is more appropriate for time-series work. Its metrics must be generated by running the script on the dataset; they are not pre-claimed here.

### 4. Evaluation and forecasting

- Report RMSE in the original price scale after inverse transformation.
- Preserve chronological ordering for the holdout evaluation.
- Generate multi-step predictions recursively: each predicted value is appended to the rolling input window to forecast the next step.
- Export the forecast as a CSV containing step numbers and forecast values.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Rahul29999/-NTT-Stock-Price-Prediction-with-LSTM-.git
cd -NTT-Stock-Price-Prediction-with-LSTM-
```

### 2. Create an environment and install dependencies

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Add the dataset

Place `stock_price.xlsx` in `data/`, or use the path to your own copy. Confirm that it contains a `Date` column and a `Closing Price` column.

### 4. Train and evaluate

```bash
python -m src.train_lstm --data data/stock_price.xlsx --output-dir models --report-dir reports
```

The script uses the final chronological portion of the data as a holdout set, fits preprocessing on the training data, reports holdout RMSE, saves the trained model and scaler, and writes a metrics JSON file.

### 5. Generate a recursive forecast

```bash
python -m src.predict --model models/ntt_lstm.keras --scaler models/target_scaler.joblib --data data/stock_price.xlsx --steps 30 --output reports/forecast.csv
```

### 6. Run tests

```bash
python -m pytest -q
```

### Run the original notebook

Open `ntt-stock-price-prediction-using-lstm-model.ipynb` in Jupyter or Kaggle. Update the dataset path in the notebook to match your environment before executing it.

## Reproducibility and Engineering Notes

- Random seeds are set in the supplied training pipeline.
- Train/test separation follows time order; random shuffling is not used for the LSTM holdout.
- The scaler is fit only on the training portion to reduce leakage.
- Model and preprocessing artifacts are saved separately.
- Metrics and forecasts are exported for review.
- Dataset provenance and redistribution rights should be documented before publishing the workbook.

## Limitations and Next Steps

The inspected notebook is exploratory and should not be described as a fully deployed production forecasting service. In particular:

1. The original LSTM scales the complete time series before constructing sequences and evaluates predictions on the same sequences used for fitting. Its RMSE of 3.09398 is therefore an **in-sample reconstruction metric**, not a chronological out-of-sample score.
2. The original notebook's classical-model comparison uses generated synthetic data. The R² values do not measure NTT stock performance.
3. The original tabular split is random, and the feature set contains a date field and a text-formatted volume field. A robust benchmark needs explicit date handling, volume parsing, leakage checks, and a time-aware split.
4. Recursive forecasts accumulate error and may drift. The displayed declining trajectory is a model output, not evidence that the market will decline.
5. No walk-forward validation, prediction intervals, transaction-cost analysis, live market-data ingestion, API service, monitoring, or deployment workflow is implemented in the original notebook.

Recommended next steps include walk-forward backtesting, naive and seasonal baselines, feature/target alignment checks, hyperparameter search on chronological folds, prediction intervals, model versioning, and monitoring before any real-world use.

## Responsible Use

This project is for educational and research purposes only. It does not provide financial advice, investment recommendations, or guaranteed future prices. Validate with current, properly licensed data and robust out-of-sample testing before relying on any forecast.

## License

See [`LICENSE`](LICENSE). Dataset rights remain with the dataset owner and may differ from the code license.

---

<div align="center">

**Built as a time-series forecasting and machine-learning project.**

</div>
