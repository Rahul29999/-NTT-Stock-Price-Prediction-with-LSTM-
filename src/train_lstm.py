"""Train and evaluate a univariate LSTM on chronological NTT closing prices."""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
try:
    import tensorflow as tf
except ImportError:  # Allows data utilities and tests to run without the optional DL runtime.
    tf = None
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler


def set_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if tf is not None:
        tf.random.set_seed(seed)


def load_closing_prices(path: str | Path) -> pd.Series:
    """Read, validate, de-duplicate, and chronologically order closing prices."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}. Supply --data with a valid XLSX/CSV path.")

    if path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(path)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError("Supported input formats are .xlsx, .xls, and .csv")

    required = {"Date", "Closing Price"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    frame = frame[["Date", "Closing Price"]].copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame["Closing Price"] = pd.to_numeric(frame["Closing Price"], errors="coerce")
    frame = frame.dropna(subset=["Date", "Closing Price"])
    frame = frame.drop_duplicates(subset="Date", keep="last").sort_values("Date")

    if len(frame) < 100:
        raise ValueError(f"At least 100 valid observations are required; found {len(frame)}.")
    if (frame["Closing Price"] <= 0).any():
        raise ValueError("Closing prices must be positive for this MinMax-scaled log-free pipeline.")

    return frame.set_index("Date")["Closing Price"].astype("float32")


def make_sequences(values: np.ndarray, lookback: int) -> Tuple[np.ndarray, np.ndarray]:
    """Create next-step sequences from a 1-D scaled series."""
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if len(values) <= lookback:
        raise ValueError("Not enough observations to build sequences")
    x = np.stack([values[i - lookback:i] for i in range(lookback, len(values))])
    y = values[lookback:]
    return x[..., np.newaxis].astype("float32"), y.astype("float32")


def build_model(lookback: int) -> tf.keras.Model:
    if tf is None:
        raise ImportError("TensorFlow is required to build/train the LSTM. Install requirements.txt.")
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Input
    model = Sequential([
        Input(shape=(lookback, 1)),
        LSTM(50, return_sequences=True),
        LSTM(50),
        Dense(25, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def train(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    prices = load_closing_prices(args.data)
    split_index = int(len(prices) * (1.0 - args.test_size))
    if split_index <= args.lookback or len(prices) - split_index < 1:
        raise ValueError("Invalid chronological split/lookback combination")

    train_values = prices.iloc[:split_index].to_numpy(dtype="float32")
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_values.reshape(-1, 1)).ravel()
    # Include the preceding lookback observations as context for the holdout period.
    all_scaled = scaler.transform(prices.to_numpy(dtype="float32").reshape(-1, 1)).ravel()
    x_train, y_train = make_sequences(train_scaled, args.lookback)
    x_all, y_all = make_sequences(all_scaled, args.lookback)
    target_positions = np.arange(args.lookback, len(prices))
    train_mask = target_positions < split_index
    test_mask = target_positions >= split_index
    x_test, y_test = x_all[test_mask], y_all[test_mask]
    if len(x_test) == 0:
        raise ValueError("Holdout set is empty; increase dataset size or test_size")

    model = build_model(args.lookback)
    from tensorflow.keras.callbacks import EarlyStopping
    callbacks = [EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True)]
    history = model.fit(
        x_train, y_train,
        validation_split=args.validation_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=False,
        callbacks=callbacks,
        verbose=1,
    )

    pred_scaled = model.predict(x_test, verbose=0)
    y_true = scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
    y_pred = scaler.inverse_transform(pred_scaled).ravel()
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))

    output_dir = Path(args.output_dir)
    report_dir = Path(args.report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "ntt_lstm.keras"
    scaler_path = output_dir / "target_scaler.joblib"
    model.save(model_path)
    joblib.dump(scaler, scaler_path)

    metrics = {
        "experiment": "chronological_univariate_lstm",
        "observations": int(len(prices)),
        "start_date": prices.index.min().date().isoformat(),
        "end_date": prices.index.max().date().isoformat(),
        "lookback": args.lookback,
        "train_observations": int(split_index),
        "test_observations": int(len(x_test)),
        "test_size_fraction": args.test_size,
        "epochs_requested": args.epochs,
        "epochs_completed": len(history.history.get("loss", [])),
        "holdout_rmse_price_units": rmse,
        "holdout_mae_price_units": mae,
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "note": "Metrics are produced by this chronological holdout pipeline; do not compare directly with the original notebook's in-sample RMSE.",
    }
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    predictions = pd.DataFrame({
        "date": prices.index[target_positions[test_mask]],
        "actual_close": y_true,
        "predicted_close": y_pred,
    })
    predictions.to_csv(report_dir / "holdout_predictions.csv", index=False)
    print(json.dumps(metrics, indent=2))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/stock_price.xlsx", help="Path to source XLSX or CSV")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--lookback", type=int, default=60)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--validation-size", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0.05 <= args.test_size <= 0.5:
        parser.error("--test-size must be between 0.05 and 0.5")
    if not 0.05 <= args.validation_size <= 0.3:
        parser.error("--validation-size must be between 0.05 and 0.3")
    if args.lookback < 2 or args.epochs < 1 or args.batch_size < 1:
        parser.error("lookback, epochs, and batch-size must be positive (lookback >= 2)")
    return args


if __name__ == "__main__":
    train(parse_args())
