"""Generate recursive closing-price forecasts from a saved LSTM and scaler."""
from __future__ import annotations
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.train_lstm import load_closing_prices


def forecast(model_path: str, scaler_path: str, data_path: str, steps: int, output: str, lookback: int = 60) -> pd.DataFrame:
    if steps < 1:
        raise ValueError("steps must be at least 1")
    model_file, scaler_file = Path(model_path), Path(scaler_path)
    if not model_file.is_file() or not scaler_file.is_file():
        raise FileNotFoundError("Model/scaler artifact not found. Run src.train_lstm first.")

    prices = load_closing_prices(data_path)
    try:
        from tensorflow.keras.models import load_model
    except ImportError as exc:
        raise ImportError("TensorFlow is required for inference. Install requirements.txt.") from exc
    model = load_model(model_file)
    scaler = joblib.load(scaler_file)
    if len(prices) < lookback:
        raise ValueError(f"Need at least {lookback} historical observations")
    window = scaler.transform(prices.to_numpy(dtype="float32").reshape(-1, 1))[-lookback:].reshape(1, lookback, 1)
    forecasts = []
    for _ in range(steps):
        next_scaled = float(model.predict(window, verbose=0)[0, 0])
        forecasts.append(next_scaled)
        window = np.concatenate([window[:, 1:, :], np.array(next_scaled, dtype="float32").reshape(1, 1, 1)], axis=1)

    predicted_prices = scaler.inverse_transform(np.asarray(forecasts).reshape(-1, 1)).ravel()
    result = pd.DataFrame({
        "forecast_step": np.arange(1, steps + 1),
        "forecast_price": predicted_prices,
    })
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/ntt_lstm.keras")
    parser.add_argument("--scaler", default="models/target_scaler.joblib")
    parser.add_argument("--data", default="data/stock_price.xlsx")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--lookback", type=int, default=60)
    parser.add_argument("--output", default="reports/forecast.csv")
    args = parser.parse_args()
    result = forecast(args.model, args.scaler, args.data, args.steps, args.output, args.lookback)
    print(result.to_string(index=False))
    print(f"\nSaved forecast to {args.output}")

if __name__ == "__main__":
    main()
