import numpy as np
import pandas as pd
import pytest
from src.train_lstm import make_sequences, load_closing_prices


def test_make_sequences_shapes():
    x, y = make_sequences(np.arange(8, dtype="float32"), lookback=3)
    assert x.shape == (5, 3, 1)
    assert y.shape == (5,)
    np.testing.assert_array_equal(y, np.array([3, 4, 5, 6, 7], dtype="float32"))


def test_make_sequences_rejects_short_input():
    with pytest.raises(ValueError):
        make_sequences(np.array([1.0, 2.0]), lookback=2)


def test_loader_sorts_dates_and_drops_invalid_rows(tmp_path):
    file_path = tmp_path / "prices.csv"
    pd.DataFrame({
        "Date": ["2024-01-03", "2024-01-01", "bad"],
        "Closing Price": [103, 101, 999],
    }).to_csv(file_path, index=False)
    # Loader intentionally requires a minimum history length.
    frame = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=120).astype(str),
        "Closing Price": np.arange(100, 220),
    })
    frame.iloc[0, 0] = "bad"
    frame.to_csv(file_path, index=False)
    series = load_closing_prices(file_path)
    assert series.index.is_monotonic_increasing
    assert len(series) == 119
