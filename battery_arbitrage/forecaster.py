"""
IEX Day-Ahead Market (DAM) Hourly Price Forecaster (`battery_arbitrage/forecaster.py`):
  - Generates realistic 90-day IEX DAM hourly prices (₹/MWh) with solar duck-curve & evening peaks
  - Trains `HistGradientBoostingRegressor` on Days 1–60 and evaluates RMSE & MAPE on Days 61–90
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error


def generate_iex_dam_data(days: int = 90, seed: int = 42) -> pd.DataFrame:
    """Simulate realistic hourly IEX Day-Ahead Market clearing prices (₹/MWh)."""
    rng = np.random.default_rng(seed)
    hours = days * 24
    timestamps = pd.date_range("2026-09-01", periods=hours, freq="h")

    hour = timestamps.hour.to_numpy()
    dow = timestamps.dayofweek.to_numpy()
    is_weekend = (dow >= 5).astype(float)

    # Indian grid duck-curve profile: cheap solar midday (11-15h), sharp evening peak (18-22h)
    base = 3400.0
    morning_ramp = 900.0 * np.exp(-0.5 * ((hour - 9.0) / 1.8) ** 2)
    solar_dip = -1450.0 * np.exp(-0.5 * ((hour - 13.0) / 1.7) ** 2)
    evening_peak = 3100.0 * np.exp(-0.5 * ((hour - 20.0) / 1.8) ** 2)
    weekend_effect = -420.0 * is_weekend

    # Autocorrelated weather/demand regime + occasional scarcity spikes
    regime = np.zeros(hours)
    for t in range(1, hours):
        regime[t] = 0.92 * regime[t - 1] + rng.normal(0, 140)
    spikes = rng.choice([0.0, 1800.0], size=hours, p=[0.985, 0.015]) * (hour >= 17)
    noise = rng.normal(0, 180, size=hours)

    price = np.clip(
        base + morning_ramp + solar_dip + evening_peak + weekend_effect + regime + spikes + noise,
        800.0,
        10000.0,
    )
    return pd.DataFrame({"timestamp": timestamps, "price_inr_mwh": np.round(price, 2)})


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    hr = out["timestamp"].dt.hour
    out["hour_sin"] = np.sin(2 * np.pi * hr / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hr / 24.0)
    out["is_weekend"] = (out["timestamp"].dt.dayofweek >= 5).astype(float)
    out["lag_24"] = out["price_inr_mwh"].shift(24)
    out["lag_48"] = out["price_inr_mwh"].shift(48)
    out["lag_168"] = out["price_inr_mwh"].shift(168)
    out["rolling_mean_24"] = out["price_inr_mwh"].shift(24).rolling(24).mean()
    return out.dropna().reset_index(drop=True)


def train_and_forecast(days: int = 90, test_days: int = 30) -> tuple[pd.DataFrame, dict[str, float]]:
    raw = generate_iex_dam_data(days=days)
    feat_df = build_features(raw)

    feature_cols = ["hour_sin", "hour_cos", "is_weekend", "lag_24", "lag_48", "lag_168", "rolling_mean_24"]
    split_idx = len(feat_df) - (test_days * 24)
    train_df = feat_df.iloc[:split_idx]
    test_df = feat_df.iloc[split_idx:].copy()

    model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_depth=5, random_state=42)
    model.fit(train_df[feature_cols], train_df["price_inr_mwh"])

    preds = model.predict(test_df[feature_cols])
    test_df["forecast_inr_mwh"] = np.round(preds, 2)

    rmse = float(root_mean_squared_error(test_df["price_inr_mwh"], test_df["forecast_inr_mwh"]))
    mape = float(mean_absolute_percentage_error(test_df["price_inr_mwh"], test_df["forecast_inr_mwh"]) * 100.0)
    return test_df, {"rmse_inr_mwh": round(rmse, 2), "mape_pct": round(mape, 2)}
