"""Utilities for collecting Bitcoin market data."""

import yfinance as yf
import pandas as pd
from pathlib import Path

# Project directories
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)

# Dataset configuration
TICKER = "BTC-USD"
START_DATE = "2018-01-01"

print("Downloading Bitcoin historical data...")

# Download daily historical data
btc = yf.download(
    TICKER,
    start=START_DATE,
    interval="1d",
    auto_adjust=True,
    progress=False
)

# Validate download
if btc.empty:
    raise ValueError("Dataset download failed. Check your internet connection.")

# Handle newer yfinance MultiIndex columns
if isinstance(btc.columns, pd.MultiIndex):
    btc.columns = btc.columns.get_level_values(0)

# Clean column names
btc.columns = [str(col).lower() for col in btc.columns]

# Keep required financial variables
required_columns = ["open", "high", "low", "close", "volume"]
btc = btc[required_columns].copy()

# Handle missing observations
btc = btc.dropna()

# Sort chronologically
btc = btc.sort_index()

# Save original historical dataset
output_file = RAW_DIR / "bitcoin_historical.csv"
btc.to_csv(output_file)

# Dataset summary
print("\nDownload successful!")
print("Dataset shape:", btc.shape)
print("Start date:", btc.index.min())
print("End date:", btc.index.max())

print("\nFirst five observations:")
print(btc.head())

print("\nStatistical summary:")
print(btc.describe())

print("\nSaved at:", output_file)
