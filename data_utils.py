from __future__ import annotations

"""Data loading, split configuration, and evaluation utilities.

This module is intentionally dependency-light and reusable across methods.
It handles CSV ingestion, return engineering, date splits, and tracking metrics.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitConfig:
    """Date boundaries for train, validation, and holdout windows."""

    train_start: str = "2020-01-01"
    train_end: str = "2023-12-31"
    validation_start: str = "2024-01-01"
    validation_end: str = "2025-06-30"
    holdout_start: str = "2025-07-01"
    holdout_end: str = "2025-12-31"


def _load_single_ticker(csv_path: Path) -> pd.Series:
    """Load one ticker CSV as a clean Date-indexed price series."""

    df = pd.read_csv(csv_path)
    if "Date" not in df.columns:
        raise ValueError(f"Missing Date column in {csv_path}")

    price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
    if price_col not in df.columns:
        raise ValueError(f"Missing Close/Adj Close in {csv_path}")

    out = (
        df[["Date", price_col]]
        .rename(columns={price_col: "price"})
        .assign(Date=lambda x: pd.to_datetime(x["Date"]))
        .sort_values("Date")
        .drop_duplicates(subset=["Date"])
        .set_index("Date")["price"]
    )
    return out.astype(float)


def load_price_matrix(data_dir: Path, benchmark_ticker: str = "^GSPC") -> Tuple[pd.DataFrame, pd.Series]:
    """Load all ticker prices and return (constituent_price_df, benchmark_series)."""

    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    stock_series: Dict[str, pd.Series] = {}
    benchmark_prices: pd.Series | None = None

    for csv_file in csv_files:
        ticker = csv_file.stem
        if ticker == "sp500_tickers_cache":
            continue

        series = _load_single_ticker(csv_file)
        if ticker == benchmark_ticker:
            benchmark_prices = series
        else:
            stock_series[ticker] = series

    if benchmark_prices is None:
        raise FileNotFoundError(f"Benchmark file for {benchmark_ticker} not found in {data_dir}")

    stocks_df = pd.DataFrame(stock_series).sort_index()
    benchmark_prices = benchmark_prices.sort_index()
    return stocks_df, benchmark_prices


def prices_to_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Convert prices to simple daily returns and sanitize inf values."""

    returns = prices.pct_change().replace([np.inf, -np.inf], np.nan)
    return returns


def prepare_return_matrix(
    data_dir: Path,
    split_cfg: SplitConfig,
    benchmark_ticker: str = "^GSPC",
    max_missing_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Create aligned return matrix X and benchmark vector y for modeling.

    Workflow:
    - load raw prices,
    - convert to daily returns,
    - clip to assignment window,
    - drop sparse tickers,
    - keep fully observed dates for stable optimization.
    """

    stocks_px, bench_px = load_price_matrix(data_dir=data_dir, benchmark_ticker=benchmark_ticker)

    stock_ret = prices_to_returns(stocks_px)
    bench_ret = prices_to_returns(bench_px)

    start = pd.Timestamp(split_cfg.train_start)
    end = pd.Timestamp(split_cfg.holdout_end)

    stock_ret = stock_ret.loc[start:end]
    bench_ret = bench_ret.loc[start:end]

    missing_ratio = stock_ret.isna().mean()
    keep_cols = missing_ratio[missing_ratio <= max_missing_ratio].index.tolist()
    stock_ret = stock_ret[keep_cols]

    merged = stock_ret.join(bench_ret.rename("benchmark"), how="inner")
    merged = merged.dropna(subset=["benchmark"])

    # Restrict to dates where all selected stocks are available for stable optimization.
    merged = merged.dropna(axis=0, how="any")

    y = merged.pop("benchmark")
    X = merged
    return X, y


def split_by_dates(
    X: pd.DataFrame,
    y: pd.Series,
    split_cfg: SplitConfig,
) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
    """Split X and y into train/validation/holdout datasets by date ranges."""

    out: Dict[str, Tuple[pd.DataFrame, pd.Series]] = {}

    date_windows = {
        "train": (split_cfg.train_start, split_cfg.train_end),
        "validation": (split_cfg.validation_start, split_cfg.validation_end),
        "holdout": (split_cfg.holdout_start, split_cfg.holdout_end),
    }

    for name, (start, end) in date_windows.items():
        mask = (X.index >= pd.Timestamp(start)) & (X.index <= pd.Timestamp(end))
        out[name] = (X.loc[mask].copy(), y.loc[mask].copy())

    return out


def tracking_error(active_returns: pd.Series) -> float:
    """Annualized tracking error from daily active returns."""

    return float(active_returns.std(ddof=1) * np.sqrt(252))


def annualized_return(returns: pd.Series) -> float:
    """Annualize a simple return series using a 252-trading-day convention."""

    compounded = (1.0 + returns).prod()
    n = len(returns)
    if n == 0:
        return np.nan
    return float(compounded ** (252.0 / n) - 1.0)


def correlation(a: pd.Series, b: pd.Series) -> float:
    """Compute Pearson correlation between two aligned return series."""

    if len(a) < 2:
        return np.nan
    return float(np.corrcoef(a.values, b.values)[0, 1])


def compute_metrics(portfolio_returns: pd.Series, benchmark_returns: pd.Series) -> Dict[str, float]:
    """Compute core replication metrics used in validation and holdout reports."""

    aligned = pd.concat(
        [portfolio_returns.rename("p"), benchmark_returns.rename("b")], axis=1
    ).dropna()
    active = aligned["p"] - aligned["b"]

    return {
        "tracking_error": tracking_error(active),
        "correlation": correlation(aligned["p"], aligned["b"]),
        "cumulative_active_return": float((1.0 + active).prod() - 1.0),
        "mean_active_return_annualized": float(active.mean() * 252.0),
        "annualized_portfolio_return": annualized_return(aligned["p"]),
        "annualized_benchmark_return": annualized_return(aligned["b"]),
        "active_return_std_daily": float(active.std(ddof=1)),
    }


def portfolio_returns(X: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Project stock returns X onto portfolio weights to get daily portfolio returns."""

    w = weights.reindex(X.columns).fillna(0.0)
    return (X * w).sum(axis=1)


def normalize_nonnegative_weights(weights: pd.Series, eps: float = 1e-12) -> pd.Series:
    """Clip negatives and normalize to sum to 1 for long-only portfolios."""

    clipped = weights.clip(lower=0.0)
    total = clipped.sum()
    if total <= eps:
        return clipped
    return clipped / total
