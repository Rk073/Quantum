from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_returns_cov(n_assets: int = 6, seed: int | None = 42):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0.12, 0.05, size=n_assets)
    A = rng.normal(size=(n_assets, n_assets))
    cov = A @ A.T
    # Scale covariance to reasonable annualized vol levels
    cov = cov / np.max(np.diag(cov)) * 0.20**2
    return mu, cov


def compute_returns_and_cov(prices: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rets = prices.pct_change().dropna(how="any")
    mu = rets.mean().to_numpy() * 252.0
    cov = (rets.cov().to_numpy()) * 252.0
    return rets.to_numpy(), mu, cov


def fetch_prices_yf(tickers: list[str], period: str = "3y", interval: str = "1d") -> pd.DataFrame | None:
    try:
        import yfinance as yf
    except Exception:
        return None

    try:
        data = yf.download(tickers, period=period, interval=interval, auto_adjust=True, threads=False)
        if isinstance(data, pd.DataFrame) and isinstance(data.columns, pd.MultiIndex):
            level0 = set(data.columns.get_level_values(0))
            price_key = "Adj Close" if "Adj Close" in level0 else ("Close" if "Close" in level0 else None)
            if price_key is None:
                return None
            prices = data[price_key]
        elif isinstance(data, pd.DataFrame):
            if "Adj Close" in data.columns:
                prices = data["Adj Close"]
            elif "Close" in data.columns:
                prices = data["Close"]
            else:
                return None
        else:
            return None
        prices = prices.dropna(how="any")
        if prices.shape[0] < 30:
            return None
        return prices
    except Exception:
        return None


def get_returns_covariance(
    tickers: list[str] | None = None,
    period: str = "3y",
    interval: str = "1d",
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Fetch historical data (if possible) and compute annualized returns and covariance.

    Falls back to synthetic data if download fails or is unavailable.
    """
    if tickers is None:
        tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"]

    prices = fetch_prices_yf(tickers, period=period, interval=interval)
    if prices is not None:
        returns, mu, cov = compute_returns_and_cov(prices)
        cols = list(prices.columns)
        return cols, returns, mu, cov

    # Fallback synthetic
    mu, cov = synthetic_returns_cov(n_assets=len(tickers))
    # create synthetic daily returns matching mu, cov roughly
    n = len(tickers)
    T = 252 * 3
    rng = np.random.default_rng(42)
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(n))
    daily_mu = mu / 252.0
    daily = rng.normal(size=(T, n)) @ L.T + daily_mu
    return tickers, daily, mu, cov
