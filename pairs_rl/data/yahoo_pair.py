"""YFinance-backed cointegrated pair with Johansen-fit hedge ratio.

Pipeline:
    1. Download daily close prices for the two tickers from Yahoo Finance.
    2. Fit the cointegration vector via the Johansen test on log-prices.
       The cointegration relation is normalised so that
            spread = log(P_A) - beta * log(P_B)
    3. Pre-compute the rolling features the env consumes:
            z_score      = 50d standardisation of the spread
            dz           = z_score velocity (first difference)
            spread_vol   = 50d rolling std of the spread
    4. The env iterates one step at a time. With random_start=False (default)
       it starts at the burn-in index; with random_start=True every reset()
       picks a fresh random start so the agent sees many different windows
       of history during training.

Process-level cache:
    The output of _prepare() (prices, beta, features) is cached in a
    module-level dict keyed by (tickers, start, end, zscore_window, beta).
    A SubprocVecEnv worker that instantiates many envs over the same window
    pays the data-load + Johansen + rolling-stats cost only once.

External deps (yfinance, statsmodels) are imported lazily.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .market_data import MarketData, MarketStep


# Module-level cache. Shared across all instances *within a process*.
# Read-only after first write — reset() never mutates these arrays.
_PREPARED_CACHE: dict = {}


def fit_johansen_beta(log_a: np.ndarray, log_b: np.ndarray) -> float:
    """Return beta so that spread = log_a - beta * log_b is stationary."""
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    data = np.column_stack([log_a, log_b])
    res = coint_johansen(data, det_order=0, k_ar_diff=1)
    v = res.evec[:, 0]
    return float(-v[1] / v[0])


class YFinanceCointegratedPair(MarketData):
    """Cointegrated-pair MarketData backed by Yahoo Finance + Johansen.

    Important: if you split your data into train and test windows, fit beta
    on the training instance and pass it explicitly to the test instance
    (beta=train_pair.beta) to avoid look-ahead bias.
    """

    n_legs: int = 2

    def __init__(
        self,
        tickers=("PSX", "MPC"),
        start="2018-01-01",
        end="2024-01-01",
        zscore_window=50,
        cache_dir=None,
        beta=None,
        random_start: bool = False,
        min_episode_steps: int = 100,
        random_start_seed=None,
    ):
        self.tickers = tuple(tickers)
        self.start = start
        self.end = end
        self.zscore_window = int(zscore_window)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._user_beta = beta

        self.random_start = bool(random_start)
        self.min_episode_steps = int(min_episode_steps)
        self._start_rng = np.random.default_rng(random_start_seed)

        # filled lazily by _prepare
        self._prepared = False
        self._t = 0
        self._burn_in = self.zscore_window
        self._prices = None
        self._dates = None
        self._features = None
        self.beta = None

    # ----- MarketData API -------------------------------------------------

    @property
    def feature_keys(self):
        return ("z_score", "dz", "spread_vol", "spread", "log_a", "log_b")

    def reset(self, seed=None):
        self._prepare()
        if seed is not None:
            self._start_rng = np.random.default_rng(seed)
        if self.random_start:
            latest = self._n_steps - 1 - self.min_episode_steps
            if latest > self._burn_in:
                self._t = int(self._start_rng.integers(self._burn_in, latest + 1))
            else:
                self._t = self._burn_in
        else:
            self._t = self._burn_in
        return self._snapshot()

    def step(self):
        self._prepare()
        if self._t >= self._n_steps - 1:
            return self._snapshot()
        self._t += 1
        return self._snapshot()

    # ----- Implementation -------------------------------------------------

    @property
    def _n_steps(self):
        assert self._prices is not None
        return self._prices.shape[0]

    def _cache_key(self):
        return (
            self.tickers, self.start, self.end,
            self.zscore_window, self._user_beta,
        )

    def _load_prices(self):
        cache_path = None
        if self.cache_dir is not None:
            tag = "_".join(self.tickers)
            cache_path = self.cache_dir / f"{tag}_{self.start}_{self.end}.parquet"
            if cache_path.exists():
                return pd.read_parquet(cache_path)

        import yfinance as yf

        raw = yf.download(
            list(self.tickers),
            start=self.start, end=self.end,
            progress=False, auto_adjust=False,
        )
        if isinstance(raw.columns, pd.MultiIndex):
            if "Adj Close" in raw.columns.get_level_values(0):
                close = raw["Adj Close"]
            else:
                close = raw["Close"]
        else:
            close = raw[["Adj Close" if "Adj Close" in raw.columns else "Close"]]
        close = close[list(self.tickers)].dropna()
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            close.to_parquet(cache_path)
        return close

    def _prepare(self):
        if self._prepared:
            return
        # Check process-level cache first.
        key = self._cache_key()
        if key in _PREPARED_CACHE:
            cached = _PREPARED_CACHE[key]
            self.beta = cached["beta"]
            self._prices = cached["prices"]
            self._dates = cached["dates"]
            self._features = cached["features"]
            self._burn_in = cached["burn_in"]
            self._prepared = True
            return

        prices_df = self._load_prices()
        prices = prices_df.values.astype(np.float64)
        log_prices = np.log(prices)

        if self._user_beta is None:
            beta = fit_johansen_beta(log_prices[:, 0], log_prices[:, 1])
        else:
            beta = float(self._user_beta)

        spread = log_prices[:, 0] - beta * log_prices[:, 1]

        w = self.zscore_window
        spread_s = pd.Series(spread)
        roll_mean = spread_s.rolling(window=w, min_periods=w).mean().to_numpy()
        roll_std = spread_s.rolling(window=w, min_periods=w).std(ddof=0).to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (spread - roll_mean) / np.where(roll_std > 1e-12, roll_std, np.nan)
        dz = np.zeros_like(z)
        dz[1:] = np.diff(z)

        features = {
            "z_score": np.nan_to_num(z, nan=0.0),
            "dz": np.nan_to_num(dz, nan=0.0),
            "spread_vol": np.nan_to_num(roll_std, nan=0.0),
            "spread": spread,
            "log_a": log_prices[:, 0],
            "log_b": log_prices[:, 1],
        }

        self.beta = beta
        self._prices = prices
        self._dates = prices_df.index
        self._features = features
        self._burn_in = w
        self._prepared = True

        # Populate the cache (shared by ref — never mutate).
        _PREPARED_CACHE[key] = {
            "beta": beta,
            "prices": prices,
            "dates": prices_df.index,
            "features": features,
            "burn_in": w,
        }

    def _snapshot(self):
        assert self._prices is not None and self._features is not None
        t = self._t
        prices = self._prices[t].copy()
        features = {k: float(v[t]) for k, v in self._features.items()}
        done = t >= self._n_steps - 1
        return MarketStep(prices=prices, features=features, done=done)


def clear_prepared_cache():
    """Drop the process-level cache (mainly useful in tests)."""
    _PREPARED_CACHE.clear()
