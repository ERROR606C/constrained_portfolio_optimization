"""Shared diagnostics: rollout + risk-adjusted return metrics.

One source of truth for the numbers reported in the training-diagnostics
notebook (`09_*`) and the standalone Kalman / constraint trial pipeline
(`diag_pipeline.py`), so a metric means the same thing everywhere.

Each training episode is `EPISODE_LEN = 252` trading days ~= one year, so the
per-episode cumulative return is already an *annual* return and the cross-episode
mean / std / Sharpe are annual figures (no extra annualization).

`return_metrics` reports BOTH:
    * geometric mean  exp(mean(log(1+r))) - 1   -- the typical/compounding outcome
    * arithmetic mean mean(r)                    -- the expectation (Sharpe numerator)
    * vol             std(r, ddof=1)
    * sharpe          (arithmetic_mean - rf) / vol  -- EXCESS over the risk-free rate

The Sharpe always nets the risk-free rate. For the fully-deployed constrained
family (||w||_1 = 1) the book earns no cash leg, so the excess Sharpe directly
answers "does this beat just holding T-bills?". For the partial / leverage
families (||w||_1 <= 1) the agent can park the residual in the risk-free asset,
so the same excess Sharpe is the fair risk-adjusted score there too.
"""

from __future__ import annotations

import numpy as np


def return_metrics(cumret, *, rf: float = 0.05) -> dict:
    """Risk-adjusted metrics from an array of per-episode simple returns.

    `cumret` is the per-episode cumulative *simple* return (exp(sum log r) - 1),
    one value per episode. `rf` is the annual risk-free rate (episode ~= 1 yr).
    """
    cumret = np.asarray(cumret, dtype=float)
    finite = cumret[np.isfinite(cumret)]
    if finite.size == 0:
        return dict(geo_mean=float("nan"), arith_mean=float("nan"),
                    vol=float("nan"), sharpe=float("nan"), median=float("nan"),
                    worst=float("nan"), best=float("nan"), n=0,
                    any_nonfinite=bool(cumret.size > 0))
    # geometric mean via log-space (guard against r <= -1, i.e. total wipeout)
    safe = np.clip(finite, -0.999999, None)
    geo = float(np.exp(np.log1p(safe).mean()) - 1.0)
    arith = float(finite.mean())
    vol = float(finite.std(ddof=1)) if finite.size > 1 else 0.0
    sharpe = float((arith - rf) / vol) if vol > 1e-12 else float("nan")
    return dict(
        geo_mean=geo, arith_mean=arith, vol=vol, sharpe=sharpe,
        median=float(np.median(finite)),
        worst=float(finite.min()), best=float(finite.max()),
        n=int(finite.size), any_nonfinite=bool(finite.size != cumret.size),
    )


def rollout(agent, env_fn, *, n_ep: int = 200, seed0: int = 20_000,
            max_steps: int = 300, collect_paths: int = 0) -> dict:
    """Roll a trained agent over `n_ep` fresh episodes from `env_fn`.

    Records the things that expose pathologies: per-episode cumulative return,
    blow-up (ruin) rate, gross exposure, cash weight, worst single-step return.
    Deterministic policy; fresh seed per episode so the eval set is a clean draw
    from the (training) distribution.

    All return/Sharpe metrics are computed from the realized per-step book P&L
    (`info['risky_pnl'] + info['cash_pnl']`), NOT from the training reward. The
    reward may be a non-return signal -- e.g. the differential Sharpe ratio -- so
    accumulating it and exponentiating (`exp(sum reward) - 1`) would be nonsense
    (a sum of Sharpe increments blows up under exp). Decoupling the metric from
    the reward keeps `log` / `dsr` / `pnl` runs directly comparable. We fall back
    to the raw reward only if the P&L keys are absent (older envs).
    """
    env = env_fn()
    rets, blow, gross, cashw, step_r, paths = [], 0, [], [], [], []
    for k in range(n_ep):
        obs, _ = env.reset(seed=seed0 + k)
        tot, ruined, eq = 0.0, False, [0.0]
        for _ in range(max_steps):
            a, _ = agent.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            # realized per-step LOG return of the book, from P&L not reward
            if "risky_pnl" in info:
                step_ret = float(info["risky_pnl"]) + float(info.get("cash_pnl", 0.0))
                logret = float(np.log(max(1.0 + step_ret, 1e-12)))
            else:
                logret = float(r)
            tot += logret
            gross.append(info.get("gross_exposure", np.nan))
            cashw.append(info.get("cash_weight", np.nan))
            step_r.append(logret)
            eq.append(tot)
            if info.get("ruined"):
                ruined = True
            if term or trunc:
                break
        rets.append(tot)
        blow += int(ruined)
        if k < collect_paths:
            paths.append(np.array(eq))
    rets = np.asarray(rets, dtype=float)
    cumret = np.exp(rets) - 1.0
    return dict(
        rets=rets, cumret=cumret,
        blow_rate=blow / max(n_ep, 1),
        mean_gross=float(np.nanmean(gross)) if gross else float("nan"),
        mean_cash=float(np.nanmean(cashw)) if cashw else float("nan"),
        min_step_r=float(np.min(step_r)) if step_r else float("nan"),
        gross=np.asarray(gross), cash=np.asarray(cashw),
        step_r=np.asarray(step_r), paths=paths,
    )


def annualized_daily_sharpe(step_r, *, rf: float = 0.05, nw_lags: int = 21,
                            ppy: int = 252) -> float:
    """Annualized Sharpe from per-STEP returns, Newey-West corrected.

    The cross-episode annual Sharpe in `return_metrics` uses only ~n_ep samples
    and is very noisy (SE ~ sqrt(1/n_ep)). This uses every step (~n_ep * episode
    length), so its standard error is ~sqrt(episode_len)x smaller -- the metric
    with the power to resolve small differences between configs.

    Caveat: daily P&L of a mean-reversion strategy is autocorrelated, so a naive
    sqrt(ppy) annualization OVERSTATES. We correct the long-run variance with a
    Newey-West (Bartlett) kernel over `nw_lags`. `step_r` is pooled across
    episodes, so a few lag products straddle episode boundaries (small bias at
    n_ep>>1). `rf` is the annual rate, converted to a per-step log drift.
    """
    if step_r is None:
        return float("nan")
    r = np.asarray(step_r, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < ppy:
        return float("nan")
    rf_step = np.log1p(rf) / ppy
    x = r - rf_step
    mu = float(x.mean())
    n = x.size
    xc = x - mu
    lrv = float(np.dot(xc, xc) / n)            # gamma_0
    L = min(int(nw_lags), n - 1)
    for lag in range(1, L + 1):
        cov = float(np.dot(xc[lag:], xc[:-lag]) / n)
        lrv += 2.0 * (1.0 - lag / (L + 1)) * cov   # Bartlett weight
    if not np.isfinite(lrv) or lrv <= 1e-18:
        return float("nan")
    return float(mu * np.sqrt(ppy) / np.sqrt(lrv))


def summarize(res: dict, *, rf: float = 0.05) -> dict:
    """Merge `return_metrics(res['cumret'])` with the rollout health fields."""
    m = return_metrics(res["cumret"], rf=rf)
    m.update(
        blow_rate=res["blow_rate"], mean_gross=res["mean_gross"],
        mean_cash=res["mean_cash"], min_step_r=res["min_step_r"],
        sharpe_daily=annualized_daily_sharpe(res.get("step_r"), rf=rf),
    )
    return m


# Row order / labels for a tidy comparison table (notebook + CLI share this).
METRIC_ROWS = [
    ("arith_mean", "mean ann. return"),
    ("geo_mean", "geom. ann. return"),
    ("vol", "ann. volatility"),
    ("sharpe", "Sharpe (excess rf)"),
    ("sharpe_daily", "Sharpe (daily, NW)"),
    ("median", "median return"),
    ("worst", "worst episode"),
    ("best", "best episode"),
    ("blow_rate", "blow-up rate"),
    ("mean_gross", "mean gross"),
    ("mean_cash", "mean cash weight"),
    ("min_step_r", "worst step logret"),
    ("any_nonfinite", "any non-finite"),
]


def metrics_table(named_metrics: dict, *, rounded: int = 4):
    """Build a pandas DataFrame: rows = METRIC_ROWS, columns = config names."""
    import pandas as pd

    data = {
        name: [m.get(key) for key, _ in METRIC_ROWS]
        for name, m in named_metrics.items()
    }
    df = pd.DataFrame(data, index=[label for _, label in METRIC_ROWS])
    return df.round(rounded)
