"""Calibrated, regime-switching synthetic cointegrated pair for training.

This is the *training* data source for the 3-tier evaluation protocol: calibrate
the data-generating process (DGP) once on a real train window, then draw a fresh
randomized market on every ``reset()`` so the agent trains across a distribution
of environments (domain randomization) instead of memorizing one path.

The DGP mirrors ``notebooks/07_synthetic_data.ipynb`` (validated against the real
PSX/MPC moments):

* spread : OU / AR(1),  ``s_t = theta*(1-phi) + phi*s_{t-1} + e_t``
* leg B  : random walk with drift -- the common stochastic trend, **calm-vol base**
* leg A  : ``log_a = beta*log_b + spread`` (cointegration identity; no blow-up)
* adversity : a learned 2-state (calm/turbulent) volatility regime scales the
  shocks of both the spread and leg B during clustered turbulent spells, and can
  damp mean reversion (``phi -> 1``) in turbulence.

``calibrate_pair_dgp`` fits all of this on the real train window (Johansen beta,
AR(1) spread, leg-B RW, threshold-labelled vol regime) and returns a plain dict
of floats (picklable / JSON-able) so ``SubprocVecEnv`` workers can rebuild the
generator from primitives. ``SyntheticRegimePair`` consumes that dict.

GARCH(1,1) was tested as the volatility mechanism and rejected: it absorbs the
crash into its conditional variance and under-fits the break-driven tail (see the
notebook's section 5b). The learned threshold regime is used instead.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .market_data import MarketData, MarketStep


# ---------------------------------------------------------------------------
# Calibration: fit the DGP on a real train window -> picklable dict of floats
# ---------------------------------------------------------------------------


def _fit_ar1(s: np.ndarray) -> tuple[float, float, float]:
    """OLS fit of ``s_t = c + phi*s_{t-1} + e``; return (phi, c, resid_std)."""
    x, y = s[:-1], s[1:]
    phi, c = np.polyfit(x, y, 1)
    resid = y - (phi * x + c)
    return float(phi), float(c), float(resid.std(ddof=2))


def _spells(mask: np.ndarray) -> np.ndarray:
    """Lengths of contiguous True runs in a boolean mask."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def _fit_ar1_masked(s: np.ndarray, mask: np.ndarray) -> float:
    """AR(1) phi using only consecutive day-pairs that are BOTH inside ``mask``."""
    sel = mask[:-1] & mask[1:]
    if sel.sum() < 10:
        return float("nan")
    phi_, _ = np.polyfit(s[:-1][sel], s[1:][sel], 1)
    return float(phi_)


def _excess_kurtosis(x: np.ndarray) -> float:
    """Excess (Fisher) kurtosis; 0 for a Gaussian. Used to fit the innovation dof."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 8:
        return 0.0
    m, sd = x.mean(), x.std()
    if sd < 1e-18:
        return 0.0
    return float(((x - m) ** 4).mean() / sd ** 4 - 3.0)


def _fit_t_dof(rb: np.ndarray, turb_mask: np.ndarray, vol_mult: float) -> float:
    """Fit the Student-t dof so the regime-mixture marginal kurtosis matches the real
    leg-B return kurtosis.

    The driver is a two-state scale mixture (calm scale ``sigma``, turbulent
    ``sigma*vol_mult``) of standardized t(nu) innovations, whose excess kurtosis is
        K = (3 + 6/(nu-4)) * R - 3,   R = (w_c + w_t m^4) / (w_c + w_t m^2)^2,
    with ``w_t`` the turbulent-day fraction and ``m = vol_mult`` (the regime mixing
    factor ``R >= 1`` already supplies kurtosis on its own). We invert this on the
    empirical leg-B kurtosis ``K`` and solve for ``nu``; floored at 4.5 (below 4 the
    kurtosis is infinite) and capped at 30 (effectively Gaussian). Fitting the *total*
    (not the calm-only) kurtosis is essential: the calm subset is thin-tailed by
    construction, so fitting to it would shrink the tails.
    """
    K = _excess_kurtosis(rb)
    if K <= 1e-6:
        return 30.0
    w_t = float(np.asarray(turb_mask, dtype=bool).mean())
    w_c = 1.0 - w_t
    m2 = float(vol_mult) ** 2
    R = (w_c + w_t * m2 * m2) / (w_c + w_t * m2) ** 2
    inner = (K + 3.0) / R - 3.0          # = 6/(nu-4); <=0 means the regime alone suffices
    if inner <= 1e-6:
        return 30.0
    return float(np.clip(4.0 + 6.0 / inner, 4.5, 30.0))


def calibrate_pair_dgp(
    *,
    tickers: tuple[str, str] = ("PSX", "MPC"),
    start: str = "2018-01-01",
    end: str = "2022-12-31",
    zscore_window: int = 50,
    cache_dir=None,
    vol_win: int = 21,
    vol_q: float = 0.80,
    beta_mode: str = "johansen",
    drift_terminal_std: float = 0.4,
) -> dict:
    """Fit the synthetic DGP on a real train window and return a dict of floats.

    The returned dict (``CAL``) is the single source of truth for the generator;
    it contains only primitives so it can be pickled to ``SubprocVecEnv`` workers
    or serialised to JSON for an experiment manifest.

    ``drift_terminal_std`` sets the per-realization drift jitter so that its
    *cumulative* (terminal) log-drift dispersion is ~that value -- this is the
    horizon-aware scaling that prevents legs from nuking/exploding (the per-day
    drift jitter is ``drift_terminal_std / n``).

    ``beta_mode`` selects the CENTER of the hedge ratio (the value the true
    ``beta_t`` path oscillates around, what ``frozen`` freezes on, and the
    ``kalman`` warm-start). A pair has two distinct betas (see notebook 10):

        "johansen" : the cointegrating (levels) vector that makes the spread
                     stationary -- the SIGNAL beta. Default; back-compatible.
        "returns"  : OLS slope of leg-A on leg-B *daily returns* -- the HEDGE
                     beta that actually neutralizes daily market exposure.

    For PSX/MPC these differ (~0.36 vs ~0.76): the levels beta is a poor hedge,
    so a ``frozen`` agent pinned to it carries residual exposure regardless of
    drift. Either way the spread/OU moments below are calibrated from the
    cointegration (johansen) decomposition -- only the hedge CENTER changes.
    """
    from .yahoo_pair import YFinanceCointegratedPair

    pair = YFinanceCointegratedPair(
        tickers=tickers, start=start, end=end,
        zscore_window=zscore_window, cache_dir=cache_dir,
    )
    pair.reset()
    real_spread = np.asarray(pair._features["spread"], dtype=float)
    real_log_b = np.asarray(pair._features["log_b"], dtype=float)
    real_log_a = np.asarray(pair._features["log_a"], dtype=float)
    n_days = len(real_spread)

    # --- spread: OU / AR(1) ------------------------------------------------
    phi, c, resid_std = _fit_ar1(real_spread)
    theta = c / (1.0 - phi)
    half_life = float(np.log(2) / (-np.log(phi)))

    # --- leg B: random-walk driver ----------------------------------------
    rb = np.diff(real_log_b)
    drift_b = float(rb.mean())

    # --- learn the calm/turbulent vol regime (rolling-vol threshold) -------
    roll_vol = pd.Series(rb).rolling(vol_win).std().to_numpy()
    thr = np.nanpercentile(roll_vol, 100 * vol_q)
    turb = np.zeros(n_days, dtype=bool)
    turb[1:] = roll_vol > thr  # rb is a diff -> align to spread index
    calm_ret, turb_ret = rb[~turb[1:]], rb[turb[1:]]
    vol_mult = float(turb_ret.std() / calm_ret.std())
    sigma_b = float(calm_ret.std())  # base vol = CALM regime; x vol_mult on turb
    # Innovation fatness: fit the Student-t dof so the regime-mixture kurtosis matches
    # the real leg-B kurtosis, instead of a fixed nu=6.
    t_df = _fit_t_dof(rb, turb[1:], vol_mult)

    spells = _spells(turb)
    p_exit = float(1.0 / spells.mean()) if len(spells) else 0.1  # 1 / mean spell
    entries = int((np.diff(turb.astype(int)) == 1).sum())
    p_enter = float(entries / max((~turb).sum(), 1))  # calm -> turbulent rate

    phi_calm = _fit_ar1_masked(real_spread, ~turb)
    phi_turb = _fit_ar1_masked(real_spread, turb)
    revert_damp = (1.0 - phi_turb) / (1.0 - phi_calm)
    revert_damp = float(np.clip(revert_damp, 0.0, 1.0)) if np.isfinite(revert_damp) else 1.0

    # --- hedge-ratio center (signal=johansen levels, hedge=returns OLS) -----
    # The synthetic leg A is built as log_a = beta_center*log_b + s, so the spread
    # MEAN must be the intercept of the SAME decomposition, theta =
    # mean(log_a - beta_center*log_b). The johansen fit above gives theta for the
    # 0.36 decomposition; in returns mode (beta_center ~0.73) we must re-center
    # theta to mean(log_a - 0.73*log_b), else the leg-A LEVEL is inflated by
    # (beta_returns - beta_johansen)*mean(log_b) and leg B looks systematically
    # low. Only the level/mean shifts -- the OU DYNAMICS (phi, resid_std,
    # half_life) stay johansen-calibrated (the stationary tradeable signal), and
    # z-scores are rolling-demeaned so the agent is unaffected.
    beta_johansen = float(pair.beta)
    if beta_mode == "returns":
        ra_, rb_ = np.diff(real_log_a), np.diff(real_log_b)
        beta_center = float(np.dot(ra_, rb_) / np.dot(rb_, rb_))
        theta = float((real_log_a - beta_center * real_log_b).mean())
        c = theta * (1.0 - phi)  # keep johansen phi; reset intercept to new mean
    elif beta_mode == "johansen":
        beta_center = beta_johansen
    else:
        raise ValueError(
            f"beta_mode must be 'johansen' or 'returns', got {beta_mode!r}"
        )

    return dict(
        phi=phi, c=c, theta=theta, resid_std=resid_std, half_life=half_life,
        drift_b=drift_b, sigma_b=sigma_b, beta=beta_center, n=int(n_days),
        log_b0=float(real_log_b[0]), vol_mult=vol_mult, p_enter=p_enter,
        p_exit=p_exit, revert_damp=revert_damp, t_df=t_df,
        drift_jit=float(drift_terminal_std / n_days),
        beta_mode=beta_mode, beta_johansen=beta_johansen,
    )


# ---------------------------------------------------------------------------
# Generator: one CAL dict -> one fresh (optionally randomized) market path
# ---------------------------------------------------------------------------


def _innov(rng, size, fat_tails, t_df):
    """Unit-variance innovations: normal, or Student-t rescaled to var=1."""
    if fat_tails:
        z = rng.standard_t(t_df, size=size)
        return z * np.sqrt((t_df - 2.0) / t_df)
    return rng.standard_normal(size=size)


def _vol_regime(rng, n, p_enter, p_exit):
    """2-state Markov vol regime -> boolean 'turbulent' mask. Low p_exit makes
    turbulent days CLUSTER, which is what produces fat tails + crises."""
    turb = np.zeros(n, dtype=bool)
    state = False
    for t in range(n):
        state = (not (rng.random() < p_exit)) if state else (rng.random() < p_enter)
        turb[t] = state
    return turb


def _kalman_hedge_ratio(
    log_a: np.ndarray,
    log_b: np.ndarray,
    *,
    delta: float = 1e-3,
    obs_var: float = 4e-4,
    beta0: float = 1.0,
) -> np.ndarray:
    """Causal Kalman estimate of a time-varying hedge ratio, in RETURN space.

    The cointegration is built in returns -- ``r_a_t = beta_t * r_b_t + ds_t`` --
    so the hedge ratio is the regression slope of leg-A returns on leg-B returns,
    with the spread increment ``ds_t`` acting as observation noise. A *levels*
    regression of ``log_a`` on ``log_b`` is ill-posed here (it conflates the slope
    with the integrated spread and is badly biased), so the filter runs on returns.

    State = scalar ``beta_t`` (random walk); observation ``r_a_t = r_b_t * beta_t
    + noise``. Returns the filtered ``beta_hat_t`` per step (length ``n``), strictly
    causal: the estimate at ``t`` uses only returns up to ``t``. Warm-started at
    ``beta0`` (the calibrated constant the agent would otherwise freeze on).

    ``delta`` is the agility knob (process noise ``W = delta/(1-delta)``): small ->
    slow, smooth beta; large -> reactive. ``obs_var`` is the measurement noise
    ``R`` (~ the variance of the spread increment ``ds_t``).
    """
    n = len(log_a)
    beta_hat = np.full(n, float(beta0), dtype=float)
    r_a = np.diff(log_a)
    r_b = np.diff(log_b)
    beta = float(beta0)
    P = 1.0                                       # state variance
    W = float(delta) / (1.0 - float(delta))       # process noise
    R = float(obs_var)                            # observation noise
    for t in range(len(r_a)):
        H = r_b[t]
        P = P + W                                 # predict (random walk)
        e = r_a[t] - H * beta                     # innovation (prior -> causal)
        S = H * P * H + R                         # innovation variance
        K = P * H / S                             # Kalman gain
        beta = beta + K * e                       # update
        P = P - K * H * P
        beta_hat[t + 1] = beta                    # r index t -> price index t+1
    return beta_hat


def _rolling_ols_hedge_ratio(
    log_a: np.ndarray,
    log_b: np.ndarray,
    *,
    window: int = 126,
    beta0: float = 1.0,
) -> np.ndarray:
    """Causal trailing-window OLS hedge ratio, in RETURN space.

    This is the *exact* estimator validated against the real PSX/MPC history
    (notebook 10 / the long-history scan): a no-intercept OLS slope of leg-A on
    leg-B daily returns over a trailing ``window`` of days,
    ``beta_hat_t = sum(r_a r_b) / sum(r_b r_b)`` over the last ``window`` returns.
    It is the rolling analogue of the Kalman filter -- same observation model
    (``r_a = beta_t r_b + noise``), but a flat trailing window instead of an
    exponential-ish recursive gain. Strictly causal: the estimate at price index
    ``t`` uses only returns up to ``t``. Warm-started at ``beta0`` while the
    window fills (the warm-up pre-roll lets it converge before trading begins).

    Returned length is ``len(log_a)`` aligned to the price index (estimate at
    ``t`` is the slope of returns up to ``t``), matching ``_kalman_hedge_ratio``.
    """
    n = len(log_a)
    beta_hat = np.full(n, float(beta0), dtype=float)
    r_a = np.diff(log_a)
    r_b = np.diff(log_b)
    m = len(r_a)
    if m == 0:
        return beta_hat
    cp = np.concatenate([[0.0], np.cumsum(r_a * r_b)])
    cs = np.concatenate([[0.0], np.cumsum(r_b * r_b)])
    t_idx = np.arange(m)
    lo = np.maximum(0, t_idx - int(window) + 1)
    num = cp[t_idx + 1] - cp[lo]
    den = cs[t_idx + 1] - cs[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = np.where(den > 1e-12, num / den, np.nan)
    beta_hat[1:] = slope  # return index t -> price index t+1 (causal)
    # Forward-fill: hold the last valid slope across degenerate windows; leading
    # NaNs fall back to the warm-start beta0.
    prev = float(beta0)
    for i in range(n):
        if np.isnan(beta_hat[i]):
            beta_hat[i] = prev
        else:
            prev = beta_hat[i]
    return beta_hat


def simulate_pair(
    rng,
    cal: dict,
    *,
    randomize: bool = True,
    fat_tails: bool = True,
    t_df: float = 6.0,
    jitter: float = 0.30,
    n: Optional[int] = None,
    beta_drift: float = 0.0,
    beta_halflife: float = 250.0,
) -> dict:
    """Return one realization: dict with log_a, log_b, spread, turb, beta, beta_path.

    With ``randomize=True`` the per-realization parameters (mean-reversion speed,
    spread/leg vols, level, beta, regime intensity) are drawn around the CAL
    values -- this is the domain-randomization knob. Regime parameters default to
    the LEARNED values in CAL.

    The hedge ratio is static by default (``beta_drift=0``). With ``beta_drift>0``
    it follows a stationary OU / AR(1) process (Jostova-Philipov 2005) around the
    constant ``beta``:

        beta_t = beta + rho*(beta_{t-1} - beta) + eps,   eps ~ N(0, sig)

    with mean-reversion set by ``beta_halflife`` (days, rho = 0.5**(1/halflife))
    and stationary dispersion ``beta_drift * |beta|`` (so ``beta_drift`` reads as
    a fraction of the hedge ratio). Leg A is built in RETURN space, so the
    construction reduces EXACTLY to the static build ``log_a = beta*log_b + s``
    when ``beta_drift=0``. The beta innovations are drawn AFTER the spread/market
    innovations and skipped entirely when ``beta_drift=0``, so toggling drift
    leaves the spread and market paths byte-identical for a given seed.
    """
    n = int(cal["n"] if n is None else n)
    vol_mult, p_enter, p_exit = cal["vol_mult"], cal["p_enter"], cal["p_exit"]
    revert_damp = cal["revert_damp"]

    if randomize:
        hl = cal["half_life"] * rng.uniform(0.5, 2.0)  # half-life drives phi
        phi = 0.5 ** (1.0 / max(hl, 1.0))
        sd_s = cal["resid_std"] * np.exp(rng.normal(0.0, jitter))
        th = cal["theta"] + rng.normal(0.0, cal["resid_std"])
        sd_b = cal["sigma_b"] * np.exp(rng.normal(0.0, jitter))
        dr_b = cal["drift_b"] + rng.normal(0.0, cal["drift_jit"])
        beta = cal["beta"] * rng.uniform(1 - 0.2 * jitter, 1 + 0.2 * jitter)
        vmult = vol_mult * rng.uniform(0.8, 1.3)
    else:
        phi, sd_s, th = cal["phi"], cal["resid_std"], cal["theta"]
        sd_b, dr_b, beta, vmult = cal["sigma_b"], cal["drift_b"], cal["beta"], vol_mult

    # Volatility-clustering regime: turbulent spells scale vol up AND push phi->1
    # (reversion breaks down), so a crisis is high-vol + non-reverting at once.
    turb = _vol_regime(rng, n, p_enter, p_exit)
    m = np.where(turb, vmult, 1.0)
    phi_path = np.where(turb, 1.0 - (1.0 - phi) * revert_damp, phi)

    # OU/AR(1) spread with regime-scaled shocks.
    e_s = _innov(rng, n, fat_tails, t_df) * sd_s * m
    s = np.empty(n)
    s[0] = th
    for t in range(1, n):
        s[t] = th * (1.0 - phi_path[t]) + phi_path[t] * s[t - 1] + e_s[t]

    # Leg B is the random-walk driver (the common stochastic trend).
    r_b = _innov(rng, n, fat_tails, t_df) * sd_b * m + dr_b
    log_b = cal["log_b0"] + np.cumsum(r_b)

    # Hedge-ratio path. Static by default (beta_path == beta). With beta_drift>0
    # it follows a stationary OU / AR(1) process (Jostova-Philipov 2005)
    #   beta_t = beta + rho*(beta_{t-1} - beta) + eps,  eps ~ N(0, sig)
    # mean-reverting to the constant beta with half-life `beta_halflife` and
    # stationary dispersion `beta_drift*|beta|`. beta_0 is drawn from the
    # stationary law. These draws happen here, AFTER e_s/r_b, and are SKIPPED
    # entirely when beta_drift=0, so the static realization (and its RNG stream)
    # is byte-identical to before. No clamp: a Gaussian OU at this small
    # dispersion would need a ~15-sigma shock to flip sign.
    beta_path = np.full(n, beta, dtype=float)
    if beta_drift > 0.0:
        rho = 0.5 ** (1.0 / max(beta_halflife, 1.0))
        stat_sd = beta_drift * abs(beta)
        sig = stat_sd * np.sqrt(1.0 - rho ** 2)  # AR(1) innovation std
        eps_b = rng.normal(0.0, sig, size=n)
        beta_path[0] = beta + rng.normal(0.0, stat_sd)
        for t in range(1, n):
            beta_path[t] = beta + rho * (beta_path[t - 1] - beta) + eps_b[t]

    # Leg A in RETURN space: d log_a = beta_t * r_b + d spread. Anchored so it
    # reduces to log_a = beta*log_b + s when beta is constant. Building in returns
    # keeps the hedge error (beta_t - beta_hat)*r_b proportional to the market
    # RETURN (stationary) rather than the price LEVEL (a unit-root artifact of the
    # level build) -- so the observed spread stays well-behaved under drift.
    log_a = beta * cal["log_b0"] + np.cumsum(beta_path * r_b) + s
    return dict(log_a=log_a, log_b=log_b, spread=s, turb=turb,
                beta=float(beta), beta_path=beta_path)


# ---------------------------------------------------------------------------
# MarketData adapter: fresh randomized market per reset() (domain randomization)
# ---------------------------------------------------------------------------


class SyntheticRegimePair(MarketData):
    """Calibrated regime-switching cointegrated pair as a MarketData provider.

    Drop-in for ``YFinanceCointegratedPair`` (same feature keys + MarketStep
    contract), but every ``reset()`` draws a *fresh* randomized market. Features
    (``z_score``, ``dz``, ``spread_vol``) are computed with the identical causal
    rolling-window recipe used by the Yahoo pair, so the agent sees observations
    of the same shape and meaning.
    """

    n_legs: int = 2

    def __init__(
        self,
        cal: dict,
        *,
        zscore_window: int = 50,
        randomize: bool = True,
        fat_tails: bool = True,
        t_df: float = 6.0,
        jitter: float = 0.30,
        n_steps: Optional[int] = None,
        seed=None,
        beta_drift: float = 0.0,
        beta_halflife: float = 250.0,
        beta_hat: str = "oracle",
        kalman_delta: float = 1e-4,
        kalman_obs_var: float = 1e-3,
        ols_window: int = 126,
        warmup_steps: int = 0,
    ):
        if beta_hat not in ("oracle", "frozen", "kalman", "rolling_ols"):
            raise ValueError(
                "beta_hat must be 'oracle', 'frozen', 'kalman' or 'rolling_ols', "
                f"got {beta_hat!r}"
            )
        self.cal = dict(cal)
        self.zscore_window = int(zscore_window)
        self.randomize = bool(randomize)
        self.fat_tails = bool(fat_tails)
        self.t_df = float(t_df)
        self.jitter = float(jitter)
        self.beta_drift = float(beta_drift)
        self.beta_halflife = float(beta_halflife)
        self.beta_hat = str(beta_hat)
        self.kalman_delta = float(kalman_delta)
        self.kalman_obs_var = float(kalman_obs_var)
        self.ols_window = int(ols_window)
        self.warmup_steps = int(warmup_steps)
        self.n_steps = int(n_steps) if n_steps is not None else int(self.cal["n"])
        self._rng = np.random.default_rng(seed)

        self.beta = float(self.cal["beta"])
        # Trading starts after a pre-roll: the rolling z-score window PLUS an extra
        # `warmup_steps` so the online hedge estimator (kalman / rolling_ols) can
        # converge from its warm-start before the agent ever trades -- mirroring a
        # real deployment that warms up on years of history. Same path for every
        # beta_hat, so the ladder stays comparable.
        self._burn_in = self.zscore_window + self.warmup_steps
        self._t = 0
        self._features = None
        self._prices = None
        self._beta_path = None   # hedge ESTIMATE beta_hat path (what the env reads)
        self._beta_true = None   # DGP truth (diagnostics only; baked into prices)

    @property
    def feature_keys(self):
        return ("z_score", "dz", "spread_vol", "spread", "spread_latent",
                "log_a", "log_b")

    def _build_features(self, sim: dict) -> None:
        spread_latent, log_a, log_b = sim["spread"], sim["log_a"], sim["log_b"]
        beta_true = np.asarray(sim["beta_path"], dtype=float)
        beta_bar = float(sim["beta"])

        # The agent perceives the world through its HEDGE ESTIMATE beta_hat, NOT
        # the DGP truth (already baked into the prices). beta_hat drives BOTH the
        # observed spread the features key off AND the hedge weights (via
        # self.beta -> the env syncs the translator each step), so state and
        # position stay coherent.
        #   oracle: beta_hat = beta_true -> agent sees the latent signal s and
        #           hedges exactly; drift is invisible (upper-bound baseline).
        #   frozen: beta_hat = beta_bar  -> observed spread = s + cumulative
        #           hedge error sum((beta_t - beta_bar)*r_b); drift is felt.
        if self.beta_hat == "oracle":
            beta_hat = beta_true
            obs_spread = spread_latent
        elif self.beta_hat in ("kalman", "rolling_ols"):
            # Realistic online estimate of the time-varying hedge ratio from the
            # observed prices alone (warm-started at the calibrated constant). Two
            # flavours, same observation model (r_a = beta_t r_b + noise):
            #   kalman      -- recursive filter, agility set by kalman_delta.
            #   rolling_ols -- trailing-window OLS slope (the estimator validated
            #                  on the real PSX/MPC history in notebook 10).
            # The spread recipe is IDENTICAL to 'frozen' -- only beta_hat changes
            # (constant beta_bar -> time-varying beta_hat_t), so the ladder isolates
            # "what does estimating the hedge buy you" against the frozen baseline.
            if self.beta_hat == "kalman":
                beta_hat = _kalman_hedge_ratio(
                    log_a, log_b, delta=self.kalman_delta,
                    obs_var=self.kalman_obs_var, beta0=beta_bar,
                )
            else:
                beta_hat = _rolling_ols_hedge_ratio(
                    log_a, log_b, window=self.ols_window, beta0=beta_bar,
                )
            # Reconstruct the spread in RETURN space: s_hat_t = sum(r_a - beta_hat*r_b).
            # This only ever multiplies beta_hat by a per-step return, so estimator
            # jitter is NOT amplified by the price level (the level form
            # log_a - beta_hat_t*log_b multiplies the current estimate against the
            # whole cumulative log_b and wrecks the z-score). For a CONSTANT beta_hat
            # this is identical (post-mean-removal) to the 'frozen' level residual,
            # so the ladder still differs only in beta_hat.
            r_a = np.diff(log_a)
            r_b = np.diff(log_b)
            inc = r_a - beta_hat[1:] * r_b
            obs_spread = np.concatenate([[0.0], np.cumsum(inc)])
        else:  # "frozen"
            beta_hat = np.full_like(beta_true, beta_bar)
            obs_spread = log_a - beta_bar * log_b

        # Causal rolling z-score / vol of the OBSERVED spread (same recipe as the
        # Yahoo pair). Under drift the observed spread carries a slow wandering
        # hedge-error component -- the only footprint of beta drift the agent sees.
        w = self.zscore_window
        ss = pd.Series(obs_spread)
        roll_mean = ss.rolling(window=w, min_periods=w).mean().to_numpy()
        roll_std = ss.rolling(window=w, min_periods=w).std(ddof=0).to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (obs_spread - roll_mean) / np.where(roll_std > 1e-12, roll_std, np.nan)
        dz = np.zeros_like(z)
        dz[1:] = np.diff(z)

        self._features = {
            "z_score": np.nan_to_num(z, nan=0.0),
            "dz": np.nan_to_num(dz, nan=0.0),
            "spread_vol": np.nan_to_num(roll_std, nan=0.0),
            "spread": obs_spread,            # what the agent actually sees
            "spread_latent": spread_latent,  # the true mean-reverting signal s
            "log_a": log_a,
            "log_b": log_b,
        }
        self._prices = np.column_stack(
            [np.exp(log_a), np.exp(log_b)]
        ).astype(np.float64)
        # Per-step hedge ESTIMATE beta_hat_t; self.beta tracks the CURRENT step
        # (see _snapshot) so the hedged translator re-syncs to beta_hat each step.
        # The true drift lives only in the prices -- never exposed live.
        self._beta_path = beta_hat
        self._beta_true = beta_true
        self.beta = float(self._beta_path[self._burn_in])

    def reset(self, seed=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        sim = simulate_pair(
            self._rng, self.cal, randomize=self.randomize,
            fat_tails=self.fat_tails, t_df=self.t_df, jitter=self.jitter,
            n=self.n_steps, beta_drift=self.beta_drift,
            beta_halflife=self.beta_halflife,
        )
        self._build_features(sim)
        self._t = self._burn_in
        return self._snapshot()

    def step(self):
        if self._t >= self.n_steps - 1:
            return self._snapshot()
        self._t += 1
        return self._snapshot()

    def _snapshot(self) -> MarketStep:
        assert self._prices is not None and self._features is not None
        t = self._t
        # Expose the current step's hedge ESTIMATE beta_hat_t so the hedged
        # translator re-syncs to it each step (no-op for the static-beta default;
        # constant under 'frozen'; tracks the truth under 'oracle').
        if self._beta_path is not None:
            self.beta = float(self._beta_path[t])
        prices = self._prices[t].copy()
        features = {k: float(v[t]) for k, v in self._features.items()}
        done = t >= self.n_steps - 1
        return MarketStep(prices=prices, features=features, done=done)
