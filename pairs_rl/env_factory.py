"""Shared, picklable factory for the pairs-trading gym env.

`make_pair_env_factory` returns a zero-arg callable that builds a fresh
gym-compatible `PairEnv`. The closure captures only primitives (strings,
numbers, tuples), so SubprocVecEnv can ship it to worker processes and each
worker rebuilds its own `YFinanceCointegratedPair` from the process-level data
cache — instead of serialising a live, pre-built pair across the pickle
boundary.

Used by train_eval, walk_forward_eval, and the notebooks so the env-building
logic lives in exactly one place.
"""

from __future__ import annotations

from typing import Callable, Optional

from .action import (
    DirectionalSizingTranslator,
    HedgedSizingTranslator,
    PolarSizingTranslator,
)
from .config import Mode, PairEnvConfig
from .data import SyntheticRegimePair, YFinanceCointegratedPair
from .env import PairEnv, make_gym_pair_env
from .reward import (
    DifferentialSharpeReward,
    LogReturnReward,
    MeanVarianceReward,
    NetLogReturnReward,
    RewardFunction,
    SimplePnL,
    TransactionCostPenalty,
)
from .state import NoOpRegimeDetector, StateBuilder


def make_pair_env_factory(
    *,
    tickers: tuple[str, str],
    start: str,
    end: str,
    beta: Optional[float] = None,
    zscore_window: int = 50,
    random_start: bool = False,
    min_episode_steps: int = 100,
    random_start_seed: Optional[int] = None,
    feature_keys: tuple[str, ...] = ("z_score", "dz", "spread_vol"),
    episode_length: Optional[int] = None,
    transaction_cost_bps: float = 10.0,
    reward: str = "log",
    dsr_eta: float = 0.01,
    mv_lambda: float = 0.1,
    mv_ema: bool = False,
    mv_eta: float = 0.02,
    include_risk_features: bool = False,
    translator: str = "constrained",
    max_leverage: float = 10.0,
    risk_free_rate: float = 0.05,
    ruin_threshold: Optional[float] = None,
    ruin_eps: float = 1e-3,
    cache_dir=None,
    source: str = "yahoo",
    cal: Optional[dict] = None,
    randomize: bool = True,
    t_df: float = 6.0,
    jitter: float = 0.30,
    n_steps: Optional[int] = None,
    synthetic_seed: Optional[int] = None,
    beta_drift: float = 0.0,
    beta_halflife: float = 250.0,
    beta_hat: str = "oracle",
    kalman_delta: float = 1e-4,
    kalman_obs_var: float = 1e-3,
    ols_window: int = 126,
    warmup_steps: int = 0,
) -> Callable[[], object]:
    """Return a zero-arg callable that builds a fresh gym-compatible env.

    `source` selects the market:
        "yahoo"     -> real prices, one fixed series; `random_start` slides a
                       window over it so episodes are different sub-windows.
        "synthetic" -> a calibrated regime-switching DGP (`SyntheticRegimePair`);
                       every reset() draws a FRESH randomized path that the agent
                       traverses end-to-end. This is the domain-randomization
                       training source -- there is no window-resetting, just a
                       new set of data per episode. Requires `cal` (the dict from
                       `calibrate_pair_dgp`, all primitives -> picklable). The
                       yahoo-only knobs (tickers/start/end/beta/random_start/
                       min_episode_steps) are ignored.

    For the synthetic source, each fresh path has length `n_steps`; if left None
    it is sized to `zscore_window + episode_length + 1` (so one traversal yields
    ~`episode_length` tradeable steps), falling back to the calibration length
    `cal['n']` when `episode_length` is also None. `randomize`, `t_df`, `jitter`
    control the per-realization domain randomization.

    Pass `beta` (fit once on the training window) to the yahoo test factory to
    avoid look-ahead bias. The returned callable captures only primitives, so it
    is safe to hand to SubprocVecEnv.

    Sizing constraint is selected by `translator`. The original free-weight
    translators let the agent pick both legs (no forced hedge):
        "constrained" -> ||w||_1 = 1      (always fully deployed, 1x)
        "partial"     -> ||w||_1 <= 1     (can go flat, up to 1x)
        "levered"     -> ||w||_1 <= L_max (can go flat, up to `max_leverage`)
    The polar translators are the same free-weight family but DECOUPLE direction
    from gross size (an extra magnitude action), removing the redundancy where the
    Directional map collapses the whole ||raw||_1 >= 1 region onto full deployment:
        "polar_constrained" -> ||w||_1 = 1      (direction-only; == "constrained")
        "polar_partial"     -> ||w||_1 <= 1     (direction + independent magnitude)
        "polar_levered"     -> ||w||_1 <= L_max (direction + independent magnitude)
    The hedged translators force the market-neutral form w = h*[1, -beta] via a
    single normalized control a in [-1, 1] (beta absorbed into the mapping):
        "hedged_constrained" -> ||w||_1 = 1      (sign-only at the gross budget)
        "hedged_partial"     -> ||w||_1 <= 1     (single control, up to 1x)
        "hedged_levered"     -> ||w||_1 <= L_max (single control, up to leverage)
    The hedged translators track the live market beta each reset() (exact/oracle
    hedge). `beta` (when given) is the fallback used before the first reset.

    The cash residual rho = 1 - ||w||_1 earns/pays `risk_free_rate` (annual,
    compounding) each step via the env's risk-free leg.

    `reward` selects the base reward term:
        "log"      -> LogReturnReward, log(1 + pnl)    (growth / Kelly; default)
        "net_log"  -> NetLogReturnReward, log(1 + pnl - cost) with the proportional
                      transaction cost folded INSIDE the log (the exact net-growth
                      reward). The cost uses `transaction_cost_bps`; the separate
                      additive TransactionCostPenalty is dropped to avoid double
                      counting. Equals "log" + TransactionCostPenalty to
                      O(cost*pnl) (~1e-7 at 10 bps, gross <= 1), and is the correct
                      form under large costs / leverage.
        "pnl"      -> SimplePnL, the raw per-step pnl
        "dsr"      -> DifferentialSharpeReward, the online differential Sharpe
                      ratio (`dsr_eta` sets the EMA decay, window ~ 1/eta).
        "mean_var" -> MeanVarianceReward, pnl - lambda*pnl^2 (`mv_lambda`).
    The differential-Sharpe reward rewards return-per-unit-variance; being
    scale-invariant it removes the *incentive* to lever but gives no leverage
    *discipline*. The mean-variance reward has an interior optimum in leverage
    (`L* ~ mu/(2*lambda*sigma^2)`), so it actively self-limits deployment.

    `ruin_threshold` controls early episode termination on a wipeout (PnL drops
    to/through the threshold). If left as None it is auto-resolved *uniformly*
    to `-1.0 + ruin_eps` for EVERY translator -- a standardized blowup at a
    ~99.9% single-step loss (just shy of the log cliff at -1). Making the cliff
    identical across constraint families keeps cross-config results comparable:
    a wipeout is the same event whether or not leverage was available. Pass an
    explicit float to override (e.g. -0.9 to stop earlier), or `float('-inf')`
    to disable termination entirely.
    """
    _valid_translators = (
        "constrained", "partial", "levered",
        "polar_constrained", "polar_partial", "polar_levered",
        "polar_log_partial", "polar_log_levered",
        "hedged_constrained", "hedged_partial", "hedged_levered",
    )
    if translator not in _valid_translators:
        raise ValueError(
            f"translator must be one of {_valid_translators}, got {translator!r}"
        )
    if source not in ("yahoo", "synthetic"):
        raise ValueError(f"source must be 'yahoo' or 'synthetic', got {source!r}")
    if source == "synthetic" and cal is None:
        raise ValueError("source='synthetic' requires a `cal` dict from calibrate_pair_dgp")

    # Size each fresh synthetic path so one traversal ~= episode_length steps.
    synth_n_steps = n_steps
    if source == "synthetic" and synth_n_steps is None and episode_length is not None:
        # Pre-roll = zscore_window + warmup_steps (the online estimator converges
        # during warmup before trading); then `episode_length` tradeable steps.
        synth_n_steps = (
            int(zscore_window) + int(warmup_steps) + int(episode_length) + 1
        )

    # Resolve the ruin threshold once, outside the closure, so workers agree.
    # Uniform across ALL translators: a blowup is the same -100% event whether
    # or not the constraint family permitted leverage (standardized results).
    resolved_ruin = ruin_threshold
    if resolved_ruin is None:
        resolved_ruin = -1.0 + ruin_eps

    # Fallback hedge ratio for the hedged translators, used only before the first
    # reset() syncs to the live market beta. Primitive -> picklable.
    hedge_beta_fallback = beta
    if hedge_beta_fallback is None and cal is not None:
        hedge_beta_fallback = float(cal.get("beta", 1.0))
    if hedge_beta_fallback is None:
        hedge_beta_fallback = 1.0

    def _factory():
        if source == "synthetic":
            pair = SyntheticRegimePair(
                cal, zscore_window=zscore_window, randomize=randomize,
                t_df=t_df, jitter=jitter, n_steps=synth_n_steps,
                seed=synthetic_seed, beta_drift=beta_drift,
                beta_halflife=beta_halflife, beta_hat=beta_hat,
                kalman_delta=kalman_delta, kalman_obs_var=kalman_obs_var,
                ols_window=ols_window, warmup_steps=warmup_steps,
            )
        else:
            pair = YFinanceCointegratedPair(
                tickers=tickers, start=start, end=end,
                zscore_window=zscore_window, cache_dir=cache_dir, beta=beta,
                random_start=random_start, min_episode_steps=min_episode_steps,
                random_start_seed=random_start_seed,
            )
        state_builder = StateBuilder(
            feature_keys=feature_keys,
            include_position=True,
            include_time_in_position=False,
            include_risk_features=include_risk_features,
            regime_detector=NoOpRegimeDetector(),
        )
        if translator == "constrained":
            trans = DirectionalSizingTranslator(
                n_legs=2, max_gross=1.0, fully_deployed=True,
            )
        elif translator == "partial":
            trans = DirectionalSizingTranslator(
                n_legs=2, max_gross=1.0, fully_deployed=False,
            )
        elif translator == "levered":
            trans = DirectionalSizingTranslator(
                n_legs=2, max_gross=max_leverage, fully_deployed=False,
            )
        elif translator == "polar_constrained":
            trans = PolarSizingTranslator(
                n_legs=2, max_gross=1.0, fully_deployed=True,
            )
        elif translator == "polar_partial":
            trans = PolarSizingTranslator(
                n_legs=2, max_gross=1.0, fully_deployed=False,
            )
        elif translator == "polar_levered":
            trans = PolarSizingTranslator(
                n_legs=2, max_gross=max_leverage, fully_deployed=False,
            )
        elif translator == "polar_log_partial":
            trans = PolarSizingTranslator(
                n_legs=2, max_gross=1.0, fully_deployed=False,
                magnitude="log", min_gross=0.05,
            )
        elif translator == "polar_log_levered":
            trans = PolarSizingTranslator(
                n_legs=2, max_gross=max_leverage, fully_deployed=False,
                magnitude="log", min_gross=0.05,
            )
        elif translator == "hedged_constrained":
            trans = HedgedSizingTranslator(
                hedge_beta_fallback, fully_deployed=True, max_gross=1.0,
            )
        elif translator == "hedged_partial":
            trans = HedgedSizingTranslator(
                hedge_beta_fallback, fully_deployed=False, max_gross=1.0,
            )
        else:  # "hedged_levered"
            trans = HedgedSizingTranslator(
                hedge_beta_fallback, fully_deployed=False, max_gross=max_leverage,
            )
        penalties = ()
        if transaction_cost_bps > 0:
            penalties = (TransactionCostPenalty(rate=transaction_cost_bps / 1e4),)
        if reward in ("log", "log_return"):
            base_reward = LogReturnReward()
        elif reward in ("net_log", "net_log_return"):
            # Net-of-cost log growth: the transaction cost is folded INSIDE the
            # log (log(1 + pnl - cost)), the economically exact one-step growth.
            # The cost is therefore already in the base reward -> drop the
            # separate additive TransactionCostPenalty so it is not double-charged.
            base_reward = NetLogReturnReward(rate=transaction_cost_bps / 1e4)
            penalties = ()
        elif reward in ("pnl", "simple"):
            base_reward = SimplePnL()
        elif reward in ("dsr", "diff_sharpe", "sharpe"):
            base_reward = DifferentialSharpeReward(eta=dsr_eta)
        elif reward in ("mean_var", "meanvar", "mv"):
            base_reward = MeanVarianceReward(lam=mv_lambda, ema=mv_ema, eta=mv_eta)
        else:
            raise ValueError(
                f"reward must be one of 'log', 'net_log', 'pnl', 'dsr', 'mean_var', got {reward!r}"
            )
        reward_fn = RewardFunction(base=base_reward, penalties=penalties)
        config = PairEnvConfig(
            mode=Mode.SIZING_ONLY,
            episode_length=episode_length,
            feature_keys=feature_keys,
            ruin_threshold=resolved_ruin,
            risk_free_rate=risk_free_rate,
        )
        pair.reset()
        env = PairEnv(
            market=pair,
            state_builder=state_builder,
            action_translator=trans,
            reward_fn=reward_fn,
            config=config,
        )
        return make_gym_pair_env(env)

    return _factory
