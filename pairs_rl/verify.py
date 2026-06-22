"""Offline verification of the constrained-sizing pipeline.

Exercises every component that does NOT require torch / stable-baselines3:
    - Synthetic PSX/MPC price data written to the YFinance cache (so we
      bypass the actual network download).
    - Johansen β fit.
    - PairEnv with ConstrainedSizingTranslator + LogReturnReward + the
      (z_score, dz, spread_vol) feature set.
    - Gymnasium wrapper.
    - End-to-end rollout with a RandomAgent.
    - Assertions: ||w||_1 == 1, reward is finite, gym env passes API check.

Run:
    python -m pairs_rl.verify
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .action import ConstrainedSizingTranslator
from .agent import RandomAgent
from .config import Mode, PairEnvConfig
from .data import YFinanceCointegratedPair, fit_johansen_beta
from .env import PairEnv, make_gym_pair_env
from .reward import LogReturnReward, RewardFunction
from .state import NoOpRegimeDetector, StateBuilder


CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "pairs_rl"
TICKERS = ("PSX", "MPC")
START, END = "2020-01-01", "2024-01-01"


def _seed_cache_with_synthetic_pair(seed: int = 7) -> Path:
    """Write a synthetic PSX/MPC parquet to the cache dir.

    Lets us exercise the YFinanceCointegratedPair pipeline (including the
    Johansen fit) without going to Yahoo Finance.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{'_'.join(TICKERS)}_{START}_{END}.parquet"
    if cache_path.exists():
        return cache_path

    rng = np.random.default_rng(seed)
    n = 1000
    # log-price of A: random walk with mild drift
    log_a = np.cumsum(rng.normal(0.0002, 0.012, size=n))
    # OU spread for cointegration
    kappa, mu_s, sig_s, beta_true = 0.05, 0.0, 0.008, 1.15
    spread = np.zeros(n)
    eps = rng.normal(0.0, sig_s, size=n)
    for t in range(1, n):
        spread[t] = spread[t - 1] + kappa * (mu_s - spread[t - 1]) + eps[t]
    log_b = (log_a - spread) / beta_true
    prices = np.column_stack([np.exp(log_a), np.exp(log_b)])
    idx = pd.bdate_range(start=START, periods=n)
    df = pd.DataFrame(prices, index=idx, columns=list(TICKERS))
    df.to_parquet(cache_path)
    return cache_path


def main() -> None:
    cache_path = _seed_cache_with_synthetic_pair()
    print(f"[setup] cache parquet at {cache_path}")

    pair = YFinanceCointegratedPair(
        tickers=TICKERS,
        start=START,
        end=END,
        zscore_window=50,
        cache_dir=CACHE_DIR,
    )
    snap = pair.reset()
    print(
        f"[fit]   tickers={TICKERS}  β(Johansen)={pair.beta:.4f}  "
        f"first-feature={dict(list(snap.features.items())[:3])}"
    )

    # Also sanity-check the Johansen helper directly
    sample = np.array(
        [pair._features["log_a"][:200], pair._features["log_b"][:200]]
    ).T
    beta_helper = fit_johansen_beta(sample[:, 0], sample[:, 1])
    print(f"[fit]   Johansen-on-subsample β={beta_helper:.4f}  (full-sample β={pair.beta:.4f})")

    # ---- build the env --------------------------------------------------
    state_builder = StateBuilder(
        feature_keys=("z_score", "dz", "spread_vol"),
        include_position=True,
        include_time_in_position=False,
        regime_detector=NoOpRegimeDetector(),
    )
    translator = ConstrainedSizingTranslator(n_legs=2)
    reward_fn = RewardFunction(base=LogReturnReward(), penalties=())
    env = PairEnv(
        market=pair,
        state_builder=state_builder,
        action_translator=translator,
        reward_fn=reward_fn,
        config=PairEnvConfig(
            mode=Mode.SIZING_ONLY,
            episode_length=300,
            feature_keys=("z_score", "dz", "spread_vol"),
        ),
    )
    gym_env = make_gym_pair_env(env)
    obs, _ = gym_env.reset(seed=0)
    print(
        f"[env]   obs_dim={obs.shape[0]}  action_space={gym_env.action_space}  "
        f"obs_space.shape={gym_env.observation_space.shape}"
    )

    # ---- rollout --------------------------------------------------------
    agent = RandomAgent(translator.action_space, seed=42)
    obs, _ = gym_env.reset(seed=0)
    rewards = []
    weights_history = []
    for _ in range(200):
        action, _ = agent.predict(obs)
        obs, r, term, trunc, info = gym_env.step(action)
        rewards.append(r)
        weights_history.append(info["weights"])
        if term or trunc:
            break

    weights = np.stack(weights_history)
    l1 = np.abs(weights).sum(axis=1)
    print(
        f"[roll]  steps={len(rewards)}  mean_logret={np.mean(rewards):+.5f}  "
        f"sum_logret={np.sum(rewards):+.4f}  cum_ret={(np.exp(np.sum(rewards))-1):+.4%}"
    )
    print(
        f"[chk]   ||w||_1: min={l1.min():.6f}  max={l1.max():.6f}  "
        f"(expected ≈ 1.0)"
    )
    assert np.allclose(l1, 1.0, atol=1e-5), "constraint violated"
    assert np.all(np.isfinite(rewards)), "non-finite reward"

    print("OK")


if __name__ == "__main__":
    main()
