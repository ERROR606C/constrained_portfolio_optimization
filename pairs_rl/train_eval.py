"""Training + evaluation pipeline for the constrained-sizing baseline.

Runs:
    - Loads PSX / MPC daily closes from Yahoo (cached under .cache/pairs_rl).
    - Fits the cointegration beta via Johansen on the training window only.
    - Builds a PairEnv with (z_score, dz, spread_vol) features, the
      ConstrainedSizingTranslator (||w||_1 = 1), LogReturnReward, and a
      10 bps transaction-cost penalty.
    - Trains a PPO agent, with random-start episode sampling on the training
      pair so the agent sees many windows of history instead of always
      restarting at the same date. Held-out evaluation runs deterministically.

    python -m pairs_rl.train_eval --train-steps 20000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .agent import make_agent
from .data import YFinanceCointegratedPair, calibrate_pair_dgp
from .env_factory import make_pair_env_factory


CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "pairs_rl"


def evaluate(agent, env, n_steps: int = 1000):
    obs, _ = env.reset()
    total_log_return = 0.0
    n = 0
    weights_history = []
    for _ in range(n_steps):
        action, _ = agent.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        total_log_return += r
        if "weights" in info:
            weights_history.append(info["weights"])
        n += 1
        if term or trunc:
            break
    weights = np.asarray(weights_history) if weights_history else np.zeros((1, 2))
    return {
        "n_steps": float(n),
        "total_log_return": float(total_log_return),
        "cumulative_return": float(np.exp(total_log_return) - 1.0),
        "mean_abs_w0": float(np.mean(np.abs(weights[:, 0]))),
        "mean_abs_w1": float(np.mean(np.abs(weights[:, 1]))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker-a", default="PSX")
    parser.add_argument("--ticker-b", default="MPC")
    parser.add_argument("--train-start", default="2018-01-01")
    parser.add_argument("--train-end", default="2022-12-31")
    parser.add_argument("--test-start", default="2023-01-01")
    parser.add_argument("--test-end", default="2024-12-31")
    parser.add_argument("--zscore-window", type=int, default=50)
    parser.add_argument("--source", choices=("yahoo", "synthetic"), default="yahoo",
                        help="training data source: 'yahoo' slides a window over one "
                             "fixed real series; 'synthetic' calibrates a regime-switching "
                             "DGP on the train window and draws a fresh randomized path each "
                             "episode (domain randomization). Evaluation is always real OOS.")
    parser.add_argument("--translator",
                        choices=("constrained", "partial", "levered",
                                 "hedged_constrained", "hedged_partial",
                                 "hedged_levered"),
                        default="constrained",
                        help="sizing constraint: 'constrained' (||w||_1=1), "
                             "'partial' (||w||_1<=1), or 'levered' (||w||_1<=L_max)")
    parser.add_argument("--train-steps", type=int, default=20_000)
    parser.add_argument("--tc-bps", type=float, default=10.0,
                        help="transaction cost in basis points per unit turnover (default 10)")
    parser.add_argument("--random-start", action=argparse.BooleanOptionalAction, default=True,
                        help="sample random start indices for training episodes (default on)")
    parser.add_argument("--episode-length", type=int, default=252,
                        help="trading-day length of each training episode (default 252)")
    parser.add_argument("--beta-drift", type=float, default=0.0,
                        help="[synthetic only] stationary dispersion of the OU hedge-ratio "
                             "drift as a fraction of |beta| (0 = static beta, default). "
                             "e.g. 0.25 lets beta wander ~25%% around its mean.")
    parser.add_argument("--beta-halflife", type=float, default=250.0,
                        help="[synthetic only] mean-reversion half-life (days) of the "
                             "beta drift (default 250)")
    parser.add_argument("--beta-hat", choices=("oracle", "frozen"), default="oracle",
                        help="[synthetic only] hedge estimate the agent perceives/uses: "
                             "'oracle' (beta_hat = true beta_t -> drift invisible, baseline) "
                             "or 'frozen' (beta_hat = calibrated constant -> drift felt as "
                             "residual exposure)")
    parser.add_argument("--n-envs", type=int, default=4,
                        help="parallel training envs (SubprocVecEnv when >1); the "
                             "single biggest training speedup. Raise toward your "
                             "core count if you have RAM to spare (default 4)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tickers = (args.ticker_a, args.ticker_b)

    # Fit beta on the training window only (cheap; result is process-cached).
    beta_pair = YFinanceCointegratedPair(
        tickers=tickers, start=args.train_start, end=args.train_end,
        zscore_window=args.zscore_window, cache_dir=CACHE_DIR,
    )
    beta_pair.reset()
    beta = beta_pair.beta
    print(f"[fit]   tickers={args.ticker_a}/{args.ticker_b}  beta(Johansen)={beta:.4f}")
    print(f"[fit]   source={args.source}  translator={args.translator}  "
          f"random_start={args.random_start}  episode_length={args.episode_length}")

    # Train factory: either the yahoo window-slider or the synthetic regime DGP.
    #   yahoo     -> random-start episode sampling over one fixed real series.
    #   synthetic -> calibrate the DGP on the train window, then draw a FRESH
    #                randomized path each reset() (domain randomization). This
    #                decouples training from any single real window.
    # Test factory is ALWAYS real OOS, deterministic, reusing the training beta
    # (look-ahead-safe), so the synthetic->real gap is a fixed, measured quantity.
    if args.source == "synthetic":
        cal = calibrate_pair_dgp(
            tickers=tickers, start=args.train_start, end=args.train_end,
            zscore_window=args.zscore_window, cache_dir=CACHE_DIR,
        )
        print(f"[dgp]   calibrated regime DGP on {args.train_start}..{args.train_end}: "
              f"phi={cal['phi']:.4f} half_life={cal['half_life']:.1f}d "
              f"sigma_b={cal['sigma_b']:.4f} vol_mult={cal['vol_mult']:.2f} "
              f"p_enter={cal['p_enter']:.3f} p_exit={cal['p_exit']:.3f}")
        print(f"[dgp]   hedge: beta_hat={args.beta_hat}  beta_drift={args.beta_drift}  "
              f"beta_halflife={args.beta_halflife}")
        train_env_fn = make_pair_env_factory(
            source="synthetic", cal=cal,
            tickers=tickers, start=args.train_start, end=args.train_end,
            zscore_window=args.zscore_window,
            episode_length=args.episode_length, transaction_cost_bps=args.tc_bps,
            translator=args.translator, synthetic_seed=args.seed,
            beta_drift=args.beta_drift, beta_halflife=args.beta_halflife,
            beta_hat=args.beta_hat, cache_dir=CACHE_DIR,
        )
    else:
        train_env_fn = make_pair_env_factory(
            tickers=tickers, start=args.train_start, end=args.train_end,
            beta=beta, zscore_window=args.zscore_window,
            random_start=args.random_start, min_episode_steps=args.episode_length,
            random_start_seed=args.seed,
            episode_length=args.episode_length, transaction_cost_bps=args.tc_bps,
            translator=args.translator, cache_dir=CACHE_DIR,
        )
    test_env_fn = make_pair_env_factory(
        tickers=tickers, start=args.test_start, end=args.test_end,
        beta=beta, zscore_window=args.zscore_window,
        random_start=False, min_episode_steps=args.zscore_window,
        random_start_seed=None,
        episode_length=None, transaction_cost_bps=args.tc_bps,
        translator=args.translator, cache_dir=CACHE_DIR,
    )

    # Keep the PPO update batch ~constant (n_steps * n_envs ~= 1024).
    n_steps = max(256, 1024 // max(1, args.n_envs))
    agent = make_agent(
        "ppo", env_fn=train_env_fn, n_envs=args.n_envs,
        normalize_obs=True, normalize_reward=True, seed=args.seed,
        ppo_kwargs={
            "n_steps": n_steps, "batch_size": 64,
            "learning_rate": 3e-4, "gamma": 0.99, "gae_lambda": 0.95,
            "clip_range": 0.2, "ent_coef": 0.0, "verbose": 0,
        },
    )
    print(f"[train] PPO for {args.train_steps:,} timesteps  "
          f"(n_envs={args.n_envs}, n_steps={n_steps})")
    agent.learn(total_timesteps=args.train_steps)

    test_env = test_env_fn()
    metrics = evaluate(agent, test_env, n_steps=10_000)
    print(f"[eval]  {metrics}")
    agent.close()


if __name__ == "__main__":
    main()
