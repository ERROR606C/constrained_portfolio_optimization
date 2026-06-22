"""Standalone training-diagnostics pipeline (CLI).

Train one or more `beta_hat` agents on the synthetic DGP for a chosen constraint
family, persist their metrics to JSON, and print a side-by-side comparison. The
key feature: **each config is saved independently**, so you can train the Kalman
agent on its own and compare it against a previously-saved oracle / frozen run
*without retraining them*.

Examples
--------
Train just the Kalman agent (constrained family) and compare to whatever oracle /
frozen runs are already saved for that family:

    python -m pairs_rl.diag_pipeline --beta-hats kalman --translator hedged_constrained --train-steps 1000000

Run the full three-agent trial on the partial family (gross <= 1, so the agent
can park the residual in the risk-free asset); Sharpe nets the risk-free rate:

    python -m pairs_rl.diag_pipeline --beta-hats oracle,frozen,kalman --translator hedged_partial --train-steps 1000000

Just re-print the comparison table from saved JSON (no training):

    python -m pairs_rl.diag_pipeline --translator hedged_partial --compare-only

Notes
-----
* `oracle` ignores beta drift (it sees the true beta_t); `frozen` and `kalman`
  are run with `--beta-drift` (default 0.25) so the hedge actually has to cope.
* One episode = `--episode-length` (252) trading days ~= 1 year, so the reported
  mean / vol / Sharpe are annual. Sharpe is always EXCESS over `--rf`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .agent import make_agent
from .data import calibrate_pair_dgp
from .diagnostics import metrics_table, rollout, summarize
from .env_factory import make_pair_env_factory


ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache" / "pairs_rl"
RESULTS_DIR = ROOT / "diagnostics_runs"


def _factory(cal, *, beta_hat, beta_drift, translator, seed, args):
    return make_pair_env_factory(
        source="synthetic", cal=cal, tickers=(args.ticker_a, args.ticker_b),
        start=args.train_start, end=args.train_end, zscore_window=args.zscore_window,
        episode_length=args.episode_length, transaction_cost_bps=args.tc_bps,
        translator=translator, synthetic_seed=seed, beta_drift=beta_drift,
        beta_halflife=args.beta_halflife, beta_hat=beta_hat,
        kalman_delta=args.kalman_delta, kalman_obs_var=args.kalman_obs_var,
        ols_window=args.ols_window, warmup_steps=args.warmup_steps,
        max_leverage=args.max_leverage, risk_free_rate=args.rf, cache_dir=CACHE_DIR,
    )


def _make_ppo(fac, *, n_envs, seed):
    n_steps = max(256, 1024 // max(1, n_envs))
    return make_agent(
        "ppo", env_fn=fac, n_envs=n_envs, normalize_obs=True,
        normalize_reward=True, seed=seed,
        ppo_kwargs={
            "n_steps": n_steps, "batch_size": 64, "learning_rate": 3e-4,
            "gamma": 0.99, "gae_lambda": 0.95, "clip_range": 0.2,
            "ent_coef": 0.0, "verbose": 0,
        },
    )


def _save(args, beta_hat, beta_drift, metrics, beta_center):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{args.translator}__{args.beta_mode}__{beta_hat}.json"
    payload = {
        "beta_hat": beta_hat, "translator": args.translator,
        "beta_drift": beta_drift, "train_steps": args.train_steps,
        "n_eval_ep": args.n_eval_ep, "rf": args.rf,
        "kalman_delta": args.kalman_delta, "kalman_obs_var": args.kalman_obs_var,
        "beta_mode": args.beta_mode, "beta_center": beta_center,
        "metrics": metrics,
    }
    path.write_text(json.dumps(payload, indent=2))
    print(f"[save]  {path}")


def _load_all(translator):
    """Load every saved config for `translator` -> {name: metrics}.

    Runs are tagged with their `beta_mode` (johansen vs returns hedge center) so
    a returns-center run is never silently compared against a johansen one.
    """
    out = {}
    if not RESULTS_DIR.exists():
        return out
    for p in sorted(RESULTS_DIR.glob(f"{translator}__*.json")):
        d = json.loads(p.read_text())
        tag = d["beta_hat"]
        if d.get("beta_drift"):
            tag += f"+drift{d['beta_drift']:g}"
        tag += f"/{d.get('beta_mode', 'johansen')}"
        out[tag] = d["metrics"]
    return out


def run_one(cal, args, beta_hat):
    # oracle sees the true beta -> drift is invisible; the others must cope with it.
    beta_drift = 0.0 if beta_hat == "oracle" else args.beta_drift
    fac = _factory(cal, beta_hat=beta_hat, beta_drift=beta_drift,
                   translator=args.translator, seed=args.seed, args=args)
    agent = _make_ppo(fac, n_envs=args.n_envs, seed=args.seed)

    per = max(1, args.train_steps // max(1, args.n_chunks))
    done = 0
    print(f"=== {beta_hat} / {args.translator}  (drift={beta_drift}) ===")
    eval_fac = _factory(cal, beta_hat=beta_hat, beta_drift=beta_drift,
                        translator=args.translator, seed=args.seed + 777, args=args)
    for _ in range(args.n_chunks):
        agent.learn(total_timesteps=per)
        done += per
        m = rollout(agent, eval_fac, n_ep=20, max_steps=args.episode_length + 5)
        s = summarize(m, rf=args.rf)
        print(f"  step {done:>9,}  mean={s['arith_mean']:+.3f}  "
              f"sharpe={s['sharpe']:+.2f}  blow={s['blow_rate']:.2f}  "
              f"gross={s['mean_gross']:.2f}")

    # Final, larger eval for the persisted metrics.
    res = rollout(agent, fac, n_ep=args.n_eval_ep, seed0=20_000,
                  max_steps=args.episode_length + 5)
    metrics = summarize(res, rf=args.rf)
    agent.close()
    _save(args, beta_hat, beta_drift, metrics, beta_center=float(cal["beta"]))
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--beta-hats", default="oracle,frozen,kalman",
                   help="comma list of hedge estimates to train: "
                        "oracle,frozen,kalman,rolling_ols")
    p.add_argument("--translator", default="hedged_constrained",
                   choices=("hedged_constrained", "hedged_partial", "hedged_levered",
                            "constrained", "partial", "levered"),
                   help="constraint family (default hedged_constrained)")
    p.add_argument("--compare-only", action="store_true",
                   help="skip training; just print the table from saved JSON")
    p.add_argument("--train-steps", type=int, default=1_000_000)
    p.add_argument("--n-chunks", type=int, default=10, help="learning-curve points")
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--n-eval-ep", type=int, default=200, help="final eval episodes")
    p.add_argument("--beta-mode", default="returns", choices=("johansen", "returns"),
                   help="hedge-ratio CENTER: cointegration levels (johansen) or "
                        "daily-returns OLS (returns, the realistic hedge). Default returns.")
    p.add_argument("--beta-drift", type=float, default=0.25,
                   help="OU drift dispersion as a fraction of |beta| (frozen/kalman)")
    p.add_argument("--beta-halflife", type=float, default=250.0)
    p.add_argument("--kalman-delta", type=float, default=1e-4,
                   help="Kalman agility: process noise W = delta/(1-delta) I")
    p.add_argument("--kalman-obs-var", type=float, default=1e-3,
                   help="Kalman observation-noise variance R")
    p.add_argument("--ols-window", type=int, default=126,
                   help="trailing window (days) for the rolling_ols hedge estimate")
    p.add_argument("--warmup-steps", type=int, default=252,
                   help="pre-roll steps (on top of zscore_window) so the online "
                        "hedge estimator converges before trading begins")
    p.add_argument("--episode-length", type=int, default=252)
    p.add_argument("--zscore-window", type=int, default=50)
    p.add_argument("--tc-bps", type=float, default=0.0,
                   help="transaction cost in bps (0 = frictionless, current trial)")
    p.add_argument("--rf", type=float, default=0.05, help="annual risk-free rate")
    p.add_argument("--max-leverage", type=float, default=10.0)
    p.add_argument("--ticker-a", default="PSX")
    p.add_argument("--ticker-b", default="MPC")
    p.add_argument("--train-start", default="2018-01-01")
    p.add_argument("--train-end", default="2022-12-31")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if not args.compare_only:
        cal = calibrate_pair_dgp(
            tickers=(args.ticker_a, args.ticker_b), start=args.train_start,
            end=args.train_end, zscore_window=args.zscore_window, cache_dir=CACHE_DIR,
            beta_mode=args.beta_mode,
        )
        print(f"[dgp]   beta_mode={args.beta_mode}  beta_bar={cal['beta']:.4f}  "
              f"(johansen={cal['beta_johansen']:.4f})  half_life={cal['half_life']:.1f}d  "
              f"vol_mult={cal['vol_mult']:.2f}")
        for beta_hat in [b.strip() for b in args.beta_hats.split(",") if b.strip()]:
            run_one(cal, args, beta_hat)

    table = metrics_table(_load_all(args.translator))
    print(f"\n=== {args.translator}: saved configs (rf={args.rf:g}) ===")
    print(table.to_string())


if __name__ == "__main__":
    main()
