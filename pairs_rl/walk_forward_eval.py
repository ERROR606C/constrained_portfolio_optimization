"""Walk-forward validation pipeline.

For each of N rolling folds (train_window, test_window) and each random seed,
train a PPO agent under both {with-cost, without-cost} settings using the
*same* seeds on the *same* data — so the comparison is paired. Eval on the
held-out test slice, record metrics, write CSVs.

Outputs (under --out):
    per_run.csv   - one row per (fold, seed, cost_bps)
    by_fold.csv   - mean/std across seeds, per fold and condition
    paired.csv    - per (fold, seed): metric(with_cost) - metric(without_cost)
    summary.csv   - overall aggregates per condition + paired differences

Run:
    python -m pairs_rl.walk_forward_eval --dry-run
    python -m pairs_rl.walk_forward_eval --train-steps 10000 --n-envs 4 --seeds 5
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .agent import make_agent
from .data import YFinanceCointegratedPair, calibrate_pair_dgp
from .env_factory import make_pair_env_factory


CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "pairs_rl"


# ---------------------------------------------------------------------------
# Fold definition + walk-forward generator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Fold:
    fold_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str


def make_walk_forward_folds(
    overall_start: str = "2018-01-01",
    overall_end: str = "2024-12-31",
    train_years: int = 3,
    test_months: int = 6,
    step_months: int = 6,
) -> list[Fold]:
    """Sliding-window folds.

    Each fold: train_years of training, followed by test_months of test.
    The window slides forward by step_months until the test slice would run
    past overall_end.
    """
    overall = pd.Timestamp(overall_start)
    end = pd.Timestamp(overall_end)
    folds: list[Fold] = []
    train_start = overall
    fid = 0
    while True:
        train_end = train_start + pd.DateOffset(years=train_years)
        test_start = train_end
        test_end = test_start + pd.DateOffset(months=test_months)
        if test_end > end:
            break
        folds.append(Fold(
            fold_id=fid,
            train_start=train_start.strftime("%Y-%m-%d"),
            train_end=train_end.strftime("%Y-%m-%d"),
            test_start=test_start.strftime("%Y-%m-%d"),
            test_end=test_end.strftime("%Y-%m-%d"),
        ))
        train_start = train_start + pd.DateOffset(months=step_months)
        fid += 1
    return folds


# ---------------------------------------------------------------------------
# Per-run evaluation
# ---------------------------------------------------------------------------

def _evaluate(agent, env, max_steps: int = 10_000) -> dict:
    """Roll the trained agent through `env` once and return metrics."""
    obs, _ = env.reset(seed=0)
    weights, rewards, costs, base_rets = [], [], [], []
    n = 0
    for _ in range(max_steps):
        action, _ = agent.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        weights.append(info["weights"])
        rewards.append(r)
        rc = info.get("reward_components", {})
        costs.append(float(rc.get("transaction_cost", 0.0)))
        base_rets.append(float(rc.get("log_return", r)))
        n += 1
        if term or trunc:
            break
    if not n:
        return {"n_steps": 0}

    w = np.stack(weights)
    rewards = np.asarray(rewards)
    base_rets = np.asarray(base_rets)
    costs = np.asarray(costs)

    turnover = np.abs(np.diff(w, axis=0)).sum(axis=1)
    pv = np.exp(np.cumsum(rewards))
    rm = np.maximum.accumulate(pv)
    max_dd = float((pv / rm - 1.0).min())
    sd = float(rewards.std())
    sharpe = float(rewards.mean() / sd * np.sqrt(252)) if sd > 1e-12 else 0.0
    return {
        "n_steps": int(n),
        "net_logret": float(rewards.sum()),
        "gross_logret": float(base_rets.sum()),
        "cost_paid": float(costs.sum()),
        "cum_return": float(np.exp(rewards.sum()) - 1.0),
        "ann_sharpe": sharpe,
        "max_drawdown": max_dd,
        "mean_turnover": float(turnover.mean()) if turnover.size else 0.0,
        "hit_rate": float((rewards > 0).mean()),
    }


def _build_agent(algo: str, common: dict, n_envs: int):
    """Construct a fresh agent with the standard per-algo hyperparameters."""
    if algo == "ppo":
        return make_agent(
            "ppo", **common,
            ppo_kwargs={
                "n_steps": max(256, 1024 // max(1, n_envs)),
                "batch_size": 64, "n_epochs": 10,
                "learning_rate": 3e-4, "gamma": 0.99, "gae_lambda": 0.95,
                "clip_range": 0.2, "ent_coef": 0.0, "verbose": 0,
            },
        )
    elif algo == "a2c":
        # A2C updates once per short rollout (no minibatching/epochs/clip).
        # Use its standard defaults so the comparison is "equal effort, each
        # algorithm's sensible config" rather than identical knobs.
        return make_agent(
            "a2c", **common,
            a2c_kwargs={
                "n_steps": 5,
                "learning_rate": 7e-4, "gamma": 0.99,
                "ent_coef": 0.0, "verbose": 0,
            },
        )
    raise ValueError(f"unknown algo {algo!r}; expected 'ppo' or 'a2c'")


def _run_one(
    fold: Fold,
    seed: int,
    cost_bps: float,
    *,
    tickers: tuple[str, str],
    zscore_window: int,
    feature_keys: tuple[str, ...],
    episode_length: int,
    train_steps: int,
    n_envs: int,
    net_arch: tuple[int, ...],
    beta_train: float,
    translator: str = "constrained",
    algo: str = "ppo",
) -> dict:
    """Legacy yahoo cell: one (fold, seed, cost) — train on the fold's real
    train window, eval on its test window. Retrains per fold."""
    train_env_fn = make_pair_env_factory(
        tickers=tickers, start=fold.train_start, end=fold.train_end,
        beta=beta_train, zscore_window=zscore_window,
        random_start=True, min_episode_steps=episode_length,
        random_start_seed=seed,
        feature_keys=feature_keys, episode_length=episode_length,
        transaction_cost_bps=cost_bps, translator=translator, cache_dir=CACHE_DIR,
    )
    test_env_fn = make_pair_env_factory(
        tickers=tickers, start=fold.test_start, end=fold.test_end,
        beta=beta_train, zscore_window=zscore_window,
        random_start=False, min_episode_steps=zscore_window,
        random_start_seed=None,
        feature_keys=feature_keys, episode_length=None,
        transaction_cost_bps=cost_bps, translator=translator, cache_dir=CACHE_DIR,
    )

    t0 = time.perf_counter()
    common = dict(
        env_fn=train_env_fn, n_envs=n_envs,
        normalize_obs=True, normalize_reward=True, seed=seed,
        net_arch=net_arch,
    )
    agent = _build_agent(algo, common, n_envs)
    agent.learn(total_timesteps=train_steps)
    train_seconds = time.perf_counter() - t0

    test_env = test_env_fn()
    metrics = _evaluate(agent, test_env)
    agent.close()

    return {
        "fold_id": fold.fold_id,
        "algo": algo,
        "train_start": fold.train_start, "train_end": fold.train_end,
        "test_start":  fold.test_start,  "test_end":  fold.test_end,
        "beta": beta_train,
        "seed": seed,
        "cost_bps": cost_bps,
        "train_seconds": round(train_seconds, 2),
        **metrics,
    }


def _run_synth_cell(
    seed: int,
    cost_bps: float,
    *,
    folds: list[Fold],
    fold_beta: dict[int, float],
    cal: dict,
    cal_start: str,
    cal_end: str,
    tickers: tuple[str, str],
    zscore_window: int,
    feature_keys: tuple[str, ...],
    episode_length: int,
    train_steps: int,
    n_envs: int,
    net_arch: tuple[int, ...],
    translator: str = "constrained",
    algo: str = "ppo",
) -> list[dict]:
    """Tier-3 cell: train ONE agent on the synthetic DGP (calibrated once on the
    real `cal` window), then evaluate that frozen agent across EVERY fold's real
    OOS test window — refitting beta per fold for the spread. Returns one row per
    fold (so a cell yields `len(folds)` rows)."""
    train_env_fn = make_pair_env_factory(
        source="synthetic", cal=cal,
        tickers=tickers, start=cal_start, end=cal_end,
        zscore_window=zscore_window, feature_keys=feature_keys,
        episode_length=episode_length, transaction_cost_bps=cost_bps,
        translator=translator, synthetic_seed=seed, cache_dir=CACHE_DIR,
    )

    t0 = time.perf_counter()
    common = dict(
        env_fn=train_env_fn, n_envs=n_envs,
        normalize_obs=True, normalize_reward=True, seed=seed,
        net_arch=net_arch,
    )
    agent = _build_agent(algo, common, n_envs)
    agent.learn(total_timesteps=train_steps)
    train_seconds = time.perf_counter() - t0

    rows: list[dict] = []
    for fold in folds:
        beta = fold_beta[fold.fold_id]
        test_env_fn = make_pair_env_factory(
            tickers=tickers, start=fold.test_start, end=fold.test_end,
            beta=beta, zscore_window=zscore_window,
            random_start=False, min_episode_steps=zscore_window,
            random_start_seed=None,
            feature_keys=feature_keys, episode_length=None,
            transaction_cost_bps=cost_bps, translator=translator, cache_dir=CACHE_DIR,
        )
        metrics = _evaluate(agent, test_env_fn())
        rows.append({
            "fold_id": fold.fold_id,
            "algo": algo,
            "train_start": cal_start, "train_end": cal_end,
            "test_start": fold.test_start, "test_end": fold.test_end,
            "beta": beta,
            "seed": seed,
            "cost_bps": cost_bps,
            "train_seconds": round(train_seconds, 2),
            **metrics,
        })
    agent.close()
    return rows


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

_METRIC_COLS = (
    "net_logret", "gross_logret", "cost_paid", "cum_return",
    "ann_sharpe", "max_drawdown", "mean_turnover", "hit_rate",
)


def _by_fold(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["fold_id", "cost_bps"])[list(_METRIC_COLS)]
    summary = g.agg(["mean", "std"])
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    return summary.reset_index()


def _paired(df: pd.DataFrame, with_bps: float, without_bps: float) -> pd.DataFrame:
    a = df[df["cost_bps"] == with_bps].set_index(["fold_id", "seed"])
    b = df[df["cost_bps"] == without_bps].set_index(["fold_id", "seed"])
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    diff = (a[list(_METRIC_COLS)] - b[list(_METRIC_COLS)]).reset_index()
    diff = diff.rename(columns={c: f"d_{c}" for c in _METRIC_COLS})
    return diff


def _summary(df: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    out_rows = []
    for cost_bps, sub in df.groupby("cost_bps"):
        row = {"cost_bps": cost_bps, "n_runs": len(sub)}
        for c in _METRIC_COLS:
            row[f"{c}_mean"] = sub[c].mean()
            row[f"{c}_std"] = sub[c].std()
        out_rows.append(row)
    by_cost = pd.DataFrame(out_rows)
    paired_row = {"cost_bps": "paired_diff (with - without)", "n_runs": len(paired)}
    for c in _METRIC_COLS:
        paired_row[f"{c}_mean"] = paired[f"d_{c}"].mean()
        paired_row[f"{c}_std"] = paired[f"d_{c}"].std()
    by_cost = pd.concat([by_cost, pd.DataFrame([paired_row])], ignore_index=True)
    return by_cost


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker-a", default="PSX")
    parser.add_argument("--ticker-b", default="MPC")
    parser.add_argument("--overall-start", default="2018-01-01")
    parser.add_argument("--overall-end",   default="2024-12-31")
    parser.add_argument("--train-years",   type=int, default=3)
    parser.add_argument("--test-months",   type=int, default=6)
    parser.add_argument("--step-months",   type=int, default=6)
    parser.add_argument("--zscore-window", type=int, default=50)
    parser.add_argument("--source", choices=("yahoo", "synthetic"), default="synthetic",
                        help="'synthetic' (tier-3 protocol): calibrate the DGP once on "
                             "the cal window, train ONE agent per (seed,cost), eval it "
                             "across every fold's real OOS test window. 'yahoo' (legacy): "
                             "retrain per fold on each fold's real train window.")
    parser.add_argument("--translator",
                        choices=("constrained", "partial", "levered",
                                 "hedged_constrained", "hedged_partial",
                                 "hedged_levered"),
                        default="constrained",
                        help="sizing constraint to evaluate (run once per translator to "
                             "compare; the core research axis)")
    parser.add_argument("--cal-start", default=None,
                        help="synthetic DGP calibration window start "
                             "(default: first fold's train_start)")
    parser.add_argument("--cal-end", default=None,
                        help="synthetic DGP calibration window end "
                             "(default: first fold's train_end)")
    parser.add_argument("--episode-length", type=int, default=252)
    parser.add_argument("--train-steps",   type=int, default=10_000)
    parser.add_argument("--n-envs",        type=int, default=4,
                        help="parallel envs *within* one run (ignored when "
                             "--n-jobs > 1, see note below)")
    parser.add_argument("--n-jobs",        type=int, default=1,
                        help="run independent (fold,seed,cost) cells in parallel "
                             "across this many processes. Keep n_jobs * n_envs <= "
                             "CPU cores. When >1, per-run n_envs is forced to 1 to "
                             "avoid nested multiprocessing (default 1 = sequential)")
    parser.add_argument("--seeds",         type=int, default=5)
    parser.add_argument("--cost-bps",      type=float, nargs="+", default=[0.0, 10.0],
                        help="conditions to evaluate (default ablation: 0 vs 10 bps)")
    parser.add_argument("--algo", default="ppo", choices=["ppo", "a2c"],
                        help="policy-optimisation algorithm (default ppo). Run "
                             "once per algo (separate --out dirs) to compare.")
    parser.add_argument("--net-arch", type=int, nargs="+", default=[32, 32])
    parser.add_argument("--out", default="walk_forward_results",
                        help="output directory relative to repo root")
    parser.add_argument("--dry-run", action="store_true",
                        help="print folds and run plan, don't train")
    args = parser.parse_args()

    tickers = (args.ticker_a, args.ticker_b)
    feature_keys = ("z_score", "dz", "spread_vol")
    folds = make_walk_forward_folds(
        args.overall_start, args.overall_end,
        train_years=args.train_years, test_months=args.test_months,
        step_months=args.step_months,
    )
    seeds = list(range(args.seeds))
    costs = [float(c) for c in args.cost_bps]

    # Single calibration window for the synthetic DGP (defaults to fold 0's train).
    cal_start = args.cal_start or folds[0].train_start
    cal_end = args.cal_end or folds[0].train_end

    print("\nFolds:")
    for f in folds:
        print(f"  #{f.fold_id}  train {f.train_start} .. {f.train_end}  ->  "
              f"test {f.test_start} .. {f.test_end}")
    n_jobs = max(1, args.n_jobs)
    # Outer parallelism (across independent runs) and inner env parallelism would
    # nest multiprocessing; on Windows spawn that deadlocks. Pick one.
    per_run_n_envs = 1 if n_jobs > 1 else args.n_envs
    # Synthetic = train-once-per-(seed,cost) then eval across all folds; yahoo =
    # retrain per (fold,seed,cost).
    n_trainings = (len(seeds) * len(costs) if args.source == "synthetic"
                   else len(folds) * len(seeds) * len(costs))
    n_runs = len(folds) * len(seeds) * len(costs)  # eval rows either way
    print(f"\nPlan ({args.source}, translator={args.translator}): "
          f"{len(folds)} folds x {len(seeds)} seeds x {len(costs)} costs"
          f" = {n_runs} eval rows  ({n_trainings} trainings)")
    if args.source == "synthetic":
        print(f"      DGP calibrated once on {cal_start}..{cal_end}; "
              f"frozen agents evaluated across all real OOS folds")
    print(f"      algo={args.algo}  n_jobs={n_jobs}  n_envs(per run)={per_run_n_envs}  "
          f"train_steps={args.train_steps:,}  net_arch={args.net_arch}  "
          f"episode_length={args.episode_length}")

    if args.dry_run:
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = Path(__file__).resolve().parent.parent / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    per_run_path = out_dir / "per_run.csv"

    # Fit beta per fold up front in the main process (cheap, process-cached).
    fold_beta: dict[int, float] = {}
    for fold in folds:
        train_pair = YFinanceCointegratedPair(
            tickers=tickers, start=fold.train_start, end=fold.train_end,
            zscore_window=args.zscore_window, cache_dir=CACHE_DIR,
        )
        train_pair.reset()
        fold_beta[fold.fold_id] = train_pair.beta
        print(f"[fold {fold.fold_id}] beta={train_pair.beta:.4f}  "
              f"train {fold.train_start}..{fold.train_end} "
              f"test {fold.test_start}..{fold.test_end}")

    rows: list[dict] = []
    t_total = time.perf_counter()
    counter = {"i": 0}

    def _log(m: dict):
        counter["i"] += 1
        print(f"  [{counter['i']:3d}/{n_runs}] fold={m['fold_id']} seed={m['seed']} "
              f"cost={m['cost_bps']:>5.1f}bps  net={m['net_logret']:+.4f}  "
              f"sharpe={m['ann_sharpe']:+.2f}  DD={m['max_drawdown']*100:+.1f}%  "
              f"turnover={m['mean_turnover']:.3f}  ({m['train_seconds']:.1f}s train)")

    if args.source == "synthetic":
        # Calibrate the DGP ONCE in the main process; `cal` is picklable floats.
        cal = calibrate_pair_dgp(
            tickers=tickers, start=cal_start, end=cal_end,
            zscore_window=args.zscore_window, cache_dir=CACHE_DIR,
        )
        print(f"[dgp]   calibrated on {cal_start}..{cal_end}: phi={cal['phi']:.4f} "
              f"half_life={cal['half_life']:.1f}d sigma_b={cal['sigma_b']:.4f} "
              f"vol_mult={cal['vol_mult']:.2f}")
        synth_kwargs = dict(
            folds=folds, fold_beta=fold_beta, cal=cal,
            cal_start=cal_start, cal_end=cal_end,
            tickers=tickers, zscore_window=args.zscore_window,
            feature_keys=feature_keys, episode_length=args.episode_length,
            train_steps=args.train_steps, n_envs=per_run_n_envs,
            net_arch=tuple(args.net_arch), translator=args.translator, algo=args.algo,
        )
        cells = [(seed, cost) for seed in seeds for cost in costs]
        if n_jobs == 1:
            for seed, cost in cells:
                for m in _run_synth_cell(seed, cost, **synth_kwargs):
                    rows.append(m)
                    _log(m)
                    pd.DataFrame(rows).to_csv(per_run_path, index=False)  # crash-safe
        else:
            with ProcessPoolExecutor(max_workers=n_jobs) as pool:
                futures = [pool.submit(_run_synth_cell, seed, cost, **synth_kwargs)
                           for (seed, cost) in cells]
                for fut in as_completed(futures):
                    for m in fut.result():
                        rows.append(m)
                        _log(m)
                        pd.DataFrame(rows).to_csv(per_run_path, index=False)
    else:
        run_kwargs = dict(
            tickers=tickers, zscore_window=args.zscore_window,
            feature_keys=feature_keys, episode_length=args.episode_length,
            train_steps=args.train_steps, n_envs=per_run_n_envs,
            net_arch=tuple(args.net_arch), translator=args.translator, algo=args.algo,
        )
        tasks = [(fold, seed, cost)
                 for fold in folds for seed in seeds for cost in costs]
        if n_jobs == 1:
            for fold, seed, cost in tasks:
                m = _run_one(fold, seed, cost,
                             beta_train=fold_beta[fold.fold_id], **run_kwargs)
                rows.append(m)
                _log(m)
                pd.DataFrame(rows).to_csv(per_run_path, index=False)  # crash-safe
        else:
            with ProcessPoolExecutor(max_workers=n_jobs) as pool:
                futures = [pool.submit(_run_one, fold, seed, cost,
                                       beta_train=fold_beta[fold.fold_id], **run_kwargs)
                           for (fold, seed, cost) in tasks]
                for fut in as_completed(futures):
                    m = fut.result()
                    rows.append(m)
                    _log(m)
                    pd.DataFrame(rows).to_csv(per_run_path, index=False)

    df = pd.DataFrame(rows)
    by_fold = _by_fold(df)
    paired = _paired(df, with_bps=max(costs), without_bps=min(costs))
    summary = _summary(df, paired)

    by_fold.to_csv(out_dir / "by_fold.csv", index=False)
    paired.to_csv(out_dir / "paired.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)

    print(f"\nTotal wall time: {(time.perf_counter() - t_total)/60:.1f} min")
    print(f"Wrote: {per_run_path}, by_fold.csv, paired.csv, summary.csv")
    print("\n--- summary ---")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
