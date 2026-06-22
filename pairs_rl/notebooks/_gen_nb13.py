"""Generator for 13_constraint_comparison.ipynb.

A clean A/B/C... comparison of the action-constraint families under IDENTICAL
signal / reward / estimator: same synthetic DGP (calibrated on PSX/MPC 2018-2022),
same rolling-OLS hedge estimate, the simple-return reward, 500k train steps.
Only the *action translator* (the constraint on the position the agent may take)
differs across the ten agents. Trains all ten, plots learning curves with
mean +/- std bands (50-episode eval every 50k steps), prints a 200-episode final
summary, and runs a single deterministic out-of-sample pass on REAL 2023 prices.

Run:  python -m pairs_rl.notebooks._gen_nb13
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

cells = []

cells.append(md(r"""# 13 — Constraint-family comparison (in-notebook, overnight)

Compares the **action-constraint families** head-to-head with everything else held
fixed, so any difference is attributable to the constraint alone:

* **same signal / DGP** — synthetic regime-switching pair calibrated on PSX/MPC
  **2018-2022** (`zscore_window=504`, β drift on, halflife 250d).
* **same hedge estimate** — every agent uses **`rolling_ols`** β̂.
* **same reward** — the **simple per-step return** (`reward='pnl'`).
* **same training** — 500k steps, `n_envs=4`, identical PPO hyper-parameters, seed 0.

Only the **action translator** changes. The ten agents:

**Unconstrained** — the agent picks the position freely, with **direction and gross
size decoupled** (the polar parametrisation): direction is the L1-normalised weight
vector (the unit circle in seam-free Cartesian form) and an independent magnitude
control in `[0, 1]` scales the gross budget. This removes the redundancy of the naive
free-weight map, where half the action cube collapses onto full deployment:
* `free_full`    — `||w||₁ = 1` (always fully deployed; samples both legs in
  `[-1, 1]` and normalises, no magnitude control)
* `free_partial`  — `||w||₁ ≤ 1` (can go flat, up to 1×)
* `free_lev3 / free_lev10 / free_lev500` — `||w||₁ ≤ L`, L ∈ {3, 10, 500}

**Constrained (hedged)** — a single control sets the signed hedge `h`; the second
leg is forced to `−β·h` (market-neutral by construction):
* `hedge_full`    — `||w||₁ = 1` (always fully deployed)
* `hedge_partial` — `||w||₁ ≤ 1` (can go flat, up to 1×)
* `hedge_lev3 / hedge_lev10 / hedge_lev500` — `||w||₁ ≤ L`, L ∈ {3, 10, 500}

**Eval:** 50 fresh episodes (held-out seeds) every 50k steps → learning curves with
mean ± 1 std bands; a 200-episode synthetic summary at the end; then a single
deterministic pass on **real 2023 prices** (504d warm-up consumes 2021-2022; β
pinned to the 2018-2022 calibration, no look-ahead). All Sharpes are **excess over
rf=0.05**. Trained models are saved to `models/13_constraint_comparison/`."""))

cells.append(code(r"""%load_ext autoreload
%autoreload 2

import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd()
while ROOT.name and not (ROOT / 'pairs_rl').is_dir():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CACHE = ROOT / '.cache' / 'pairs_rl'
MODELS_DIR = ROOT / 'models' / '13_constraint_comparison'
MODELS_DIR.mkdir(parents=True, exist_ok=True)

from pairs_rl.data import calibrate_pair_dgp
from pairs_rl.env_factory import make_pair_env_factory
from pairs_rl.agent import make_agent
from pairs_rl.diagnostics import rollout, summarize, metrics_table, annualized_daily_sharpe

# --- experiment config (held FIXED across all agents; only the constraint changes) ---
TICKER_A, TICKER_B     = 'PSX', 'MPC'
TRAIN_START, TRAIN_END = '2018-01-01', '2022-12-31'
# real OOS: fetch from 2021 so the 504d rolling-z is warm before trading ~2023
TEST_FETCH_START, TEST_FETCH_END = '2021-01-01', '2023-12-31'

TRAIN_STEPS   = 500_000
N_CHUNKS      = 10          # eval every TRAIN_STEPS/N_CHUNKS = 50k steps
N_CURVE_EP    = 50          # eval episodes per checkpoint (mean +/- std bands)
N_FINAL_EP    = 200         # final synthetic summary eval
N_ENVS        = 4
SEED          = 0

REWARD        = 'pnl'       # simple per-step return reward
BETA_HAT      = 'rolling_ols'
BETA_DRIFT    = 0.25
BETA_HALFLIFE = 250.0
OLS_WINDOW    = 126
KALMAN_DELTA  = 1e-4
KALMAN_OBSVAR = 1e-3
EPISODE_LEN   = 252
ZSCORE_WINDOW = 504
WARMUP_STEPS  = 0
TC_BPS        = 0.0
RF            = 0.05

cal = calibrate_pair_dgp(
    tickers=(TICKER_A, TICKER_B), start=TRAIN_START, end=TRAIN_END,
    zscore_window=ZSCORE_WINDOW, cache_dir=CACHE, beta_mode='returns',
)
print(f"beta_center={cal['beta']:.4f}  half_life={cal['half_life']:.1f}d  "
      f"theta={cal['theta']:.3f}  vol_mult={cal['vol_mult']:.2f}")
print(f"models -> {MODELS_DIR}")"""))

cells.append(md(r"""## The ten agents + shared builders

`train_factory` builds the synthetic training env (rolling-OLS hedge, simple-return
reward) and `real_factory` the yahoo OOS env (β fixed at the calibration value).
Both differ across agents *only* in `translator` / `max_leverage`. `make_ppo` is the
same PPO recipe used throughout the trial notebook (`n_steps = 1024 / n_envs`)."""))

cells.append(code(r"""# unconstrained = free direction + decoupled gross (polar); constrained = single hedge control (leg2 = -beta*h)
AGENTS = [
    dict(name='free_full',     family='unconstrained', translator='polar_constrained', max_leverage=1.0),
    dict(name='free_partial',  family='unconstrained', translator='polar_partial', max_leverage=1.0),
    dict(name='free_lev3',     family='unconstrained', translator='polar_levered', max_leverage=3.0),
    dict(name='free_lev10',    family='unconstrained', translator='polar_levered', max_leverage=10.0),
    dict(name='free_lev500',   family='unconstrained', translator='polar_levered', max_leverage=500.0),
    dict(name='hedge_full',    family='constrained',   translator='hedged_constrained', max_leverage=1.0),
    dict(name='hedge_partial', family='constrained',   translator='hedged_partial',     max_leverage=1.0),
    dict(name='hedge_lev3',    family='constrained',   translator='hedged_levered',     max_leverage=3.0),
    dict(name='hedge_lev10',   family='constrained',   translator='hedged_levered',     max_leverage=10.0),
    dict(name='hedge_lev500',  family='constrained',   translator='hedged_levered',     max_leverage=500.0),
]


def train_factory(cfg, seed):
    # synthetic training factory: rolling_ols hedge, simple-return reward
    return make_pair_env_factory(
        source='synthetic', cal=cal, tickers=(TICKER_A, TICKER_B),
        start=TRAIN_START, end=TRAIN_END, zscore_window=ZSCORE_WINDOW,
        episode_length=EPISODE_LEN, transaction_cost_bps=TC_BPS, reward=REWARD,
        translator=cfg['translator'], max_leverage=cfg['max_leverage'],
        synthetic_seed=seed, beta_drift=BETA_DRIFT, beta_halflife=BETA_HALFLIFE,
        beta_hat=BETA_HAT, kalman_delta=KALMAN_DELTA, kalman_obs_var=KALMAN_OBSVAR,
        ols_window=OLS_WINDOW, warmup_steps=WARMUP_STEPS, risk_free_rate=RF,
        cache_dir=CACHE,
    )


def real_factory(cfg):
    # real (yahoo) OOS factory: 504d warm-up then trade ~2023; beta fixed on train
    return make_pair_env_factory(
        source='yahoo', tickers=(TICKER_A, TICKER_B),
        start=TEST_FETCH_START, end=TEST_FETCH_END, zscore_window=ZSCORE_WINDOW,
        beta=float(cal['beta']), random_start=False,
        episode_length=EPISODE_LEN, transaction_cost_bps=TC_BPS, reward=REWARD,
        translator=cfg['translator'], max_leverage=cfg['max_leverage'],
        risk_free_rate=RF, cache_dir=CACHE,
    )


def make_ppo(fac, n_envs, seed):
    n_steps = max(256, 1024 // max(1, n_envs))  # ~1024 batch per update
    return make_agent(
        'ppo', env_fn=fac, n_envs=n_envs, normalize_obs=True,
        normalize_reward=True, seed=seed,
        ppo_kwargs={
            'n_steps': n_steps, 'batch_size': 64, 'learning_rate': 3e-4,
            'gamma': 0.99, 'gae_lambda': 0.95, 'clip_range': 0.2,
            'ent_coef': 0.0, 'verbose': 0,
        },
    )"""))

cells.append(md(r"""## Train all ten (the long pole)

Each agent: 500k steps in 10 chunks of 50k; after every chunk, 50 held-out eval
episodes feed the learning-curve bands. At the end: a 200-episode synthetic eval,
the model is **saved**, and a single deterministic pass on real 2023 prices is run
while the trained obs-normalisation is live (so it is applied correctly OOS)."""))

cells.append(code(r"""def eval_point(agent, eval_fac, n_ep, seed0=20_000):
    # rollout -> summary, plus mean/std of per-episode return for the bands
    res = rollout(agent, eval_fac, n_ep=n_ep, seed0=seed0, max_steps=EPISODE_LEN + 5)
    s = summarize(res, rf=RF)
    cr = np.asarray(res['cumret'], dtype=float)
    cr = cr[np.isfinite(cr)]
    s['cumret_mean'] = float(cr.mean()) if cr.size else float('nan')
    s['cumret_std']  = float(cr.std(ddof=1)) if cr.size > 1 else 0.0
    return s


curves, final, real_rows, real_paths = {}, {}, {}, {}
per = max(1, TRAIN_STEPS // N_CHUNKS)
T0 = time.time()
for cfg in AGENTS:
    name = cfg['name']
    fac = train_factory(cfg, SEED)
    eval_fac = train_factory(cfg, SEED + 777)
    agent = make_ppo(fac, N_ENVS, SEED)
    done, cur, t0 = 0, [], time.time()
    print(f"=== {name:>13} | {cfg['translator']} (L={cfg['max_leverage']:g}) ===", flush=True)
    for _ in range(N_CHUNKS):
        agent.learn(total_timesteps=per)
        done += per
        s = eval_point(agent, eval_fac, N_CURVE_EP)
        cur.append((done, s))
        print(f"  step {done:>9,}  ret={s['cumret_mean']:+.3f}+/-{s['cumret_std']:.3f}  "
              f"sharpe_d={s['sharpe_daily']:+.2f}  blow={s['blow_rate']:.3f}  "
              f"gross={s['mean_gross']:.2f}", flush=True)
    curves[name] = cur
    # final 200-ep synthetic eval on a CLEAN held-out seed block
    final[name] = eval_point(agent, eval_fac, N_FINAL_EP, seed0=50_000)
    # save model + VecNormalize stats
    agent.save(str(MODELS_DIR / name))
    # real-data OOS pass (agent + trained obs-norm still live)
    try:
        rres = rollout(agent, real_factory(cfg), n_ep=1, seed0=0,
                       max_steps=EPISODE_LEN + 5, collect_paths=1)
        # single ~248-step pass is just shy of the 252-step floor in
        # annualized_daily_sharpe, so compute a plain annualized daily Sharpe here.
        sr = np.asarray(rres['step_r'], dtype=float); sr = sr[np.isfinite(sr)]
        rf_step = np.log1p(RF) / 252.0
        sharpe_d = (float((sr.mean() - rf_step) / sr.std(ddof=1) * np.sqrt(252.0))
                    if sr.size > 2 and sr.std(ddof=1) > 1e-12 else float('nan'))
        real_rows[name] = dict(
            cumret=float(rres['cumret'][0]),
            sharpe_daily=sharpe_d,
            blow=float(rres['blow_rate']),
            mean_gross=float(rres['mean_gross']),
        )
        real_paths[name] = rres['paths'][0] if rres['paths'] else None
        print(f"  [real 2023] ret={real_rows[name]['cumret']:+.3f}  "
              f"sharpe_d={real_rows[name]['sharpe_daily']:+.2f}  "
              f"gross={real_rows[name]['mean_gross']:.2f}", flush=True)
    except Exception as e:
        real_rows[name], real_paths[name] = None, None
        print(f"  [real 2023] FAILED: {type(e).__name__}: {e}", flush=True)
    agent.close()
    print(f"  -> saved {name}, {time.time() - t0:.0f}s\n", flush=True)
print(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")"""))

cells.append(md(r"""## Resume an interrupted run

If the kernel died part-way through the training loop above (sleep, crash, …), run
**this cell instead** to continue from a chosen agent onward — it does NOT retrain the
agents before `RESUME_FROM`. It keeps any in-memory `curves` / `final` / `real_rows`
results and appends the rest, training + saving each remaining model exactly as the
loop above does.

With `RELOAD_BEFORE = True`, it first **reloads the already-saved earlier models** from
`models/13_constraint_comparison/` and recomputes their 200-episode synthetic eval +
real-2023 pass (no retraining), so the final summary table and real-data plots are
complete across all agents. The per-checkpoint learning *curves* (the ±std bands) for
those agents cannot be reconstructed without retraining — they stay blank, but every
other panel/table is filled in.

Prereq: run the **imports/config** and **builders** (`AGENTS`, factories, `make_ppo`)
cells first. The plot/summary cells below are tolerant of missing agents, so they show
whatever is available."""))

cells.append(code(r"""# --- RESUME: train from RESUME_FROM onward; reload earlier saved models for the summary ---
RESUME_FROM   = 'free_lev10'
RELOAD_BEFORE = True   # reload already-saved earlier agents (no retrain) so the final
                       # summary + real-2023 plots are complete; curves stay blank

# keep anything already computed this session; otherwise start fresh
curves     = globals().get('curves', {})
final      = globals().get('final', {})
real_rows  = globals().get('real_rows', {})
real_paths = globals().get('real_paths', {})


def eval_point(agent, eval_fac, n_ep, seed0=20_000):
    res = rollout(agent, eval_fac, n_ep=n_ep, seed0=seed0, max_steps=EPISODE_LEN + 5)
    s = summarize(res, rf=RF)
    cr = np.asarray(res['cumret'], dtype=float); cr = cr[np.isfinite(cr)]
    s['cumret_mean'] = float(cr.mean()) if cr.size else float('nan')
    s['cumret_std']  = float(cr.std(ddof=1)) if cr.size > 1 else 0.0
    return s


def real_eval(agent, cfg):
    # single deterministic real-2023 pass; returns (row, equity_path) or (None, None)
    try:
        rres = rollout(agent, real_factory(cfg), n_ep=1, seed0=0,
                       max_steps=EPISODE_LEN + 5, collect_paths=1)
        sr = np.asarray(rres['step_r'], dtype=float); sr = sr[np.isfinite(sr)]
        rf_step = np.log1p(RF) / 252.0
        sharpe_d = (float((sr.mean() - rf_step) / sr.std(ddof=1) * np.sqrt(252.0))
                    if sr.size > 2 and sr.std(ddof=1) > 1e-12 else float('nan'))
        row = dict(cumret=float(rres['cumret'][0]), sharpe_daily=sharpe_d,
                   blow=float(rres['blow_rate']), mean_gross=float(rres['mean_gross']))
        return row, (rres['paths'][0] if rres['paths'] else None)
    except Exception as e:
        print(f"    [real 2023] FAILED: {type(e).__name__}: {e}", flush=True)
        return None, None


def reload_agent(cfg):
    # rebuild a 1-env shell, then load the saved weights + VecNormalize obs-stats
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    agent = make_ppo(train_factory(cfg, SEED), 1, SEED)
    agent.model = PPO.load(str(MODELS_DIR / f"{cfg['name']}.zip"), env=agent.vec_env)
    vn = MODELS_DIR / f"{cfg['name']}.vecnorm.pkl"
    if vn.exists():
        agent.vec_env = VecNormalize.load(str(vn), agent.vec_env.venv)
        agent.vec_env.training = False      # freeze running stats during eval
        agent.vec_env.norm_reward = False
    return agent


_names = [c['name'] for c in AGENTS]
_start = _names.index(RESUME_FROM)

# (1) reload already-trained earlier agents so the summary/real plots are complete
if RELOAD_BEFORE:
    for cfg in AGENTS[:_start]:
        name = cfg['name']
        if name in final:
            continue  # still in memory this session, nothing to reload
        if not (MODELS_DIR / f"{name}.zip").exists():
            print(f"[reload] {name}: no saved model on disk, skipping", flush=True)
            continue
        agent = reload_agent(cfg)
        final[name] = eval_point(agent, train_factory(cfg, SEED + 777), N_FINAL_EP, seed0=50_000)
        real_rows[name], real_paths[name] = real_eval(agent, cfg)
        agent.close()
        _rr = real_rows[name]['cumret'] if real_rows[name] else float('nan')
        print(f"[reload] {name}: final ret={final[name]['cumret_mean']:+.3f}  "
              f"real ret={_rr:+.3f}", flush=True)

# (2) train from RESUME_FROM onward
_todo = AGENTS[_start:]
print(f"\nresuming at {RESUME_FROM} (#{_start + 1}/{len(AGENTS)}); "
      f"training {len(_todo)}: {[c['name'] for c in _todo]}\n", flush=True)

per = max(1, TRAIN_STEPS // N_CHUNKS)
T0 = time.time()
for cfg in _todo:
    name = cfg['name']
    fac = train_factory(cfg, SEED)
    eval_fac = train_factory(cfg, SEED + 777)
    agent = make_ppo(fac, N_ENVS, SEED)
    done, cur, t0 = 0, [], time.time()
    print(f"=== {name:>13} | {cfg['translator']} (L={cfg['max_leverage']:g}) ===", flush=True)
    for _ in range(N_CHUNKS):
        agent.learn(total_timesteps=per)
        done += per
        s = eval_point(agent, eval_fac, N_CURVE_EP)
        cur.append((done, s))
        print(f"  step {done:>9,}  ret={s['cumret_mean']:+.3f}+/-{s['cumret_std']:.3f}  "
              f"sharpe_d={s['sharpe_daily']:+.2f}  blow={s['blow_rate']:.3f}  "
              f"gross={s['mean_gross']:.2f}", flush=True)
    curves[name] = cur
    final[name] = eval_point(agent, eval_fac, N_FINAL_EP, seed0=50_000)
    agent.save(str(MODELS_DIR / name))
    real_rows[name], real_paths[name] = real_eval(agent, cfg)
    if real_rows[name] is not None:
        print(f"  [real 2023] ret={real_rows[name]['cumret']:+.3f}  "
              f"sharpe_d={real_rows[name]['sharpe_daily']:+.2f}  "
              f"gross={real_rows[name]['mean_gross']:.2f}", flush=True)
    agent.close()
    print(f"  -> saved {name}, {time.time() - t0:.0f}s\n", flush=True)
print(f"RESUME DONE in {(time.time() - T0) / 60:.1f} min")"""))

cells.append(md(r"""## Learning curves — mean ± std bands, split by family

Four panels per family: mean episode return (with ±1 std band over the 50 eval
episodes), daily Newey-West Sharpe, blow-up rate, and mean gross exposure. Read the
gross/blow panels together with return: the leverage caps should show themselves as
higher gross → fatter tails → higher blow-up, and whether that buys any Sharpe."""))

cells.append(code(r"""FAMILIES = ['unconstrained', 'constrained']
PANELS = ['mean episode return (+/-1 std)', 'Sharpe (daily, NW)',
          'blow-up rate', 'mean gross exposure']
for fam in FAMILIES:
    names = [c['name'] for c in AGENTS if c['family'] == fam and c['name'] in curves]
    if not names:
        continue
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.3))
    for nm in names:
        steps = np.array([d for d, _ in curves[nm]])
        mu = np.array([s['cumret_mean'] for _, s in curves[nm]])
        sd = np.array([s['cumret_std'] for _, s in curves[nm]])
        ax[0].plot(steps, mu, marker='o', label=nm)
        ax[0].fill_between(steps, mu - sd, mu + sd, alpha=0.15)
        ax[1].plot(steps, [s['sharpe_daily'] for _, s in curves[nm]], marker='o', label=nm)
        ax[2].plot(steps, [s['blow_rate'] for _, s in curves[nm]], marker='o', label=nm)
        ax[3].plot(steps, [s['mean_gross'] for _, s in curves[nm]], marker='o', label=nm)
    for a, title in zip(ax, PANELS):
        a.set_title(title); a.set_xlabel('train steps')
        a.axhline(0, color='grey', lw=0.6); a.legend(fontsize=8)
    fig.suptitle(f'{fam} family', fontsize=13)
    fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Final synthetic summary (200 episodes, held-out seeds)"""))

cells.append(code(r"""order = [c['name'] for c in AGENTS if c['name'] in final]
tbl = metrics_table({nm: final[nm] for nm in order})
print(f'=== final synthetic metrics: {N_FINAL_EP} ep, rf={RF:g}, '
      f'{TRAIN_STEPS:,} steps, reward={REWARD}, beta_hat={BETA_HAT} ===')
print(tbl.to_string())"""))

cells.append(md(r"""## Out-of-sample test on real 2023 prices (single deterministic pass)

Each synthetic-trained agent rolled once over real PSX/MPC 2023 (β pinned to the
2018-2022 calibration; the 504d rolling-z warm-up consumes 2021-2022). One episode,
so cross-episode vol/Sharpe is undefined — we report the realized **equity curve**,
total return, a plain **annualized daily Sharpe** (the ~248-step year is just shy of
the 252-step floor in the NW estimator), blow-up flag, and mean gross. This is a
sanity check that the synthetic-trained policy transfers, not a powered backtest."""))

cells.append(code(r"""FAM_STYLE = {'unconstrained': ('-', '#1f77b4'),
             'constrained': ('--', '#d62728')}
have = [c['name'] for c in AGENTS if real_rows.get(c['name']) is not None]
fam_of = {c['name']: c['family'] for c in AGENTS}
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for cfg in AGENTS:
    nm = cfg['name']; p = real_paths.get(nm)
    if p is None:
        continue
    ls, _ = FAM_STYLE[cfg['family']]
    ax[0].plot(np.exp(np.asarray(p)) - 1.0, ls=ls, label=nm)  # cum log-equity -> simple
ax[0].set_title('real 2023: cumulative return'); ax[0].set_xlabel('trading day')
ax[0].set_ylabel('cumulative return'); ax[0].axhline(0, color='grey', lw=0.6)
ax[0].legend(fontsize=8)
ax[1].bar(range(len(have)), [real_rows[n]['cumret'] for n in have],
          color=[FAM_STYLE[fam_of[n]][1] for n in have])
ax[1].set_xticks(range(len(have))); ax[1].set_xticklabels(have, rotation=45, ha='right')
ax[1].set_title('real 2023: total return'); ax[1].axhline(0, color='grey', lw=0.6)
fig.tight_layout(); plt.show()

real_tbl = pd.DataFrame(
    {n: [real_rows[n]['cumret'], real_rows[n]['sharpe_daily'],
         real_rows[n]['blow'], real_rows[n]['mean_gross']] for n in have},
    index=['total return', 'Sharpe (daily,NW)', 'blow-up', 'mean gross'],
).round(3)
print('=== real-data OOS (~2023, single deterministic pass) ===')
print(real_tbl.to_string())"""))

cells.append(md(r"""## Real-data evaluation over multiple windows (in-sample + rolling 6-month)

A broader real-data read than the single 2023 pass above. Each saved model is reloaded
(weights + frozen VecNormalize obs-stats) and rolled deterministically over several real
PSX/MPC windows, β pinned to the 2018-2022 calibration throughout:

* **In-sample (2018-2022)** — the *same* window the synthetic DGP was calibrated on.
  We fetch from 2016 so the 504d rolling-z is warm by 2018, then trade all of 2018-2022.
  This is the sanity floor: if the policy can't trade the regime it was tuned to, nothing
  downstream matters.
* **Rolling 6-month windows, 2022 → now** — each window fetches 2 years of prior prices
  (≈504 trading days) to prime the rolling-z, then trades just that 6-month block. Across
  the ~8-9 windows we get a small *distribution* of out-of-sample outcomes per agent
  (mean ± std of window return / Sharpe), instead of a single point estimate.

Each window is one episode (`episode_length=None` → runs to the end of the fetched data),
so per-window Sharpe is the plain annualized daily Sharpe (the NW estimator's 252-step
floor isn't met by a ~126-day block). Beta is **not** refit per window — pinning it
matches the hedge relationship the agent was trained on and avoids per-window look-ahead."""))

cells.append(code(r"""import pandas as pd

# in-sample window first, then rolling 6-month blocks from 2022 to now (each with a
# ~2yr fetch lead so the 504d rolling-z is warm before the block starts to trade)
WINDOWS = [dict(label='2018-2022 (in-sample)', fetch_start='2016-01-01',
                fetch_end='2022-12-31', max_steps=2000)]
for _ws in pd.date_range('2022-01-01', '2026-01-01', freq='6MS'):
    _we = _ws + pd.DateOffset(months=6)
    _fs = _ws - pd.DateOffset(years=2)
    WINDOWS.append(dict(label=_ws.strftime('%Y-%m'),
                        fetch_start=_fs.strftime('%Y-%m-%d'),
                        fetch_end=_we.strftime('%Y-%m-%d'), max_steps=200))
SIX_COLS = [w['label'] for w in WINDOWS if not w['label'].endswith('(in-sample)')]
print(f"{len(WINDOWS)} windows: {[w['label'] for w in WINDOWS]}")


def load_saved_agent(cfg):
    # rebuild a 1-env shell, load saved weights + frozen VecNormalize obs-stats
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    a = make_ppo(train_factory(cfg, SEED), 1, SEED)
    a.model = PPO.load(str(MODELS_DIR / f"{cfg['name']}.zip"), env=a.vec_env)
    vn = MODELS_DIR / f"{cfg['name']}.vecnorm.pkl"
    if vn.exists():
        a.vec_env = VecNormalize.load(str(vn), a.vec_env.venv)
        a.vec_env.training = False
        a.vec_env.norm_reward = False
    return a


def window_factory(cfg, fetch_start, fetch_end):
    # real yahoo env spanning [fetch_start, fetch_end]; episode runs to data end
    return make_pair_env_factory(
        source='yahoo', tickers=(TICKER_A, TICKER_B),
        start=fetch_start, end=fetch_end, zscore_window=ZSCORE_WINDOW,
        beta=float(cal['beta']), random_start=False, episode_length=None,
        transaction_cost_bps=TC_BPS, reward=REWARD,
        translator=cfg['translator'], max_leverage=cfg['max_leverage'],
        risk_free_rate=RF, cache_dir=CACHE,
    )


rf_step = np.log1p(RF) / 252.0
win_ret, win_shp, win_gross = {}, {}, {}
for cfg in AGENTS:
    name = cfg['name']
    if not (MODELS_DIR / f"{name}.zip").exists():
        print(f"skip {name}: no saved model on disk", flush=True)
        continue
    agent = load_saved_agent(cfg)
    rr, ss, gg = {}, {}, {}
    for w in WINDOWS:
        try:
            res = rollout(agent, window_factory(cfg, w['fetch_start'], w['fetch_end']),
                          n_ep=1, seed0=0, max_steps=w['max_steps'])
            sr = np.asarray(res['step_r'], dtype=float); sr = sr[np.isfinite(sr)]
            shp = (float((sr.mean() - rf_step) / sr.std(ddof=1) * np.sqrt(252.0))
                   if sr.size > 2 and sr.std(ddof=1) > 1e-12 else float('nan'))
            rr[w['label']] = float(res['cumret'][0])
            ss[w['label']] = shp
            gg[w['label']] = float(res['mean_gross'])
        except Exception as e:
            rr[w['label']] = ss[w['label']] = gg[w['label']] = float('nan')
            print(f"  {name} @ {w['label']} FAILED: {type(e).__name__}: {e}", flush=True)
    win_ret[name], win_shp[name], win_gross[name] = rr, ss, gg
    agent.close()
    print(f"done {name}", flush=True)

cols = [w['label'] for w in WINDOWS]
ret_df = pd.DataFrame(win_ret).T[cols]
shp_df = pd.DataFrame(win_shp).T[cols]
ret_df.insert(len(ret_df.columns), '6mo mean', ret_df[SIX_COLS].mean(axis=1))
ret_df.insert(len(ret_df.columns), '6mo std', ret_df[SIX_COLS].std(axis=1, ddof=1))
shp_df.insert(len(shp_df.columns), '6mo mean', shp_df[SIX_COLS].mean(axis=1))
print('\n=== per-window total return (in-sample + 6-month blocks) ===')
print(ret_df.round(3).to_string())
print('\n=== per-window annualized daily Sharpe ===')
print(shp_df.round(2).to_string())"""))

cells.append(code(r"""# visualize: 6-month-window return distribution per agent + in-sample bar + return heatmap
FAM_COLOR = {'unconstrained': '#1f77b4', 'constrained': '#d62728'}
fam_of = {c['name']: c['family'] for c in AGENTS}
present = [n for n in ret_df.index]
colors = [FAM_COLOR[fam_of[n]] for n in present]

fig, ax = plt.subplots(1, 3, figsize=(22, 5))
# (1) mean +/- std of 6-month-window return per agent
ax[0].bar(range(len(present)), ret_df.loc[present, '6mo mean'],
          yerr=ret_df.loc[present, '6mo std'], capsize=3, color=colors)
ax[0].set_xticks(range(len(present))); ax[0].set_xticklabels(present, rotation=45, ha='right')
ax[0].set_title('6-month-window return: mean +/- 1 std'); ax[0].axhline(0, color='grey', lw=0.6)
# (2) in-sample 2018-2022 total return per agent
isc = '2018-2022 (in-sample)'
ax[1].bar(range(len(present)), ret_df.loc[present, isc], color=colors)
ax[1].set_xticks(range(len(present))); ax[1].set_xticklabels(present, rotation=45, ha='right')
ax[1].set_title('in-sample 2018-2022: total return'); ax[1].axhline(0, color='grey', lw=0.6)
# (3) heatmap of per-window return (6-month blocks)
M = ret_df.loc[present, SIX_COLS].to_numpy(dtype=float)
vmax = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1.0
im = ax[2].imshow(M, aspect='auto', cmap='RdYlGn', vmin=-vmax, vmax=vmax)
ax[2].set_xticks(range(len(SIX_COLS))); ax[2].set_xticklabels(SIX_COLS, rotation=45, ha='right')
ax[2].set_yticks(range(len(present))); ax[2].set_yticklabels(present)
ax[2].set_title('per 6-month-window return'); fig.colorbar(im, ax=ax[2], fraction=0.046)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## (1) Directional vs market-neutral — signed net exposure

Tests the hypothesis behind the unconstrained edge: are the free agents actually doing
stat-arb, or just taking a **directional tilt** that paid in the 2022-2025 energy tape?
For each window we roll the saved model and record the signed **net** dollar exposure
`net = w_a + w_b` each step. A market-neutral hedge `w = [h, -β·h]` nets to `h·(1-β) ≈
0.27·h` (small); a directional book shows a large, persistent `|net|`. The summary
`|net|/gross` is the tell: **~0 = market-neutral, ~1 = outright directional.**"""))

cells.append(code(r"""def net_pass(agent, fac, max_steps):
    # one deterministic pass; mean signed net (w_a+w_b) and mean gross over the window
    env = fac()
    obs, _ = env.reset(seed=0)
    nets, gross = [], []
    for _ in range(max_steps):
        act, _ = agent.predict(obs, deterministic=True)
        obs, _r, term, trunc, info = env.step(act)
        pos = np.asarray(info.get('final_position', [np.nan, np.nan]), dtype=float)
        nets.append(float(np.sum(pos)))
        gross.append(float(info.get('gross_exposure', np.nan)))
        if term or trunc:
            break
    mn = float(np.nanmean(nets)) if nets else float('nan')
    mg = float(np.nanmean(gross)) if gross else float('nan')
    return mn, mg


net_rows, dir_ratio = {}, {}
for cfg in AGENTS:
    name = cfg['name']
    if not (MODELS_DIR / f"{name}.zip").exists():
        continue
    agent = load_saved_agent(cfg)
    nr, gg = {}, {}
    for w in WINDOWS:
        try:
            mn, mg = net_pass(agent, window_factory(cfg, w['fetch_start'], w['fetch_end']),
                              w['max_steps'])
        except Exception as e:
            mn, mg = float('nan'), float('nan')
            print(f"  {name} @ {w['label']} FAILED: {type(e).__name__}: {e}", flush=True)
        nr[w['label']], gg[w['label']] = mn, mg
    net_rows[name] = nr
    _n = np.array([nr[c] for c in SIX_COLS], float)
    _g = np.array([gg[c] for c in SIX_COLS], float)
    dir_ratio[name] = (float(np.nanmean(np.abs(_n)) / np.nanmean(_g))
                       if np.nanmean(_g) > 1e-9 else float('nan'))
    agent.close()
    print(f"done {name}", flush=True)

net_df = pd.DataFrame(net_rows).T[[w['label'] for w in WINDOWS]]
net_df['6mo mean net'] = net_df[SIX_COLS].mean(axis=1)
net_df['|net|/gross'] = pd.Series(dir_ratio)
print('\n=== signed NET exposure per window (w_a + w_b; ~0 = market-neutral) ===')
print(net_df.round(3).to_string())

# L=500 agents blow up every scale (gross ~300, instant ruin) -> drop from PLOTS only
EXCLUDE_PLOT = {'free_lev500', 'hedge_lev500'}
present = [n for n in net_df.index if n not in EXCLUDE_PLOT]
fam_of = {c['name']: c['family'] for c in AGENTS}
FAM_COLOR = {'unconstrained': '#1f77b4', 'constrained': '#d62728'}
colors = [FAM_COLOR[fam_of[n]] for n in present]
fig, ax = plt.subplots(1, 2, figsize=(17, 5))
ax[0].bar(range(len(present)), net_df.loc[present, '|net|/gross'], color=colors)
ax[0].set_xticks(range(len(present))); ax[0].set_xticklabels(present, rotation=45, ha='right')
ax[0].set_title('directionality:  mean|net| / mean gross   (0=neutral, 1=directional)')
ax[0].axhline(0, color='grey', lw=0.6)
M = net_df.loc[present, SIX_COLS].to_numpy(float)
vmax = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1.0
im = ax[1].imshow(M, aspect='auto', cmap='coolwarm', vmin=-vmax, vmax=vmax)
ax[1].set_xticks(range(len(SIX_COLS))); ax[1].set_xticklabels(SIX_COLS, rotation=45, ha='right')
ax[1].set_yticks(range(len(present))); ax[1].set_yticklabels(present)
ax[1].set_title('signed net exposure per 6-month window')
fig.colorbar(im, ax=ax[1], fraction=0.046)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## (2) DGP fidelity & what drives the real-data windows

**(2a)** Synthetic-validation vs real **in-sample** (2018-22) daily Sharpe — the same
window the DGP was calibrated on, so a large gap is the DGP mis-describing reality
(rather than an out-of-sample regime shift). Watch the hedged agents: if they look good
on synthetic but flat on real in-sample, the DGP is over-stating how cleanly the spread
mean-reverts.

**(2b)** Overlays the market regime on the window timeline — an equal-weight sector
return and the spread z-score volatility per 6-month block — against the free family's
mean Sharpe, to see which periods the directional agents actually got paid in."""))

cells.append(code(r"""# (2a) synthetic vs real in-sample daily Sharpe
cmp = {}
for cfg in AGENTS:
    name = cfg['name']
    if name not in final or name not in shp_df.index:
        continue
    cmp[name] = {'synthetic (200ep)': float(final[name]['sharpe_daily']),
                 'real in-sample 2018-22': float(shp_df.loc[name, '2018-2022 (in-sample)'])}
cmp_df = pd.DataFrame(cmp).T
cmp_df['gap (synth - real)'] = cmp_df['synthetic (200ep)'] - cmp_df['real in-sample 2018-22']
print('=== daily Sharpe: synthetic DGP vs real in-sample (2018-22) ===')
print(cmp_df.round(3).to_string())

# L=500 agents (Sharpe ~-8) compress the axis -> drop from this plot only
EXCLUDE_PLOT = {'free_lev500', 'hedge_lev500'}
present = [n for n in cmp_df.index if n not in EXCLUDE_PLOT]
x = np.arange(len(present)); wbar = 0.4
fig, ax = plt.subplots(figsize=(13, 5))
ax.bar(x - wbar / 2, cmp_df.loc[present, 'synthetic (200ep)'], wbar, label='synthetic (200ep)', color='#9467bd')
ax.bar(x + wbar / 2, cmp_df.loc[present, 'real in-sample 2018-22'], wbar, label='real in-sample 18-22', color='#8c564b')
ax.set_xticks(x); ax.set_xticklabels(present, rotation=45, ha='right')
ax.axhline(0, color='grey', lw=0.6); ax.set_ylabel('daily Sharpe (NW)')
ax.set_title('DGP fidelity: synthetic vs real in-sample Sharpe'); ax.legend()
fig.tight_layout(); plt.show()"""))

cells.append(code(r"""# (2b) market-regime drivers per 6-month window vs free-family Sharpe
from pairs_rl.data import YFinanceCointegratedPair
longp = YFinanceCointegratedPair(tickers=(TICKER_A, TICKER_B), start='2016-01-01',
                                 end='2026-12-31', zscore_window=ZSCORE_WINDOW,
                                 cache_dir=CACHE, beta=float(cal['beta']))
longp.reset()
dts = pd.DatetimeIndex(longp._dates)
px = pd.DataFrame(longp._prices, index=dts, columns=[TICKER_A, TICKER_B])
zser = pd.Series(longp._features['z_score'], index=dts)
sector = px.pct_change().mean(axis=1)   # equal-weight sector proxy

drv = {}
for lab in SIX_COLS:
    ws = pd.Timestamp(lab + '-01'); we = ws + pd.DateOffset(months=6)
    m = (dts >= ws) & (dts < we)
    drv[lab] = {'sector ret': float((1 + sector[m]).prod() - 1) if m.any() else np.nan,
                'z vol': float(zser[m].diff().std()) if m.sum() > 2 else np.nan}
drv_df = pd.DataFrame(drv).T
free_names = [c['name'] for c in AGENTS
              if c['family'] == 'unconstrained' and c['name'] in shp_df.index]
drv_df['free mean Sharpe'] = shp_df.loc[free_names, SIX_COLS].mean(axis=0)
print('=== per-window drivers (sector return, spread z-vol) vs free-family Sharpe ===')
print(drv_df.round(3).to_string())

xs = list(range(len(SIX_COLS)))
fig, ax = plt.subplots(figsize=(14, 5))
ax.bar(xs, drv_df['free mean Sharpe'], color='#1f77b4', alpha=0.5, label='free-family mean Sharpe')
ax.set_xticks(xs); ax.set_xticklabels(SIX_COLS, rotation=45, ha='right')
ax.set_ylabel('daily Sharpe (free family)'); ax.axhline(0, color='grey', lw=0.6)
ax2 = ax.twinx()
ax2.plot(xs, drv_df['sector ret'], 'o-', color='#d62728', label='sector return')
ax2.plot(xs, drv_df['z vol'], 's--', color='#2ca02c', label='spread z vol')
ax2.set_ylabel('sector return  /  spread z vol')
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc='best', fontsize=8)
ax.set_title('window drivers: free-agent Sharpe vs sector return & spread vol')
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## (3) Is there alpha to find? — learning-free benchmarks

The agents can't tell us whether they *missed* market-neutral alpha or whether there
simply *wasn't any*. Three references on the **same real windows**, none of which involve
the RL agent, bound what's actually there:

* **(3a) Does reversion structure exist?** **ADF** p-value (is the spread stationary?),
  mean-reversion **half-life** (the DGP assumed ~63.5d), and the **Hurst** exponent
  (<0.5 ⇒ mean-reverting, ~0.5 ⇒ random walk). The headline is the **2018-2022 in-sample
  period** — characterised using only the calibration window that *precedes* all OOS
  trading, so it identifies whether the arbitrage structure exists **without look-ahead**
  (a per-window ADF/Hurst would use that window's own future data to declare an
  opportunity). It doubles as a DGP-fidelity check: does the real in-sample spread revert
  on the ~63.5d the DGP assumed? The per-6-month rows below are contemporaneous/descriptive
  ("was there structure then"), not a tradeable pre-signal.
* **(3b) Achievable signal alpha — z-threshold rule.** The classic non-learned pairs
  trade: market-neutral `w = [1, −β] / (1+|β|)`, **short the spread when z > entry, long
  when z < −entry, flat when |z| < exit**, using only the same causal rolling-504 z the
  agent sees (no look-ahead). Canonical (entry=2, exit=0.5) plus a small sweep.
* **Clairvoyant ceiling.** A perfect one-step timer on the spread (`|spread return|`
  every step) — the unachievable upper bound on market-neutral Sharpe.

**Verdict logic:** if the z-rule earns a positive Sharpe in windows where `hedge_full`
earns ~0, the agent **left market-neutral alpha on the table**. If the rule is also ~0
(and ADF says non-stationary), the opportunity genuinely **wasn't there** that window."""))

cells.append(code(r"""# (3a) spread stationarity / half-life / Hurst, per 6-month window
from statsmodels.tsa.stattools import adfuller

if 'longp' not in globals():
    from pairs_rl.data import YFinanceCointegratedPair
    longp = YFinanceCointegratedPair(tickers=(TICKER_A, TICKER_B), start='2016-01-01',
                                     end='2026-12-31', zscore_window=ZSCORE_WINDOW,
                                     cache_dir=CACHE, beta=float(cal['beta']))
    longp.reset()
dts = pd.DatetimeIndex(longp._dates)
spread = pd.Series(longp._features['spread'], index=dts)
zfeat = pd.Series(longp._features['z_score'], index=dts)
rets = pd.DataFrame(longp._prices, index=dts, columns=[TICKER_A, TICKER_B]).pct_change()


def adf_p(s):
    s = s.dropna().to_numpy()
    if s.size < 20:
        return float('nan')
    try:
        return float(adfuller(s, autolag='AIC')[1])
    except Exception:
        return float('nan')


def half_life(s):
    s = s.dropna()
    ds, sl = s.diff().dropna(), s.shift(1).dropna()
    idx = ds.index.intersection(sl.index)
    if idx.size < 10:
        return float('nan')
    b = float(np.polyfit(sl.loc[idx].to_numpy(), ds.loc[idx].to_numpy(), 1)[0])
    phi = 1.0 + b
    return float(-np.log(2) / np.log(phi)) if 0 < phi < 1 else float('nan')


def hurst(s):
    s = s.dropna().to_numpy()
    if s.size < 40:
        return float('nan')
    lags = list(range(2, 20))
    tau = np.array([np.std(s[l:] - s[:-l]) for l in lags])
    if np.any(tau <= 0):
        return float('nan')
    return float(np.polyfit(np.log(lags), np.log(tau), 1)[0])


# headline: characterise the spread on the 2018-2022 calibration period (precedes all
# OOS trading -> identifies the arbitrage structure WITHOUT look-ahead)
IS_START, IS_END = '2018-01-01', '2023-01-01'
is_slice = spread[(dts >= pd.Timestamp(IS_START)) & (dts < pd.Timestamp(IS_END))]
stat_rows = {'2018-2022 (in-sample)': {'ADF p': adf_p(is_slice),
                                       'half-life (d)': half_life(is_slice),
                                       'Hurst': hurst(is_slice)}}
# descriptive per-6-month rows (use within-window data; not a pre-trade signal)
for lab in SIX_COLS:
    ws = pd.Timestamp(lab + '-01'); we = ws + pd.DateOffset(months=6)
    sl = spread[(dts >= ws) & (dts < we)]
    stat_rows[lab] = {'ADF p': adf_p(sl), 'half-life (d)': half_life(sl), 'Hurst': hurst(sl)}
stat_df = pd.DataFrame(stat_rows).T
print('=== spread structure (ADF p<0.05 = stationary; Hurst<0.5 = mean-reverting; '
      'half-life vs DGP 63.5d) ===')
print('--- 2018-2022 in-sample = look-ahead-free opportunity test; rest descriptive ---')
print(stat_df.round(3).to_string())"""))

cells.append(code(r"""# (3b) market-neutral z-threshold rule + clairvoyant ceiling vs the hedged agents
beta = float(cal['beta'])
w_a, w_b = 1.0 / (1.0 + abs(beta)), -beta / (1.0 + abs(beta))   # gross-1 neutral weights
spread_ret = w_a * rets[TICKER_A] + w_b * rets[TICKER_B]        # long-spread step return
rf_step = np.log1p(RF) / 252.0


def rule_side(z, entry, exit):
    # hysteresis: enter at |z|>entry (short spread if z>0), flatten when |z|<exit
    side, out = 0, []
    for zt in z.to_numpy():
        if np.isfinite(zt):
            if side == 0:
                side = -1 if zt > entry else (1 if zt < -entry else 0)
            elif abs(zt) < exit:
                side = 0
        out.append(side)
    return pd.Series(out, index=z.index)


def strat_logret(side):
    pos = side.shift(1).fillna(0.0)
    gross_ret = pos * spread_ret + (pos == 0) * rf_step    # cash earns rf when flat
    return np.log1p(gross_ret.astype(float))


def win_sharpe(logret, mask):
    r = logret[mask].to_numpy(); r = r[np.isfinite(r)]
    if r.size < 3 or r.std(ddof=1) < 1e-12:
        return float('nan')
    return float((r.mean() - rf_step) / r.std(ddof=1) * np.sqrt(252.0))


masks = {lab: ((dts >= pd.Timestamp(lab + '-01')) &
               (dts < pd.Timestamp(lab + '-01') + pd.DateOffset(months=6)))
         for lab in SIX_COLS}
oos_mask = np.zeros(len(dts), dtype=bool)
for m in masks.values():
    oos_mask |= m.to_numpy() if hasattr(m, 'to_numpy') else m

# threshold sweep -> pooled OOS Sharpe (so we are not cherry-picking a window)
print('=== z-threshold sweep: pooled OOS daily Sharpe over the 6-month windows ===')
sweep = {}
for entry in (1.5, 2.0, 2.5):
    for exit in (0.0, 0.5):
        lr = strat_logret(rule_side(zfeat, entry, exit))
        sweep[f'entry={entry},exit={exit}'] = win_sharpe(lr, pd.Series(oos_mask, index=dts))
print(pd.Series(sweep).round(3).to_string())

# canonical rule + clairvoyant ceiling, per window
canon = strat_logret(rule_side(zfeat, 2.0, 0.5))
clair = np.log1p(np.abs(spread_ret).astype(float))          # perfect one-step timer
bench = {}
for lab in SIX_COLS:
    m = pd.Series(masks[lab].to_numpy(), index=dts)
    bench[lab] = {'z-rule (2,0.5)': win_sharpe(canon, m),
                  'clairvoyant ceiling': win_sharpe(clair, m),
                  'hedge_full': float(shp_df.loc['hedge_full', lab]) if 'hedge_full' in shp_df.index else float('nan'),
                  'hedge_partial': float(shp_df.loc['hedge_partial', lab]) if 'hedge_partial' in shp_df.index else float('nan')}
bench_df = pd.DataFrame(bench).T
bench_df.loc['6mo mean'] = bench_df.mean(axis=0)
print('\n=== market-neutral Sharpe per window: z-rule vs ceiling vs hedged agents ===')
print(bench_df.round(2).to_string())

# overlay: z-rule (bars) vs the hedged agents (lines); ceiling printed above (off-scale)
xs = list(range(len(SIX_COLS)))
fig, ax = plt.subplots(figsize=(14, 5))
ax.bar(xs, bench_df.loc[SIX_COLS, 'z-rule (2,0.5)'], color='#7f7f7f', alpha=0.6,
       label='z-threshold rule (market-neutral)')
ax.plot(xs, bench_df.loc[SIX_COLS, 'hedge_full'], 'o-', color='#d62728', label='hedge_full agent')
ax.plot(xs, bench_df.loc[SIX_COLS, 'hedge_partial'], 's--', color='#ff7f0e', label='hedge_partial agent')
ax.set_xticks(xs); ax.set_xticklabels(SIX_COLS, rotation=45, ha='right')
ax.set_ylabel('daily Sharpe (NW)'); ax.axhline(0, color='grey', lw=0.6)
ax.set_title('market-neutral alpha: hand-coded z-rule vs the hedged RL agents')
ax.legend(fontsize=8); fig.tight_layout(); plt.show()"""))

write_nb(Path(__file__).resolve().parent / "13_constraint_comparison.ipynb", cells)
print("wrote 13_constraint_comparison.ipynb")
