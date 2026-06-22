"""Generator for 15_vma_validation.ipynb.

Quick validation that the constraint-comparison machinery is meaningful once it runs on a
GENUINELY cointegrated pair (V/MA), under the same agent conditions as the earlier study
(rolling-OLS hedge, 504d rolling z, simple-return reward), but short (200k steps). Compares
the general (free-weight) partial agent against the principled (hedged) agents and asks the
real question: can we extract alpha out-of-sample -- and does the market-neutral agent now
work, unlike on the non-cointegrated PSX/MPC?

Run:  python -m pairs_rl.notebooks._gen_nb15
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

cells = []

cells.append(md(r"""# 15 - V/MA validation: can we extract alpha on a real cointegrated pair?

The earlier constraint study ran on PSX/MPC, which we since showed is **not** cointegrated
(2018-2022) -- so the market-neutral (principled) agents had no real signal to trade and
flatlined out-of-sample, while the unconstrained agents only made money via a directional
tilt. Here we rerun the same machinery on **V/MA** -- the pair that passes the formal
cointegration gate and holds in 92% of rolling 3y windows -- to check the comparison is
meaningful.

**Reproduced conditions** (same as before): synthetic DGP calibrated on 2018-2022,
**rolling-OLS** online hedge, **simple-return** reward, β drift on, identical PPO.
**Differences:** the pair is V/MA, the fitted per-pair **`t_df`** is threaded into the
simulator, the **asset-dependent** knobs (z-window, episode length, β-drift dispersion) are
**derived from the pair's calibrated half-life and β-stability**, and we train **4 seeds ×
150k steps** so every out-of-sample number carries an error bar. **Agents:** the
general/partial free-weight agent vs. the principled/partial (hedged) agent. **Question:**
does the *principled* agent earn positive real Sharpe (with seed dispersion), is it near the
achievable market-neutral ceiling, and is the *general* agent still mostly directional?"""))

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

from pairs_rl.data import calibrate_pair_dgp
from pairs_rl.env_factory import make_pair_env_factory
from pairs_rl.agent import make_agent
from pairs_rl.diagnostics import rollout, summarize, metrics_table

TICKER_A, TICKER_B     = 'V', 'MA'
TRAIN_START, TRAIN_END = '2018-01-01', '2022-12-31'

# ---- methodology: FIXED across assets ----
REWARD        = 'pnl'        # simple per-step return
BETA_HAT      = 'rolling_ols'
BETA_HALFLIFE = 250.0
OLS_WINDOW    = 126
TC_BPS, RF    = 0.0, 0.05
TRAIN_STEPS, N_CHUNKS, N_CURVE_EP, N_FINAL_EP, N_ENVS = 150_000, 5, 30, 100, 4
SEEDS = [0, 1, 2, 3]         # multiple seeds -> error bars on the OOS estimates

# ---- calibrate the DGP (the OU / Johansen-beta fit is z-window-independent) ----
cal = calibrate_pair_dgp(tickers=(TICKER_A, TICKER_B), start=TRAIN_START, end=TRAIN_END,
                         zscore_window=252, cache_dir=CACHE, beta_mode='johansen')

# ---- asset-scaled knobs: DERIVED from the calibration (override here per pair) ----
from pairs_rl.data import YFinanceCointegratedPair
from pairs_rl.data.yahoo_pair import fit_johansen_beta

HL = float(cal['half_life'])
ZSCORE_WINDOW = int(np.clip(round(4 * HL), 21, 252))      # ~4x half-life
EPISODE_LEN   = int(max(252, round(12 * HL)))             # >= ~12x half-life
WARMUP_STEPS  = max(0, OLS_WINDOW - ZSCORE_WINDOW)         # so rolling-OLS beta is warm too
BURN_IN       = ZSCORE_WINDOW + WARMUP_STEPS              # = max(ZSCORE_WINDOW, OLS_WINDOW)
LEAD_DAYS     = int(round(BURN_IN * 365 / 252)) + 14      # calendar warm-up lead for OOS

# beta-drift dispersion from the pair's rolling hedge-ratio stability. We use the
# OLS-levels slope (numerically stable) rather than the Johansen eigenvector, which can
# flip / blow up on short windows even for a well-cointegrated pair; clipped to a sane band.
_p = YFinanceCointegratedPair(tickers=(TICKER_A, TICKER_B), start=TRAIN_START,
                              end=TRAIN_END, zscore_window=252, cache_dir=CACHE); _p.reset()
_la = np.asarray(_p._features['log_a']); _lb = np.asarray(_p._features['log_b'])
_BW = min(504, _la.size // 2)
_betas = [float(np.polyfit(_lb[i:i + _BW], _la[i:i + _BW], 1)[0])
          for i in range(0, _la.size - _BW + 1, 21)]
_bstd = float(np.std(_betas)) if len(_betas) > 1 else 0.0
BETA_DRIFT = float(np.clip(round(_bstd / abs(cal['beta']), 2), 0.05, 0.5))

print(f"V/MA cal: beta={cal['beta']:.3f}  half_life={HL:.1f}d  phi={cal['phi']:.4f}  "
      f"t_df={cal['t_df']:.2f}")
print(f"derived: ZSCORE_WINDOW={ZSCORE_WINDOW}  EPISODE_LEN={EPISODE_LEN}  "
      f"WARMUP_STEPS={WARMUP_STEPS}  LEAD_DAYS={LEAD_DAYS}  BETA_DRIFT={BETA_DRIFT} "
      f"(beta_roll_std={np.std(_betas):.3f})")"""))

cells.append(md(r"""## Agents and builders

Same PPO recipe and synthetic/real factories as the earlier study. The fitted `t_df` is now
passed into the training simulator so the agent trains on the calibrated tails. The OOS test
slides 6-month windows over 2022-2026 (β pinned to the 2018-2022 Johansen value; the warm-up
and fetch-lead are scaled to the z-window), plus the in-sample window as a reference."""))

cells.append(code(r"""AGENTS = [
    dict(name='general_partial',    family='general',   translator='polar_partial',  max_leverage=1.0),
    dict(name='principled_partial', family='principled', translator='hedged_partial', max_leverage=1.0),
]


def train_factory(cfg, seed):
    return make_pair_env_factory(
        source='synthetic', cal=cal, tickers=(TICKER_A, TICKER_B),
        start=TRAIN_START, end=TRAIN_END, zscore_window=ZSCORE_WINDOW,
        episode_length=EPISODE_LEN, transaction_cost_bps=TC_BPS, reward=REWARD,
        translator=cfg['translator'], max_leverage=cfg['max_leverage'],
        synthetic_seed=seed, beta_drift=BETA_DRIFT, beta_halflife=BETA_HALFLIFE,
        beta_hat=BETA_HAT, ols_window=OLS_WINDOW, warmup_steps=WARMUP_STEPS,
        risk_free_rate=RF, cache_dir=CACHE, t_df=float(cal['t_df']),
    )


def window_factory(cfg, fetch_start, fetch_end):
    return make_pair_env_factory(
        source='yahoo', tickers=(TICKER_A, TICKER_B),
        start=fetch_start, end=fetch_end, zscore_window=ZSCORE_WINDOW,
        beta=float(cal['beta']), random_start=False, episode_length=None,
        transaction_cost_bps=TC_BPS, reward=REWARD,
        translator=cfg['translator'], max_leverage=cfg['max_leverage'],
        risk_free_rate=RF, cache_dir=CACHE,
    )


def make_ppo(fac, n_envs, seed):
    return make_agent(
        'ppo', env_fn=fac, n_envs=n_envs, normalize_obs=True, normalize_reward=True,
        seed=seed, ppo_kwargs={'n_steps': max(256, 1024 // max(1, n_envs)),
                               'batch_size': 64, 'learning_rate': 3e-4, 'gamma': 0.99,
                               'gae_lambda': 0.95, 'clip_range': 0.2, 'ent_coef': 0.0,
                               'verbose': 0})


_isd = (pd.Timestamp(TRAIN_START) - pd.Timedelta(days=LEAD_DAYS)).strftime('%Y-%m-%d')
WINDOWS = [dict(label='2018-2022 (IS)', fetch_start=_isd, fetch_end=TRAIN_END, max_steps=1400)]
for _ws in pd.date_range('2022-01-01', '2026-01-01', freq='6MS'):
    _we = _ws + pd.DateOffset(months=6)
    _fs = (_ws - pd.Timedelta(days=LEAD_DAYS)).strftime('%Y-%m-%d')
    WINDOWS.append(dict(label=_ws.strftime('%Y-%m'), fetch_start=_fs,
                        fetch_end=_we.strftime('%Y-%m-%d'), max_steps=int(EPISODE_LEN)))
SIX = [w['label'] for w in WINDOWS if not w['label'].endswith('(IS)')]
rf_step = np.log1p(RF) / 252.0
print(f"{len(AGENTS)} agents, {len(WINDOWS)} real windows ({len(SIX)} OOS 6-month blocks)")"""))

cells.append(md(r"""## Train (4 seeds × 150k) and evaluate

For each agent and seed: a light learning curve (30-ep eval per chunk), a 100-ep synthetic
summary, then the real out-of-sample pass per window collecting return, daily Sharpe, gross,
and **signed net exposure**. Aggregating across seeds gives the error bars."""))

cells.append(code(r"""def eval_point(agent, fac, n_ep, seed0=20_000):
    res = rollout(agent, fac, n_ep=n_ep, seed0=seed0, max_steps=EPISODE_LEN + 5)
    s = summarize(res, rf=RF)
    cr = np.asarray(res['cumret'], float); cr = cr[np.isfinite(cr)]
    s['cumret_mean'] = float(cr.mean()) if cr.size else float('nan')
    return s


def real_eval_window(agent, fac, max_steps):
    env = fac(); obs, _ = env.reset(seed=0)
    rets, gross, nets = [], [], []
    for _ in range(max_steps):
        a, _ = agent.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        sr = float(info['risky_pnl']) + float(info.get('cash_pnl', 0.0))
        rets.append(float(np.log(max(1.0 + sr, 1e-12))))
        gross.append(float(info.get('gross_exposure', np.nan)))
        pos = np.asarray(info.get('final_position', [np.nan, np.nan]), float)
        nets.append(float(np.sum(pos)))
        if term or trunc:
            break
    rets = np.asarray(rets)
    shp = (float((rets.mean() - rf_step) / rets.std(ddof=1) * np.sqrt(252.0))
           if rets.size > 2 and rets.std(ddof=1) > 1e-12 else float('nan'))
    g = float(np.nanmean(gross)); nz = float(np.nanmean(np.abs(nets)))
    return dict(cumret=float(np.exp(rets.sum()) - 1.0), sharpe=shp, gross=g,
                net_ratio=(nz / g if g > 1e-9 else float('nan')), equity=np.cumsum(rets))


curves, final, real = {}, {}, {}     # name -> seed -> (...)
per = max(1, TRAIN_STEPS // N_CHUNKS)
T0 = time.time()
for cfg in AGENTS:
    name = cfg['name']
    curves[name], final[name], real[name] = {}, {}, {}
    print(f"=== {name:>18} | {cfg['translator']} ===", flush=True)
    for seed in SEEDS:
        fac, eval_fac = train_factory(cfg, seed), train_factory(cfg, seed + 777)
        agent = make_ppo(fac, N_ENVS, seed)
        cur, done = [], 0
        for _ in range(N_CHUNKS):
            agent.learn(total_timesteps=per); done += per
            cur.append((done, eval_point(agent, eval_fac, N_CURVE_EP)))
        curves[name][seed] = cur
        final[name][seed] = eval_point(agent, eval_fac, N_FINAL_EP, seed0=50_000)
        rr = {}
        for w in WINDOWS:
            try:
                rr[w['label']] = real_eval_window(agent, window_factory(cfg, w['fetch_start'],
                                                  w['fetch_end']), w['max_steps'])
            except Exception as e:
                rr[w['label']] = None
                print(f"  [real {w['label']}] FAILED: {type(e).__name__}: {e}", flush=True)
        real[name][seed] = rr
        agent.close()
        print(f"  seed {seed}: synth Sharpe_d={final[name][seed]['sharpe_daily']:+.2f}", flush=True)
    print(flush=True)
print(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")"""))

cells.append(md(r"""## Results"""))

cells.append(code(r"""# aggregate across seeds: per-seed mean over windows, then mean +/- std over seeds
def _agg(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return float('nan'), float('nan')
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else 0.0)


summ = {}
for cfg in AGENTS:
    name = cfg['name']
    synth, sh_seed, ret_seed, net_seed, is_seed = [], [], [], [], []
    for s in SEEDS:
        rr = real[name][s]
        synth.append(final[name][s]['sharpe_daily'])
        sh = [rr[l]['sharpe'] for l in SIX if rr.get(l)]
        rt = [rr[l]['cumret'] for l in SIX if rr.get(l)]
        nt = [rr[l]['net_ratio'] for l in SIX if rr.get(l)]
        sh_seed.append(np.nanmean(sh) if sh else np.nan)
        ret_seed.append(np.nanmean(rt) if rt else np.nan)
        net_seed.append(np.nanmean(nt) if nt else np.nan)
        is_seed.append(rr['2018-2022 (IS)']['cumret'] if rr.get('2018-2022 (IS)') else np.nan)
    sm, ssd = _agg(synth); rm, rsd = _agg(sh_seed); cm, csd = _agg(ret_seed)
    summ[name] = {'synth Sharpe_d': f"{sm:.2f}±{ssd:.2f}",
                  'IS 18-22 ret': f"{_agg(is_seed)[0]:.2f}",
                  '6mo mean ret': f"{cm:.3f}±{csd:.3f}",
                  '6mo mean Sharpe': f"{rm:.3f}±{rsd:.3f}",
                  '|net|/gross': f"{_agg(net_seed)[0]:.2f}"}
summ_df = pd.DataFrame(summ).T
print(f'=== V/MA validation: {len(SEEDS)} seeds x {TRAIN_STEPS:,} steps (mean±std over seeds) ===')
print(summ_df.to_string())"""))

cells.append(code(r"""COL = {'general_partial': '#1f77b4', 'principled_partial': '#ff7f0e'}
fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
# (1) learning curve: synthetic daily Sharpe, mean +/- std across seeds
for cfg in AGENTS:
    nm = cfg['name']
    steps = [d for d, _ in curves[nm][SEEDS[0]]]
    M = np.array([[s['sharpe_daily'] for _, s in curves[nm][seed]] for seed in SEEDS], float)
    mu, sd = np.nanmean(M, 0), np.nanstd(M, 0)
    ax[0].plot(steps, mu, '-o', color=COL[nm], label=nm)
    ax[0].fill_between(steps, mu - sd, mu + sd, color=COL[nm], alpha=0.2)
ax[0].set_title('synthetic daily Sharpe (mean±std over seeds)'); ax[0].set_xlabel('train steps')
ax[0].axhline(0, color='grey', lw=0.6); ax[0].legend(fontsize=8)
# (2) real per-window Sharpe: mean +/- std across seeds
x = np.arange(len(SIX)); w = 0.38
for i, cfg in enumerate(AGENTS):
    nm = cfg['name']
    M = np.array([[(real[nm][seed][l]['sharpe'] if real[nm][seed].get(l) else np.nan)
                   for l in SIX] for seed in SEEDS], float)
    mu, sd = np.nanmean(M, 0), np.nanstd(M, 0)
    ax[1].bar(x + (i - 0.5) * w, mu, w, yerr=sd, capsize=3, color=COL[nm], label=nm)
ax[1].set_xticks(x); ax[1].set_xticklabels(SIX, rotation=45, ha='right')
ax[1].set_title('real OOS per-window Sharpe (mean±std over seeds)')
ax[1].axhline(0, color='grey', lw=0.6); ax[1].legend(fontsize=8)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Market-neutral ceiling check

Is the principled agent's ~0 OOS Sharpe *the ceiling* or a *badly-optimized policy*? We compare
it on the same OOS windows to two learning-free, synthetic-free market-neutral references: a
hand-coded **z-threshold rule** (`w=[1,−β]/(1+|β|)`, trade the rolling z; entry/exit selected
**in-sample 2018-2022** to avoid look-ahead) — the achievable signal alpha — and a **clairvoyant**
one-step timer — the unachievable upper bound. If the agent ≈ the z-rule, ~0.06 is near the
achievable ceiling and the invariance-to-training is genuine regularization; if the agent ≪ the
z-rule, the policy is under-optimized and the overfitting sweep is premature."""))

cells.append(code(r"""from pairs_rl.data import YFinanceCointegratedPair

_lp = YFinanceCointegratedPair(tickers=(TICKER_A, TICKER_B), start='2016-01-01',
                               end='2026-12-31', zscore_window=ZSCORE_WINDOW,
                               cache_dir=CACHE, beta=float(cal['beta']))
_lp.reset()
dts = pd.DatetimeIndex(_lp._dates)
z = pd.Series(_lp._features['z_score'], index=dts)
la = np.asarray(_lp._features['log_a']); lb = np.asarray(_lp._features['log_b'])
beta = float(cal['beta']); wa, wb = 1.0 / (1.0 + abs(beta)), -beta / (1.0 + abs(beta))
ra = pd.Series(np.append(0.0, np.diff(la)), index=dts)
rb = pd.Series(np.append(0.0, np.diff(lb)), index=dts)
spread_ret = wa * ra + wb * rb                    # market-neutral, gross-1, per-step return


def rule_side(zz, entry, exit):
    side, out = 0, []
    for v in zz.to_numpy():
        if np.isfinite(v):
            if side == 0:
                side = -1 if v > entry else (1 if v < -entry else 0)
            elif abs(v) < exit:
                side = 0
        out.append(side)
    return pd.Series(out, index=zz.index)


def strat_lr(side):
    pos = side.shift(1).fillna(0.0)
    return np.log1p((pos * spread_ret + (pos == 0) * rf_step).astype(float))


def win_sharpe(lr, mask):
    r = lr[mask].to_numpy(); r = r[np.isfinite(r)]
    if r.size < 3 or r.std(ddof=1) < 1e-12:
        return float('nan')
    return float((r.mean() - rf_step) / r.std(ddof=1) * np.sqrt(252.0))


# select z-rule thresholds IN-SAMPLE (2018-2022), look-ahead-free
is_mask = pd.Series((dts >= pd.Timestamp(TRAIN_START)) & (dts <= pd.Timestamp(TRAIN_END)), index=dts)
grid = [(e, x) for e in (1.5, 2.0, 2.5) for x in (0.0, 0.5)]
sweep = {ex: win_sharpe(strat_lr(rule_side(z, *ex)), is_mask) for ex in grid}
best = max(sweep, key=lambda k: sweep[k] if np.isfinite(sweep[k]) else -9.0)
zrule_lr = strat_lr(rule_side(z, *best))
clair_lr = np.log1p(np.abs(spread_ret).astype(float))
print(f"z-rule thresholds selected in-sample: entry={best[0]}, exit={best[1]} "
      f"(in-sample Sharpe {sweep[best]:.2f})")

def _agent_win(lab):
    # principled agent per-window Sharpe: mean +/- std across seeds
    v = [real['principled_partial'][s][lab]['sharpe'] for s in SEEDS
         if real.get('principled_partial', {}).get(s, {}).get(lab)]
    return (float(np.nanmean(v)), float(np.nanstd(v))) if v else (float('nan'), 0.0)


rows = {}
for lab in SIX:
    ws = pd.Timestamp(lab + '-01'); we = ws + pd.DateOffset(months=6)
    m = pd.Series((dts >= ws) & (dts < we), index=dts)
    rows[lab] = {'agent (mean)': _agent_win(lab)[0], 'agent (std)': _agent_win(lab)[1],
                 'z-rule (achievable)': win_sharpe(zrule_lr, m),
                 'clairvoyant (ceiling)': win_sharpe(clair_lr, m)}
ceil_df = pd.DataFrame(rows).T
ceil_df.loc['6mo mean'] = ceil_df.mean(axis=0)
print('\n=== OOS market-neutral Sharpe: principled agent (over seeds) vs z-rule vs clairvoyant ===')
print(ceil_df.round(2).to_string())"""))

cells.append(code(r"""# z-rule (achievable) vs principled agent (mean±std over seeds); clairvoyant off-scale (table)
xs = list(range(len(SIX)))
fig, ax = plt.subplots(figsize=(13, 4.6))
ax.bar([x - 0.2 for x in xs], ceil_df.loc[SIX, 'z-rule (achievable)'], 0.4,
       color='#7f7f7f', label='z-rule (achievable)')
ax.bar([x + 0.2 for x in xs], ceil_df.loc[SIX, 'agent (mean)'], 0.4,
       yerr=ceil_df.loc[SIX, 'agent (std)'], capsize=3, color='#ff7f0e',
       label='principled agent (mean±std)')
ax.set_xticks(xs); ax.set_xticklabels(SIX, rotation=45, ha='right')
ax.set_ylabel('daily Sharpe (NW)'); ax.axhline(0, color='grey', lw=0.6)
ax.set_title('Principled agent vs achievable market-neutral ceiling (z-rule)')
ax.legend(fontsize=8); fig.tight_layout(); plt.show()
m_ag = ceil_df.loc['6mo mean', 'agent (mean)']
m_zr = ceil_df.loc['6mo mean', 'z-rule (achievable)']
print(f"6mo-mean Sharpe -- agent {m_ag:+.3f} vs z-rule {m_zr:+.3f}  "
      f"(gap {m_zr - m_ag:+.3f}); clairvoyant {ceil_df.loc['6mo mean','clairvoyant (ceiling)']:+.2f}")"""))

cells.append(md(r"""## Verdict

With error bars now: the validation **succeeds** if the **principled (hedged) agent's 6mo-mean
OOS Sharpe is positive net of its seed dispersion** (unlike PSX/MPC, where every hedged agent
was negative). Two reads to combine:
* **`|net|/gross`** — general stays directional (~0.5–0.7), principled is market-neutral (~0.1),
  confirming the gains come from different sources.
* **Ceiling** — if the principled agent ≈ or ≥ the in-sample-selected **z-rule**, it is near the
  achievable market-neutral ceiling (a competent, not under-optimized, policy); the modest level
  then reflects V/MA's genuinely modest *timeable* reversion, not a broken agent.

If principled is positive-with-error-bars *and* near the z-rule ceiling, the earlier PSX/MPC null
was the *pair*, not the *method*. The seed dispersion also tells us how much of the single-seed
story was noise."""))

write_nb(Path(__file__).resolve().parent / "15_vma_validation.ipynb", cells)
print("wrote 15_vma_validation.ipynb")
