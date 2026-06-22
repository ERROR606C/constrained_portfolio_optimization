"""Generator for 19_calibration_window.ipynb.

Ablation: does a LONGER DGP calibration window (more market regimes) improve out-of-sample
transfer vs the short window? On V/MA, both PARTIAL constraints (general / principled) are
trained 200k steps on a synthetic DGP calibrated on either 2018-2022 (short ~4y) or 2014-2022
(long ~8y); agent params (z-window, episode, warmup) are held FIXED so only the training DGP
differs. Each agent is evaluated on 1y in-sample (real 2022) and 1y out-of-sample (real 2023),
4 seeds, with error bars. If the long window lowers the IS->OOS gap / lifts OOS Sharpe, broader
calibration is a real regularizer; if not, early stopping is the lever and we leave the window at 4y.

Run:  python -m pairs_rl.notebooks._gen_nb19
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

cells = []

cells.append(md(r"""# 19 - Calibration window ablation: long vs short, OOS vs in-sample

Tests whether calibrating the synthetic DGP on **~8 years (2014-2022)** instead of **~4 years
(2018-2022)** improves out-of-sample transfer — the idea being that a longer window spans more
regimes (crises, vol clustering, β drift), so the agent trains on a broader distribution and
overfits the sim less. **Controlled:** agent hyper-parameters (z-window, episode length, warmup)
are derived once and held fixed; only the *training DGP* (and its per-window β-drift / t_df)
changes. **Agents:** general/partial vs principled/partial. **Eval:** 1y in-sample (real 2022)
and 1y OOS (real 2023), 4 seeds. **Read:** OOS Sharpe (long vs short) and the IS→OOS gap."""))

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

from pairs_rl.data import calibrate_pair_dgp, YFinanceCointegratedPair
from pairs_rl.env_factory import make_pair_env_factory
from pairs_rl.agent import make_agent
from pairs_rl.diagnostics import rollout, summarize

TICKER_A, TICKER_B = 'V', 'MA'
REWARD, BETA_HAT, BETA_HALFLIFE, OLS_WINDOW = 'pnl', 'rolling_ols', 250.0, 126
TC_BPS, RF = 0.0, 0.05
TRAIN_STEPS, N_ENVS = 200_000, 4
SEEDS = [0, 1, 2, 3]
CONSTRAINTS = {'general_partial': 'polar_partial', 'principled_partial': 'hedged_partial'}
CAL_WINDOWS = {'short_2018-22': ('2018-01-01', '2022-12-31'),
               'long_2014-22':  ('2014-01-01', '2022-12-31')}


def setup_cal(start, end):
    cal = calibrate_pair_dgp(tickers=(TICKER_A, TICKER_B), start=start, end=end,
                             zscore_window=252, cache_dir=CACHE, beta_mode='johansen')
    p = YFinanceCointegratedPair(tickers=(TICKER_A, TICKER_B), start=start, end=end,
                                 zscore_window=252, cache_dir=CACHE); p.reset()
    la = np.asarray(p._features['log_a']); lb = np.asarray(p._features['log_b'])
    bw = min(504, la.size // 2)
    betas = [float(np.polyfit(lb[i:i + bw], la[i:i + bw], 1)[0])
             for i in range(0, la.size - bw + 1, 21)]
    bd = float(np.clip(round(np.std(betas) / abs(cal['beta']), 2), 0.05, 0.5))
    return cal, bd


CALS = {w: setup_cal(s, e) for w, (s, e) in CAL_WINDOWS.items()}

# agent params held FIXED across both calibrations (from the short window)
HL = float(CALS['short_2018-22'][0]['half_life'])
ZSCORE_WINDOW = int(np.clip(round(4 * HL), 21, 252))
EPISODE_LEN   = int(max(252, round(12 * HL)))
WARMUP_STEPS  = max(0, OLS_WINDOW - ZSCORE_WINDOW)
LEAD_DAYS     = int(round((ZSCORE_WINDOW + WARMUP_STEPS) * 365 / 252)) + 14
rf_step = np.log1p(RF) / 252.0

print(f"fixed agent params: ZSCORE_WINDOW={ZSCORE_WINDOW} EPISODE_LEN={EPISODE_LEN} "
      f"WARMUP={WARMUP_STEPS} LEAD_DAYS={LEAD_DAYS}")
print(pd.DataFrame({w: {'beta': c['beta'], 'half_life': c['half_life'], 'phi': c['phi'],
                        't_df': c['t_df'], 'vol_mult': c['vol_mult'], 'beta_drift': bd, 'n': c['n']}
                    for w, (c, bd) in CALS.items()}).round(3).to_string())"""))

cells.append(md(r"""## Builders + 1y eval windows

Same PPO recipe / partial translators as nb15. `train_factory` takes the chosen calibration's
`cal` and β-drift; everything else is fixed. The two eval windows are 1y in-sample (2022) and 1y
OOS (2023), each fetched with the fixed warm-up lead; β pinned to that calibration's value."""))

cells.append(code(r"""def train_factory(translator, cal, beta_drift, start, end, seed):
    return make_pair_env_factory(
        source='synthetic', cal=cal, tickers=(TICKER_A, TICKER_B), start=start, end=end,
        zscore_window=ZSCORE_WINDOW, episode_length=EPISODE_LEN, transaction_cost_bps=TC_BPS,
        reward=REWARD, translator=translator, max_leverage=1.0, synthetic_seed=seed,
        beta_drift=beta_drift, beta_halflife=BETA_HALFLIFE, beta_hat=BETA_HAT,
        ols_window=OLS_WINDOW, warmup_steps=WARMUP_STEPS, risk_free_rate=RF,
        cache_dir=CACHE, t_df=float(cal['t_df']))


def window_factory(translator, cal, fetch_start, fetch_end):
    return make_pair_env_factory(
        source='yahoo', tickers=(TICKER_A, TICKER_B), start=fetch_start, end=fetch_end,
        zscore_window=ZSCORE_WINDOW, beta=float(cal['beta']), random_start=False,
        episode_length=None, transaction_cost_bps=TC_BPS, reward=REWARD,
        translator=translator, max_leverage=1.0, risk_free_rate=RF, cache_dir=CACHE)


def make_ppo(fac, seed):
    return make_agent('ppo', env_fn=fac, n_envs=N_ENVS, normalize_obs=True, normalize_reward=True,
                      seed=seed, ppo_kwargs={'n_steps': max(256, 1024 // N_ENVS), 'batch_size': 64,
                                             'learning_rate': 3e-4, 'gamma': 0.99,
                                             'gae_lambda': 0.95, 'clip_range': 0.2,
                                             'ent_coef': 0.0, 'verbose': 0})


def real_eval(agent, fac, max_steps=300):
    env = fac(); obs, _ = env.reset(seed=0)
    rets, gross, nets = [], [], []
    for _ in range(max_steps):
        a, _ = agent.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        sr = float(info['risky_pnl']) + float(info.get('cash_pnl', 0.0))
        rets.append(float(np.log(max(1.0 + sr, 1e-12))))
        gross.append(float(info.get('gross_exposure', np.nan)))
        nets.append(float(np.sum(np.asarray(info.get('final_position', [np.nan, np.nan]), float))))
        if term or trunc:
            break
    rets = np.asarray(rets)
    shp = (float((rets.mean() - rf_step) / rets.std(ddof=1) * np.sqrt(252.0))
           if rets.size > 2 and rets.std(ddof=1) > 1e-12 else float('nan'))
    g = float(np.nanmean(gross))
    return dict(cumret=float(np.exp(rets.sum()) - 1.0), sharpe=shp,
                net_ratio=(float(np.nanmean(np.abs(nets))) / g if g > 1e-9 else float('nan')))


def synth_sharpe(agent, fac):
    return summarize(rollout(agent, fac, n_ep=30, seed0=20_000, max_steps=EPISODE_LEN + 5),
                     rf=RF)['sharpe_daily']


IS_FS = (pd.Timestamp('2022-01-01') - pd.Timedelta(days=LEAD_DAYS)).strftime('%Y-%m-%d')
OOS_FS = (pd.Timestamp('2023-01-01') - pd.Timedelta(days=LEAD_DAYS)).strftime('%Y-%m-%d')
print(f"IS window: fetch {IS_FS} -> 2022-12-31 (trade 2022) | "
      f"OOS window: fetch {OOS_FS} -> 2023-12-31 (trade 2023)")"""))

cells.append(md(r"""## Train (2 constraints × 2 calibrations × 4 seeds = 16 runs, 200k each)"""))

cells.append(code(r"""res = {}
T0 = time.time()
for cname, tr in CONSTRAINTS.items():
    for wname, (cstart, cend) in CAL_WINDOWS.items():
        cal, bd = CALS[wname]
        for seed in SEEDS:
            fac = train_factory(tr, cal, bd, cstart, cend, seed)
            agent = make_ppo(fac, seed)
            agent.learn(total_timesteps=TRAIN_STEPS)
            row = {'synth': synth_sharpe(agent, train_factory(tr, cal, bd, cstart, cend, seed + 777)),
                   'IS': real_eval(agent, window_factory(tr, cal, IS_FS, '2022-12-31')),
                   'OOS': real_eval(agent, window_factory(tr, cal, OOS_FS, '2023-12-31'))}
            res[(cname, wname, seed)] = row
            agent.close()
        print(f"done {cname:>18} | {wname}", flush=True)
print(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")"""))

cells.append(md(r"""## Results: long vs short calibration, IS vs OOS"""))

cells.append(code(r"""def agg(vals):
    v = np.array([x for x in vals if np.isfinite(x)], float)
    return (float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0) if v.size else (float('nan'), 0.0)

rows = {}
for cname in CONSTRAINTS:
    for wname in CAL_WINDOWS:
        syn = [res[(cname, wname, s)]['synth'] for s in SEEDS]
        iss = [res[(cname, wname, s)]['IS']['sharpe'] for s in SEEDS]
        oos = [res[(cname, wname, s)]['OOS']['sharpe'] for s in SEEDS]
        ret = [res[(cname, wname, s)]['OOS']['cumret'] for s in SEEDS]
        nm, _ = agg([res[(cname, wname, s)]['OOS']['net_ratio'] for s in SEEDS])
        sm, ss = agg(syn); im, isd = agg(iss); om, osd = agg(oos); rm, _ = agg(ret)
        rows[(cname, wname)] = {'synth Sh': f"{sm:.2f}", 'IS Sh': f"{im:.2f}±{isd:.2f}",
                                'OOS Sh': f"{om:.2f}±{osd:.2f}", 'OOS ret': f"{rm:+.3f}",
                                'IS-OOS gap': f"{im - om:+.2f}", '|net|/gross': f"{nm:.2f}"}
res_df = pd.DataFrame(rows).T
print(f'=== V/MA: calibration window ablation ({len(SEEDS)} seeds x {TRAIN_STEPS:,} steps) ===')
print(res_df.to_string())"""))

cells.append(code(r"""# OOS Sharpe: short vs long per constraint (mean+/-std over seeds)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
wlist = list(CAL_WINDOWS); COLW = {'short_2018-22': '#1f77b4', 'long_2014-22': '#d62728'}
xc = np.arange(len(CONSTRAINTS)); wbar = 0.36
for i, wname in enumerate(wlist):
    mu = [agg([res[(c, wname, s)]['OOS']['sharpe'] for s in SEEDS])[0] for c in CONSTRAINTS]
    sd = [agg([res[(c, wname, s)]['OOS']['sharpe'] for s in SEEDS])[1] for c in CONSTRAINTS]
    ax[0].bar(xc + (i - 0.5) * wbar, mu, wbar, yerr=sd, capsize=3, color=COLW[wname], label=wname)
ax[0].set_xticks(xc); ax[0].set_xticklabels(list(CONSTRAINTS), rotation=15)
ax[0].set_title('OOS 2023 Sharpe: short vs long calibration'); ax[0].axhline(0, color='grey', lw=0.6)
ax[0].legend(fontsize=8)
# IS vs OOS Sharpe (markers per constraint x window)
for c in CONSTRAINTS:
    for wname in wlist:
        im = agg([res[(c, wname, s)]['IS']['sharpe'] for s in SEEDS])[0]
        om = agg([res[(c, wname, s)]['OOS']['sharpe'] for s in SEEDS])[0]
        ax[1].scatter(im, om, color=COLW[wname], s=70,
                      marker=('o' if 'general' in c else 's'), label=f'{c} / {wname}')
lim = 1.0
ax[1].plot([-lim, lim], [-lim, lim], 'k--', lw=0.7); ax[1].axhline(0, color='grey', lw=0.5)
ax[1].axvline(0, color='grey', lw=0.5)
ax[1].set_xlabel('in-sample 2022 Sharpe'); ax[1].set_ylabel('OOS 2023 Sharpe')
ax[1].set_title('IS vs OOS (o=general, s=principled)'); ax[1].legend(fontsize=7)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Verdict

Compare the **OOS Sh** rows: if `long_2014-22` gives higher / less-variable OOS Sharpe and a
smaller **IS-OOS gap** than `short_2018-22`, the broader calibration regularizes (more regimes
→ better transfer) and we adopt it for the core matrix. If they're indistinguishable, the
calibration window isn't the lever — keep 4y and rely on early stopping. Either result is a
clean, reportable answer. Re-check the param table: if the long window's `phi`/`half_life`
differ a lot, the 8y span is averaging over a changing cointegration (note it)."""))

write_nb(Path(__file__).resolve().parent / "19_calibration_window.ipynb", cells)
print("wrote 19_calibration_window.ipynb")
