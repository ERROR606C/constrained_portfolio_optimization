"""Generator for 17_log_leverage.ipynb.

Fix #1 for the leverage-learning problem: a LOG-SCALE magnitude map (polar_log_levered).
The linear map gross = rho*L is ill-conditioned -- d(gross)/d(action) = L/2 explodes with the
cap -- so PPO couldn't climb the leverage dimension and gross sat at its start. The geometric
map gross = min_gross*(L/min_gross)^rho gives constant relative sensitivity: equal action steps
= equal *log*-gross steps, so exploration samples leverage by order of magnitude and the
gradient is well-scaled at any cap. Question: does PPO now converge to the landscape optima
(pnl -> cap, log -> Kelly ~5.9, mean_var -> ~3.7) on V/MA, where the linear map stalled at ~1?

Run:  python -m pairs_rl.notebooks._gen_nb17
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

cells = []

cells.append(md(r"""# 17 - Log-scale leverage map: can PPO find the optima now?

In nb16 the **linear** magnitude map (`gross = ρ·L`) was ill-conditioned: its sensitivity
`d(gross)/d(action) = L/2` blows up with the cap, so PPO's leverage gradient was unusable and
gross stalled at its start (~1) under every reward. Here we swap in the **log-scale map**
(`polar_log_levered`): `gross = min_gross·(L/min_gross)^ρ`, so the action controls leverage by
**order of magnitude** — well-conditioned at any cap, and exploration samples 0.1×, 1×, 10×…
evenly in log. Same V/MA setup, same `{pnl, log, mean_var}` × `L∈{3,10,500}` grid, same
start-at-gross-1. **Question:** does the trained gross now climb to the reward's landscape
optimum (`pnl`→cap, `log`→Kelly ≈5.9, `mean_var`→≈3.7) instead of stalling at 1?"""))

cells.append(code(r"""%load_ext autoreload
%autoreload 2

import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

ROOT = Path.cwd()
while ROOT.name and not (ROOT / 'pairs_rl').is_dir():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CACHE = ROOT / '.cache' / 'pairs_rl'

from pairs_rl.data import calibrate_pair_dgp
from pairs_rl.data.synthetic_pair import simulate_pair
from pairs_rl.data import YFinanceCointegratedPair
from pairs_rl.env_factory import make_pair_env_factory
from pairs_rl.agent import make_agent
from pairs_rl.diagnostics import rollout, summarize

TICKER_A, TICKER_B     = 'V', 'MA'
TRAIN_START, TRAIN_END = '2018-01-01', '2022-12-31'

BETA_HAT, BETA_HALFLIFE, OLS_WINDOW = 'rolling_ols', 250.0, 126
TC_BPS, RF = 0.0, 0.05
TRAIN_STEPS, N_CHUNKS, N_EVAL_EP, N_ENVS, SEED = 120_000, 6, 30, 4, 0

LEVERAGES = [3.0, 10.0, 500.0]
REWARDS   = ['pnl', 'log', 'mean_var']

# log-scale magnitude map + start-at-gross-1
TRANSLATOR = 'polar_log_levered'
MIN_GROSS  = 0.05                    # must match the env_factory floor for the log map
MAG_IDX, MAG_LOGSTD, START_GROSS = 2, -0.5, 1.0

cal = calibrate_pair_dgp(tickers=(TICKER_A, TICKER_B), start=TRAIN_START, end=TRAIN_END,
                         zscore_window=252, cache_dir=CACHE, beta_mode='johansen')

HL = float(cal['half_life'])
ZSCORE_WINDOW = int(np.clip(round(4 * HL), 21, 252))
EPISODE_LEN   = int(max(252, round(12 * HL)))
WARMUP_STEPS  = max(0, OLS_WINDOW - ZSCORE_WINDOW)
_p = YFinanceCointegratedPair(tickers=(TICKER_A, TICKER_B), start=TRAIN_START,
                              end=TRAIN_END, zscore_window=252, cache_dir=CACHE); _p.reset()
_la = np.asarray(_p._features['log_a']); _lb = np.asarray(_p._features['log_b'])
_BW = min(504, _la.size // 2)
_betas = [float(np.polyfit(_lb[i:i + _BW], _la[i:i + _BW], 1)[0])
          for i in range(0, _la.size - _BW + 1, 21)]
BETA_DRIFT = float(np.clip(round(np.std(_betas) / abs(cal['beta']), 2), 0.05, 0.5))

_sig = float(np.std(np.diff(simulate_pair(np.random.default_rng(0), cal, randomize=False,
             fat_tails=True, t_df=float(cal['t_df']), n=int(cal['n']))['spread'])))
MV_TARGET, SR_GUESS = 2.0, 0.5
MV_LAMBDA = round(float(SR_GUESS / (np.sqrt(252.0) * 2.0 * MV_TARGET * max(_sig, 1e-9))), 2)

print(f"V/MA: half_life={HL:.1f}d  t_df={cal['t_df']:.2f}  ZSCORE_WINDOW={ZSCORE_WINDOW}  "
      f"BETA_DRIFT={BETA_DRIFT}  MV_LAMBDA={MV_LAMBDA}  translator={TRANSLATOR}")"""))

cells.append(md(r"""## Builders + log-map start-low

`train_factory` uses the **`polar_log_levered`** translator. `apply_start_low` inverts the
*geometric* map (`ρ = ln(g/min_gross)/ln(L/min_gross)`) so the agent again starts at gross ≈ 1
for every cap — but now exploration around that point is log-scaled, so it can reach the right
order of magnitude. Everything else mirrors nb16."""))

cells.append(code(r"""def train_factory(reward, L, seed):
    return make_pair_env_factory(
        source='synthetic', cal=cal, tickers=(TICKER_A, TICKER_B),
        start=TRAIN_START, end=TRAIN_END, zscore_window=ZSCORE_WINDOW,
        episode_length=EPISODE_LEN, transaction_cost_bps=TC_BPS, reward=reward,
        mv_lambda=MV_LAMBDA, translator=TRANSLATOR, max_leverage=L,
        synthetic_seed=seed, beta_drift=BETA_DRIFT, beta_halflife=BETA_HALFLIFE,
        beta_hat=BETA_HAT, ols_window=OLS_WINDOW, warmup_steps=WARMUP_STEPS,
        risk_free_rate=RF, cache_dir=CACHE, t_df=float(cal['t_df']))


def make_ppo(fac, seed):
    return make_agent('ppo', env_fn=fac, n_envs=N_ENVS, normalize_obs=True,
                      normalize_reward=True, seed=seed,
                      ppo_kwargs={'n_steps': max(256, 1024 // N_ENVS), 'batch_size': 64,
                                  'learning_rate': 3e-4, 'gamma': 0.99, 'gae_lambda': 0.95,
                                  'clip_range': 0.2, 'ent_coef': 0.0, 'verbose': 0})


def apply_start_low(agent, L, mag_idx=MAG_IDX, log_std=MAG_LOGSTD,
                    start_gross=START_GROSS, min_gross=MIN_GROSS):
    # invert the LOG map gross = min_gross*(L/min_gross)^rho -> rho = ln(g/min)/ln(L/min)
    rho0 = float(np.clip(np.log(start_gross / min_gross) / np.log(L / min_gross), 0.0, 1.0))
    pol = agent.model.policy
    with torch.no_grad():
        pol.action_net.bias[mag_idx] = float(2.0 * rho0 - 1.0)
        pol.log_std[mag_idx] = float(log_std)


def eval_point(agent, fac, n_ep, seed0=20_000):
    res = rollout(agent, fac, n_ep=n_ep, seed0=seed0, max_steps=EPISODE_LEN + 5)
    return summarize(res, rf=RF)"""))

cells.append(md(r"""## (A) Reward landscape (the target optima)

Identical to nb16's landscape (it depends only on the signal, not the translator): a
market-neutral z-rule on the synthetic spread, gross swept, `E[reward] vs g` per reward. Its
peaks are the optima the *trained* log-map agent should now reach: `pnl`→cap, `log`→Kelly
`μ/σ²`, `mean_var`→`μ/(2λσ²)`."""))

cells.append(code(r"""ENTRY, EXIT = 2.0, 0.5
beta = float(cal['beta']); wa, wb = 1.0 / (1.0 + abs(beta)), -beta / (1.0 + abs(beta))
rf_step = np.log1p(RF) / 252.0


def unit_stream(seed):
    sim = simulate_pair(np.random.default_rng(seed), cal, randomize=False, fat_tails=True,
                        t_df=float(cal['t_df']), n=int(cal['n']))
    s = pd.Series(sim['spread'])
    mu = s.rolling(ZSCORE_WINDOW, min_periods=ZSCORE_WINDOW).mean()
    sd = s.rolling(ZSCORE_WINDOW, min_periods=ZSCORE_WINDOW).std(ddof=0)
    z = ((s - mu) / sd.where(sd > 1e-12)).to_numpy()
    side, st = np.zeros(len(z)), 0
    for t, v in enumerate(z):
        if np.isfinite(v):
            st = (-1 if v > ENTRY else (1 if v < -ENTRY else 0)) if st == 0 else (0 if abs(v) < EXIT else st)
        side[t] = st
    sr = np.append(0.0, wa * np.diff(sim['log_a']) + wb * np.diff(sim['log_b']))
    return (np.roll(side, 1) * sr)[ZSCORE_WINDOW:]


x = np.concatenate([unit_stream(2000 + k) for k in range(20)])
x = x[np.isfinite(x)]
mu_x, var_x = float(x.mean()), float(x.var())
mu_ex = mu_x - rf_step
g_kelly, g_mv = mu_ex / var_x, mu_ex / (2 * MV_LAMBDA * var_x)
print(f"signal daily Sharpe={mu_ex / np.sqrt(var_x) * np.sqrt(252):.2f}  sigma={np.sqrt(var_x):.5f}")
print(f"target optima: Kelly g*={g_kelly:.2f}  mean_var g*={g_mv:.2f}  (pnl -> cap)")


def Er(g, kind):
    pnl = g * x + (1.0 - g) * rf_step
    if kind == 'pnl':
        return float(np.mean(pnl))
    if kind == 'log':
        return float(np.mean(np.log(np.maximum(1.0 + pnl, 1e-8))))
    return float(np.mean(pnl - MV_LAMBDA * pnl * pnl))


GMAX = float(min(60.0, max(15.0, 1.4 * g_kelly)))
gs = np.linspace(0.0, GMAX, 400)
COL = {'pnl': '#1f77b4', 'log': '#2ca02c', 'mean_var': '#d62728'}
fig, ax = plt.subplots(figsize=(11, 5))
for kind in ('pnl', 'log', 'mean_var'):
    c = np.array([Er(g, kind) for g in gs])
    cn = (c - c.min()) / (c.max() - c.min() + 1e-12)
    gopt = gs[int(np.argmax(c))]
    ax.plot(gs, cn, color=COL[kind], lw=1.8, label=f'{kind} (opt g={gopt:.1f})')
    ax.axvline(gopt, color=COL[kind], ls=':', lw=1)
ax.set_xlabel('gross exposure g'); ax.set_ylabel('E[reward], normalized to peak')
ax.set_title('Reward landscape (target optima)'); ax.legend(fontsize=9)
fig.tight_layout(); plt.show()

# per-(reward, L) target gross: pnl->cap, log->Kelly, mean_var->mv optimum (capped at L)
def target_gross(reward, L):
    return L if reward == 'pnl' else (min(g_kelly, L) if reward == 'log' else min(g_mv, L))"""))

cells.append(md(r"""## (B) Train the 3×3 grid with the log map

Same loop as nb16 but with `polar_log_levered`. Now the question is whether the well-conditioned
map lets PPO climb from gross 1 to each reward's optimum — `pnl` toward the cap, `log` toward
~Kelly, `mean_var` toward ~3.7 — rather than stalling at 1."""))

cells.append(code(r"""traj, final = {}, {}
per = max(1, TRAIN_STEPS // N_CHUNKS)
T0 = time.time()
for reward in REWARDS:
    for L in LEVERAGES:
        fac, eval_fac = train_factory(reward, L, SEED), train_factory(reward, L, SEED + 777)
        agent = make_ppo(fac, SEED)
        apply_start_low(agent, L)
        rows, done = [], 0
        print(f"=== reward={reward:>8}  L={L:>5g}  (target g*={target_gross(reward, L):.1f}) ===", flush=True)
        for _ in range(N_CHUNKS):
            agent.learn(total_timesteps=per); done += per
            s = eval_point(agent, eval_fac, N_EVAL_EP)
            rows.append((done, s['mean_gross'], s['blow_rate'], s['sharpe_daily']))
            print(f"  {done:>8,}  gross={s['mean_gross']:8.2f}  blow={s['blow_rate']:.3f}  "
                  f"sharpe_d={s['sharpe_daily']:+.2f}", flush=True)
        traj[(reward, L)] = rows
        final[(reward, L)] = eval_point(agent, eval_fac, 100, seed0=50_000)
        agent.close()
print(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")"""))

cells.append(md(r"""## Results: did the trained gross reach the optimum?"""))

cells.append(code(r"""rows = []
for reward in REWARDS:
    for L in LEVERAGES:
        s = final[(reward, L)]; tg = target_gross(reward, L)
        rows.append({'reward': reward, 'L': L, 'final gross': s['mean_gross'],
                     'target g*': tg, 'gross/target': s['mean_gross'] / tg,
                     'blow-up': s['blow_rate'], 'Sharpe_d': s['sharpe_daily']})
res_df = pd.DataFrame(rows)
print('=== log-map: trained gross vs target optimum (100-ep synthetic eval) ===')
print(res_df.round(3).to_string(index=False))"""))

cells.append(code(r"""# gross trajectory (log-y) with target-optima reference lines, one panel per cap
fig, ax = plt.subplots(1, len(LEVERAGES), figsize=(6.2 * len(LEVERAGES), 4.4))
for j, L in enumerate(LEVERAGES):
    for reward in REWARDS:
        tr = traj[(reward, L)]
        ax[j].plot([d for d, *_ in tr], [g for _, g, *_ in tr], '-o', color=COL[reward], label=reward)
    ax[j].axhline(L, color='grey', ls='--', lw=0.8, label=f'cap {L:g}')
    ax[j].axhline(min(g_kelly, L), color=COL['log'], ls=':', lw=1.2)
    ax[j].axhline(min(g_mv, L), color=COL['mean_var'], ls=':', lw=1.2)
    ax[j].set_yscale('log'); ax[j].set_title(f'L = {L:g}: mean gross vs steps (log-y)')
    ax[j].set_xlabel('train steps'); ax[j].set_ylabel('mean gross'); ax[j].legend(fontsize=8)
fig.suptitle('Log-map training: dotted = Kelly (green) / mean-var (red) optima, dashed = cap',
             fontsize=12)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Verdict

Compare `final gross` to `target g*`. If the log map worked, the trained gross now **tracks the
landscape optimum** rather than stalling at 1: `log` near Kelly (~5.9, capped by L), `mean_var`
near ~3.7, and `pnl` climbing toward the cap (and blowing up at L=500). That would confirm fix
**(1)**: the leverage-learning failure was the linear action map's *conditioning*, not PPO's
capacity — a well-scaled (log) action geometry lets the agent recover the analytic optimum.
If gross still stalls at ~1, conditioning wasn't the binding constraint and the SNR / state-
augmentation fixes (#2, #3) are needed."""))

write_nb(Path(__file__).resolve().parent / "17_log_leverage.ipynb", cells)
print("wrote 17_log_leverage.ipynb")
