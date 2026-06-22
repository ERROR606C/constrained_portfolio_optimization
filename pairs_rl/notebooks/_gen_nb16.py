"""Generator for 16_leverage_rewards.ipynb.

Workstream 2: does a start-low exploration fix + a risk-aware reward tame leverage?
On V/MA, train the free-weight LEVERED agent (polar_levered) at L in {3,10,500} under each
reward {pnl, log, mean_var}, with the magnitude action biased to start near zero gross (so
the agent must EARN leverage rather than starting at L/2 and ruining). Track the gross-exposure
trajectory over training and the blow-up rate, and read it against the derivation:
  - pnl (risk-neutral)  -> no interior optimum -> ramps to the cap.
  - log (Kelly)         -> interior  G* = mu/sigma^2.
  - mean_var(lambda)    -> interior  G* = mu/(2*lambda*sigma^2).

Run:  python -m pairs_rl.notebooks._gen_nb16
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

cells = []

cells.append(md(r"""# 16 - Leverage: start-low exploration + risk-aware rewards

The earlier leverage blow-ups were an **exploration** artifact: the magnitude action maps a
neutral (zero-mean) policy to gross = L/2, so a levered agent *starts* at gross L/2 (250 for
L=500) and ruins before it can learn. Here we (i) **start the agent at the unlevered baseline
(gross ≈ 1) for every cap** — survivable for any L, but with immediate trading signal so it
learns whether to lever *above* 1× (starting at gross 0 gives no signal and the policy never
climbs) — and (ii) compare the three rewards, whose leverage optima differ:

* **`pnl`** (risk-neutral) — linear in size, no interior optimum → should ramp to the cap.
* **`log`** (Kelly) — interior optimum `G* = μ/σ²`.
* **`mean_var(λ)`** — interior optimum `G* = μ/(2λσ²)`.

We train the free-weight **`polar_levered`** agent on V/MA at **L ∈ {3, 10, 500}** × the three
rewards, and watch the **gross-exposure trajectory** and **blow-up rate** over training. The
question: does start-low + a risk-aware reward converge to a *finite, stable* gross, while
`pnl` rides the cap?"""))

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
from pairs_rl.data.yahoo_pair import fit_johansen_beta
from pairs_rl.data import YFinanceCointegratedPair
from pairs_rl.env_factory import make_pair_env_factory
from pairs_rl.agent import make_agent
from pairs_rl.diagnostics import rollout, summarize

TICKER_A, TICKER_B     = 'V', 'MA'
TRAIN_START, TRAIN_END = '2018-01-01', '2022-12-31'

# fixed methodology
BETA_HAT, BETA_HALFLIFE, OLS_WINDOW = 'rolling_ols', 250.0, 126
TC_BPS, RF = 0.0, 0.05
TRAIN_STEPS, N_CHUNKS, N_EVAL_EP, N_ENVS, SEED = 120_000, 6, 30, 4, 0

# experiment grid
LEVERAGES = [3.0, 10.0, 500.0]
REWARDS   = ['pnl', 'log', 'mean_var']

# start-low exploration fix: start at the UNLEVERED baseline (gross ~= START_GROSS), not 0.
# gross 0 gives no trading signal (the policy never learns to lever up); gross 1 is
# survivable for any cap and gives immediate signal. The per-L magnitude bias is derived
# from START_GROSS below. MAG_LOGSTD sets the magnitude action's initial exploration std.
MAG_IDX, MAG_LOGSTD, START_GROSS = 2, -0.5, 1.0

cal = calibrate_pair_dgp(tickers=(TICKER_A, TICKER_B), start=TRAIN_START, end=TRAIN_END,
                         zscore_window=252, cache_dir=CACHE, beta_mode='johansen')

# asset-scaled knobs (same rules as nb15)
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

# mean_var lambda: scale to the per-step return so the interior optimum L* ~ MV_TARGET.
# L* = mu/(2*lambda*sigma^2); with mu ~ sigma*SR/sqrt(252) this gives lambda below.
_sig = float(np.std(np.diff(simulate_pair(np.random.default_rng(0), cal, randomize=False,
             fat_tails=True, t_df=float(cal['t_df']), n=int(cal['n']))['spread'])))
MV_TARGET, SR_GUESS = 2.0, 0.5
MV_LAMBDA = round(float(SR_GUESS / (np.sqrt(252.0) * 2.0 * MV_TARGET * max(_sig, 1e-9))), 2)

print(f"V/MA: half_life={HL:.1f}d  t_df={cal['t_df']:.2f}  ZSCORE_WINDOW={ZSCORE_WINDOW}  "
      f"EPISODE_LEN={EPISODE_LEN}  BETA_DRIFT={BETA_DRIFT}")
print(f"mean_var lambda={MV_LAMBDA} (targets interior L*~{MV_TARGET} at sigma_step={_sig:.4f})")"""))

cells.append(md(r"""## Builders + the start-low fix

`apply_start_low` sets the magnitude action's initial mean so the policy starts at gross ≈
`START_GROSS` (=1, the unlevered baseline) for *any* cap L, and tightens its initial std.
Everything else mirrors nb15 (same PPO recipe, fitted `t_df`, asset-scaled windows)."""))

cells.append(code(r"""def train_factory(reward, L, seed):
    return make_pair_env_factory(
        source='synthetic', cal=cal, tickers=(TICKER_A, TICKER_B),
        start=TRAIN_START, end=TRAIN_END, zscore_window=ZSCORE_WINDOW,
        episode_length=EPISODE_LEN, transaction_cost_bps=TC_BPS, reward=reward,
        mv_lambda=MV_LAMBDA, translator='polar_levered', max_leverage=L,
        synthetic_seed=seed, beta_drift=BETA_DRIFT, beta_halflife=BETA_HALFLIFE,
        beta_hat=BETA_HAT, ols_window=OLS_WINDOW, warmup_steps=WARMUP_STEPS,
        risk_free_rate=RF, cache_dir=CACHE, t_df=float(cal['t_df']))


def make_ppo(fac, seed):
    return make_agent('ppo', env_fn=fac, n_envs=N_ENVS, normalize_obs=True,
                      normalize_reward=True, seed=seed,
                      ppo_kwargs={'n_steps': max(256, 1024 // N_ENVS), 'batch_size': 64,
                                  'learning_rate': 3e-4, 'gamma': 0.99, 'gae_lambda': 0.95,
                                  'clip_range': 0.2, 'ent_coef': 0.0, 'verbose': 0})


def apply_start_low(agent, L, mag_idx=MAG_IDX, log_std=MAG_LOGSTD, start_gross=START_GROSS):
    # Start at gross ~= start_gross (unlevered baseline) for ANY cap L: invert
    # gross = rho*L and rho = (raw+1)/2 to get the per-L bias for the magnitude mean.
    # Survivable (gross 1 can't ruin) but immediately trading, so the agent learns
    # whether to lever ABOVE 1x rather than starting flat with no signal.
    rho0 = float(min(max(start_gross / L, 1e-3), 1.0))
    pol = agent.model.policy
    with torch.no_grad():
        pol.action_net.bias[mag_idx] = float(2.0 * rho0 - 1.0)
        pol.log_std[mag_idx] = float(log_std)


def eval_point(agent, fac, n_ep, seed0=20_000):
    res = rollout(agent, fac, n_ep=n_ep, seed0=seed0, max_steps=EPISODE_LEN + 5)
    return summarize(res, rf=RF)"""))

cells.append(md(r"""## (A) Reward landscape: each reward's preferred leverage (training-free)

PPO can't reliably *learn* to climb the leverage dimension under a noisy `pnl` signal: the
upward gradient ∝ `gross·μ` is buried in `gross²`-variance, so gross sits at its start (~1)
regardless of exploration. So we show the reward's influence **directly**: fix a market-neutral
z-threshold signal on the synthetic spread, sweep the gross multiplier `g`, and plot
**E[reward] vs g**. The peak is the leverage each reward *prefers* — and the empirical peaks
match the derivation: `pnl` → cap, `log` → Kelly `μ/σ²`, `mean_var` → `μ/(2λσ²)`."""))

cells.append(code(r"""ENTRY, EXIT = 2.0, 0.5
beta = float(cal['beta']); wa, wb = 1.0 / (1.0 + abs(beta)), -beta / (1.0 + abs(beta))
rf_step = np.log1p(RF) / 252.0


def unit_stream(seed):
    # gross-1 market-neutral return stream from a z-threshold rule on the synthetic spread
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
    return (np.roll(side, 1) * sr)[ZSCORE_WINDOW:]   # side at t-1 earns return at t


x = np.concatenate([unit_stream(2000 + k) for k in range(20)])
x = x[np.isfinite(x)]
mu_x, var_x = float(x.mean()), float(x.var())
mu_ex = mu_x - rf_step
g_kelly, g_mv = mu_ex / var_x, mu_ex / (2 * MV_LAMBDA * var_x)
print(f"signal daily Sharpe={mu_ex / np.sqrt(var_x) * np.sqrt(252):.2f}  "
      f"sigma={np.sqrt(var_x):.5f}  trade-frac={np.mean(x != 0):.2f}")
print(f"theory: Kelly g*={g_kelly:.2f}  mean_var g*={g_mv:.2f}  (pnl -> cap)")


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
for L in LEVERAGES:
    if L <= GMAX:
        ax.axvline(L, color='grey', ls='--', lw=0.8)
        ax.text(L, 1.02, f'cap {L:g}', ha='center', fontsize=8, color='grey')
ax.set_xlabel('gross exposure g'); ax.set_ylabel('E[reward], normalized to peak')
ax.set_title("Reward landscape: preferred leverage by reward (V/MA synthetic signal)")
ax.legend(fontsize=9); fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## (B) Training the 3×3 grid (start-low) — the "can PPO find it?" complement

The landscape shows the reward's *preferred* leverage; this asks whether PPO *reaches* it. Note
from the diagnostic above that from a gross≈1 start the agents barely climb (the upward leverage
gradient is too weak/noisy), so expect all three to hover near 1 here — the reward influence is
better seen in the landscape, or from a *high* start where the risk-aware rewards pull gross
*down* to their optima. Each (reward, leverage): build, apply start-low, train 6×20k, record mean
gross / blow-up / Sharpe / cumret per checkpoint."""))

cells.append(code(r"""traj, final = {}, {}
per = max(1, TRAIN_STEPS // N_CHUNKS)
T0 = time.time()
for reward in REWARDS:
    for L in LEVERAGES:
        key = (reward, L)
        fac, eval_fac = train_factory(reward, L, SEED), train_factory(reward, L, SEED + 777)
        agent = make_ppo(fac, SEED)
        apply_start_low(agent, L)
        rows, done = [], 0
        print(f"=== reward={reward:>8}  L={L:>5g} ===", flush=True)
        for _ in range(N_CHUNKS):
            agent.learn(total_timesteps=per); done += per
            s = eval_point(agent, eval_fac, N_EVAL_EP)
            rows.append((done, s['mean_gross'], s['blow_rate'], s['sharpe_daily']))
            print(f"  {done:>8,}  gross={s['mean_gross']:8.2f}  blow={s['blow_rate']:.3f}  "
                  f"sharpe_d={s['sharpe_daily']:+.2f}", flush=True)
        traj[key] = rows
        final[key] = eval_point(agent, eval_fac, 100, seed0=50_000)
        agent.close()
print(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")"""))

cells.append(md(r"""## Results"""))

cells.append(code(r"""rows = []
for reward in REWARDS:
    for L in LEVERAGES:
        s = final[(reward, L)]
        rows.append({'reward': reward, 'L': L, 'final gross': s['mean_gross'],
                     'gross/cap': s['mean_gross'] / L, 'blow-up': s['blow_rate'],
                     'Sharpe_d': s['sharpe_daily'], 'ann ret': s.get('geo_mean', float('nan'))})
res_df = pd.DataFrame(rows)
print('=== leverage x reward (100-ep synthetic eval, after start-low training) ===')
print(res_df.round(3).to_string(index=False))"""))

cells.append(code(r"""# gross-exposure trajectory: one panel per leverage, a line per reward (cap dashed)
COL = {'pnl': '#1f77b4', 'log': '#2ca02c', 'mean_var': '#d62728'}
fig, ax = plt.subplots(1, len(LEVERAGES), figsize=(6.2 * len(LEVERAGES), 4.4))
for j, L in enumerate(LEVERAGES):
    for reward in REWARDS:
        tr = traj[(reward, L)]
        ax[j].plot([d for d, *_ in tr], [g for _, g, *_ in tr], '-o', color=COL[reward], label=reward)
    ax[j].axhline(L, color='grey', ls='--', lw=0.8, label=f'cap L={L:g}')
    ax[j].set_title(f'L = {L:g}: mean gross vs steps'); ax[j].set_xlabel('train steps')
    ax[j].set_ylabel('mean gross'); ax[j].legend(fontsize=8)
fig.suptitle('Does start-low + reward keep gross finite? (pnl rides the cap; log/mean_var should not)',
             fontsize=12)
fig.tight_layout(); plt.show()

# blow-up rate per (reward, L)
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(LEVERAGES)); w = 0.26
for i, reward in enumerate(REWARDS):
    ax.bar(x + (i - 1) * w, [final[(reward, L)]['blow_rate'] for L in LEVERAGES], w,
           color=COL[reward], label=reward)
ax.set_xticks(x); ax.set_xticklabels([f'L={L:g}' for L in LEVERAGES])
ax.set_ylabel('blow-up rate'); ax.set_title('per-episode ruin rate by reward and leverage')
ax.legend(fontsize=8); fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Verdict

Read the gross trajectories against the derivation. With start-low exploration:
* **`pnl`** should still climb toward the cap (no interior optimum) — but *gradually* from zero
  rather than starting at L/2, so it no longer instantly ruins; whether it survives depends on
  whether it reaches dangerous gross before the episode ends.
* **`log`** and **`mean_var`** should **plateau at a finite gross** well below the cap (the Kelly
  / mean-variance optimum), with low blow-up — leverage discipline emerging from the reward.

The decisive comparison is `gross/cap` and `blow-up`: if `log`/`mean_var` settle at a stable
interior gross with ~0 blow-up while `pnl` rides high, the leverage problem was the *reward +
exploration*, not the constraint — exactly the Workstream-2 hypothesis. Note L=500 is the stress
case: even start-low may not fully tame `pnl` there (the action maps a thin slice to enormous
gross), which motivates a log-scale magnitude map or a curriculum for extreme caps."""))

write_nb(Path(__file__).resolve().parent / "16_leverage_rewards.ipynb", cells)
print("wrote 16_leverage_rewards.ipynb")
