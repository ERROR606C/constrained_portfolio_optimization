"""Generator for 18_leverage_full_stack.ipynb.

Stacks all three leverage fixes on V/MA and asks whether PPO now recovers the analytic optimum:
  #1 log-scale gross map  (polar_log_levered)        -> conditioning
  #2 edge/vol state features (include_risk_features)  -> the Kelly target g*=mu/sigma^2 is OBSERVABLE
  #3 variance reduction: EMA mean-var reward + bigger batch + lower GAE lambda + reward-norm OFF
Compares the trained gross to the optimum: pnl->cap, log->mu/sigma^2, mean_var->mu/(2*lambda*sigma^2).

Run:  python -m pairs_rl.notebooks._gen_nb18
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

cells = []

cells.append(md(r"""# 18 - Leverage, full stack: can PPO recover the analytic optimum?

nb16 showed PPO stalls at gross≈1 (linear map, ill-conditioned); nb17's log map helped but the
**SNR** still capped the climb. Here we stack all three fixes and test whether the trained gross
finally tracks the optimum:

| fix | what it addresses |
|---|---|
| **#1** log-scale gross map (`polar_log_levered`) | action *conditioning* (well-scaled at any cap) |
| **#2** edge/vol state features (`include_risk_features`) | the optimum becomes an *observable* feature |
| **#3** EMA mean-var reward + bigger batch + lower GAE λ + **reward-norm off** | gradient *variance* / leverage signal |

The optimum each reward implies (for per-unit-gross excess mean **μ** and variance **σ²**):

$$g^\star_{\text{pnl}} = \text{cap}, \qquad g^\star_{\text{log}} = \frac{\mu}{\sigma^2}\ (\text{Kelly}), \qquad g^\star_{\text{mean-var}} = \frac{\mu}{2\lambda\sigma^2}.$$

#2 hands the agent online `μ̂, σ̂`, so `g*` is a near-linear readout (`edge`, `ret_vol`, `kelly`
features); #3 lowers the gradient noise so it can settle there. **Reward normalization is OFF**
— it is scale-invariant and would erase the leverage signal (PPO's advantage normalization still
keeps the gradient well-scaled)."""))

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

# the full fix stack
TRANSLATOR = 'polar_log_levered'      # #1 conditioning
INCLUDE_RISK = True                   # #2 edge/vol/kelly state features
MV_EMA, MV_ETA = True, 0.02           # #3 lower-variance mean-var penalty
MIN_GROSS = 0.05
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

print(f"V/MA: HL={HL:.1f}d  t_df={cal['t_df']:.2f}  ZW={ZSCORE_WINDOW}  BETA_DRIFT={BETA_DRIFT}  "
      f"MV_LAMBDA={MV_LAMBDA}  | stack: {TRANSLATOR}, risk_feats={INCLUDE_RISK}, mv_ema={MV_EMA}")"""))

cells.append(md(r"""## Builders (full stack)

`train_factory` enables the log map **and** the edge/vol features **and** the EMA mean-var
penalty. `make_ppo` turns reward-norm **off** and uses a bigger rollout (4096) with lower GAE λ.
`apply_start_low` inverts the log map to start at gross ≈ 1."""))

cells.append(code(r"""def train_factory(reward, L, seed):
    return make_pair_env_factory(
        source='synthetic', cal=cal, tickers=(TICKER_A, TICKER_B),
        start=TRAIN_START, end=TRAIN_END, zscore_window=ZSCORE_WINDOW,
        episode_length=EPISODE_LEN, transaction_cost_bps=TC_BPS, reward=reward,
        mv_lambda=MV_LAMBDA, mv_ema=MV_EMA, mv_eta=MV_ETA, include_risk_features=INCLUDE_RISK,
        translator=TRANSLATOR, max_leverage=L, synthetic_seed=seed, beta_drift=BETA_DRIFT,
        beta_halflife=BETA_HALFLIFE, beta_hat=BETA_HAT, ols_window=OLS_WINDOW,
        warmup_steps=WARMUP_STEPS, risk_free_rate=RF, cache_dir=CACHE, t_df=float(cal['t_df']))


def make_ppo(fac, seed):
    return make_agent('ppo', env_fn=fac, n_envs=N_ENVS, normalize_obs=True,
                      normalize_reward=False, seed=seed,   # OFF: leverage is a scale property
                      ppo_kwargs={'n_steps': 1024, 'batch_size': 256, 'learning_rate': 3e-4,
                                  'gamma': 0.99, 'gae_lambda': 0.90, 'clip_range': 0.2,
                                  'ent_coef': 0.0, 'n_epochs': 10, 'verbose': 0})


def apply_start_low(agent, L, mag_idx=MAG_IDX, log_std=MAG_LOGSTD,
                    start_gross=START_GROSS, min_gross=MIN_GROSS):
    rho0 = float(np.clip(np.log(start_gross / min_gross) / np.log(L / min_gross), 0.0, 1.0))
    pol = agent.model.policy
    with torch.no_grad():
        pol.action_net.bias[mag_idx] = float(2.0 * rho0 - 1.0)
        pol.log_std[mag_idx] = float(log_std)


def eval_point(agent, fac, n_ep, seed0=20_000):
    return summarize(rollout(agent, fac, n_ep=n_ep, seed0=seed0, max_steps=EPISODE_LEN + 5), rf=RF)


def agent_unit_stream(agent, fac, n_ep=12, seed0=33_000):
    # the agent's realized PER-UNIT-GROSS return (risky_pnl / gross) -> its own edge/vol
    xs = []
    for k in range(n_ep):
        env = fac(); obs, _ = env.reset(seed=seed0 + k)
        for _ in range(EPISODE_LEN + 5):
            a, _ = agent.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            g = float(info.get('gross_exposure', 0.0))
            if g > 1e-9:
                xs.append(float(info['risky_pnl']) / g)
            if term or trunc:
                break
    return np.asarray(xs, dtype=float)"""))

cells.append(md(r"""## (A) Reward landscape (the target optima)"""))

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
mu_ex = float(x.mean()) - rf_step
var_x = float(x.var())
g_kelly, g_mv = mu_ex / var_x, mu_ex / (2 * MV_LAMBDA * var_x)
print(f"signal daily Sharpe={mu_ex / np.sqrt(var_x) * np.sqrt(252):.2f}  sigma={np.sqrt(var_x):.5f}")
print(f"TARGET optima: pnl->cap   log->Kelly g*={g_kelly:.2f}   mean_var->g*={g_mv:.2f}")


def target_gross(reward, L):
    return L if reward == 'pnl' else (min(g_kelly, L) if reward == 'log' else min(g_mv, L))"""))

cells.append(md(r"""## (B) Train the 3×3 grid (full stack)"""))

cells.append(code(r"""traj, final, agent_unit = {}, {}, {}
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
        agent_unit[(reward, L)] = agent_unit_stream(agent, eval_fac)   # for the self-Kelly check
        agent.close()
print(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")"""))

cells.append(md(r"""## Results: trained gross vs analytic optimum"""))

cells.append(code(r"""rows = []
for reward in REWARDS:
    for L in LEVERAGES:
        s = final[(reward, L)]; tg = target_gross(reward, L)
        rows.append({'reward': reward, 'L': L, 'final gross': s['mean_gross'],
                     'target g*': tg, 'gross/target': s['mean_gross'] / tg,
                     'blow-up': s['blow_rate'], 'Sharpe_d': s['sharpe_daily']})
res_df = pd.DataFrame(rows)
print('=== full stack: trained gross vs target optimum ===')
print(res_df.round(3).to_string(index=False))"""))

cells.append(code(r"""COL = {'pnl': '#1f77b4', 'log': '#2ca02c', 'mean_var': '#d62728'}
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
fig.suptitle('Full stack: dotted = Kelly (green) / mean-var (red) optima, dashed = cap', fontsize=12)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Self-Kelly check: is the agent at *its own* optimum?

The `g*=5.9/3.7` targets are the **z-rule's** Kelly. The trained free-direction agent has a
*different, weaker* edge, so its own optimum is lower. Here we compute each agent's Kelly from
**its own realized per-unit-gross returns** (`μ̂/σ̂²`) and compare to where it converged. If the
converged gross ≈ self-Kelly (points on `y=x`), the agents are optimal *for their edge* — and the
gap to 5.9 is the edge being weaker than the z-rule's, not an optimization failure."""))

cells.append(code(r"""def kelly_of(xu):
    xu = xu[np.isfinite(xu)]
    if xu.size < 10 or xu.var() < 1e-15:
        return float('nan'), float('nan')
    mu = float(xu.mean()) - rf_step; var = float(xu.var())
    return mu / var, mu / np.sqrt(var) * np.sqrt(252.0)


rows = []
for reward in REWARDS:
    for L in LEVERAGES:
        sk, ssh = kelly_of(agent_unit[(reward, L)])
        rows.append({'reward': reward, 'L': L,
                     'converged gross': final[(reward, L)]['mean_gross'],
                     'self-Kelly mu/sig2': sk, 'agent Sharpe_d': ssh,
                     'z-rule Kelly': g_kelly})
self_df = pd.DataFrame(rows)
print('=== agent self-Kelly (from its OWN realized returns) vs where it converged ===')
print(self_df.round(2).to_string(index=False))

fig, ax = plt.subplots(figsize=(6.6, 6))
for reward in REWARDS:
    xs = [kelly_of(agent_unit[(reward, L)])[0] for L in LEVERAGES]
    ys = [final[(reward, L)]['mean_gross'] for L in LEVERAGES]
    ax.scatter(xs, ys, color=COL[reward], s=70, label=reward, zorder=3)
lim = float(np.nanmax([np.nanmax(self_df['self-Kelly mu/sig2'].values), 2.0]) * 1.2)
ax.plot([0, lim], [0, lim], 'k--', lw=0.8, label='y=x (at own optimum)')
ax.axhline(g_kelly, color='grey', ls=':', lw=1, label=f'z-rule Kelly {g_kelly:.1f}')
ax.set_xlabel("self-Kelly  μ̂/σ̂²  (agent's own edge)"); ax.set_ylabel('converged mean gross')
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.set_title('Is the agent at ITS OWN optimum?'); ax.legend(fontsize=8)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Verdict

If the full stack worked, `gross/target ≈ 1`: `log` converges near Kelly (≈5.9, capped by L),
`mean_var` near ≈3.7, and `pnl` toward the cap (blowing up at L=500). That would confirm the
leverage-learning failure was **conditioning + representability + SNR**, all fixable, and that
PPO *can* recover the analytic optimum once the action geometry, observability, and gradient
variance are addressed. Residual gaps tell us which layer still binds (e.g. `pnl` short of the
cap = SNR-limited even after #3; `log`/`mean_var` off-target = the edge/vol features need a
better window, `risk_eta`)."""))

write_nb(Path(__file__).resolve().parent / "18_leverage_full_stack.ipynb", cells)
print("wrote 18_leverage_full_stack.ipynb")
