"""Generator for 26_transaction_costs.ipynb.

Transaction-cost robustness for the OOS dose-response. Identical setup to nb25 (same 9 formation-screened
pairs, same 2 constraints, dsr reward, calibrate 2016-2019 -> eval 2020-2023) with two changes:
  * the training env now charges a proportional transaction cost (TC_BPS bps on per-step turnover) via
    TransactionCostPenalty, so the policy is shaped to trade less,
  * 4 seeds instead of 3.

Everything is evaluated NET OF COST (per-step pnl minus rate * turnover, reconstructed from the position
path so raw / EMA-smoothed / TC-trained / no-TC are all measured the same way). The headline questions:
  1. does the dose-response (principled alpha scales with arbitrage) survive transaction costs?
  2. does TC-aware *training* cut turnover and lift net Sharpe vs the no-TC nb25 agents?
  3. does post-hoc EMA smoothing still help on top of a TC-trained policy (the user's hypothesis that
     PPO won't fully de-jitter even with a turnover penalty)?

Run:  python -m pairs_rl.notebooks._gen_nb26
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

cells = []

cells.append(md(r"""# 26 - Transaction costs: net-of-cost OOS dose-response (calibrated 2016-2019, 4 seeds)

Same experiment as nb25 -- same 9 formation-screened pairs, same two constraints (general `polar_partial`
vs principled `hedged_partial`), `dsr` reward, calibrate **2016-2019**, evaluate across the eight
6-month windows of **2020-2023** -- with two changes:

* **training charges a transaction cost** (`TC_BPS` bps on per-step L1 turnover, via
  `TransactionCostPenalty`), so the policy is *shaped* to trade less, and
* **4 seeds** instead of 3.

Everything here is measured **net of cost**: per-step pnl is reconstructed from the realized position
path as `w_k . r_k + (1-||w_k||) rf - rate*||w_k - w_{k-1}||`, so raw, EMA-smoothed, TC-trained, and the
no-TC nb25 agents are all scored on the *same* net metric. Three questions:
1. does the **dose-response** (principled alpha scales with realized arbitrage) survive costs?
2. does TC-aware *training* **cut turnover and lift net Sharpe** vs the no-TC nb25 agents?
3. does **post-hoc EMA** still help on top of a TC-trained policy? (We expect yes -- PPO won't fully
   de-jitter even with a turnover penalty, which is why the deployment-time smoother stays useful.)

Cost: ~9 x 2 x 4 = **~72 trainings @ 250k** (resumable)."""))

cells.append(code(r"""%load_ext autoreload
%autoreload 2

import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path.cwd()
while ROOT.name and not (ROOT / 'pairs_rl').is_dir():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CACHE = ROOT / '.cache' / 'pairs_rl'

from pairs_rl.data import calibrate_pair_dgp, YFinanceCointegratedPair
from pairs_rl.env_factory import make_pair_env_factory
from pairs_rl.agent import make_agent
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PAIRS = {'V/MA': ('V', 'MA'), 'XOM/CVX': ('XOM', 'CVX'), 'KO/PEP': ('KO', 'PEP'), 'PSX/MPC': ('PSX', 'MPC'),
         'COP/EOG': ('COP', 'EOG'), 'GS/MS': ('GS', 'MS'), 'HD/LOW': ('HD', 'LOW'), 'JPM/BAC': ('JPM', 'BAC'),
         'LMT/NOC': ('LMT', 'NOC'), 'MCD/YUM': ('MCD', 'YUM'), 'PG/CL': ('PG', 'CL')}
CONSTRAINTS = {'general_partial': 'polar_partial', 'principled_partial': 'hedged_partial'}
REWARD = 'dsr'
CAL_START, CAL_END = '2016-01-01', '2019-12-31'        # strictly before the eval period
EP_CAP = 756
BETA_HAT, BETA_HALFLIFE, OLS_WINDOW = 'rolling_ols', 250.0, 126
TC_BPS, RF = 10.0, 0.05                                 # <-- transaction cost ON (10 bps per-leg turnover)
N_ENVS = 8
SEEDS = [0, 1, 2, 3]                                    # 4 seeds
BUDGET = 250_000
EVAL_STARTS = [s.strftime('%Y-%m-%d') for s in pd.date_range('2020-01-01', '2023-07-01', freq='6MS')]
Z_ENTRY, Z_EXIT = 2.0, 0.5
MDIR = ROOT / 'models' / '26_tc_doseresponse'; MDIR.mkdir(parents=True, exist_ok=True)
NOTC_DIR = ROOT / 'models' / '25_oos_doseresponse'      # the no-TC baseline agents (nb25)
NOTC_SEEDS = [0, 1, 2]                                   # nb25 trained 3 seeds
RATE = TC_BPS / 1e4
FORCE_RETRAIN = False
rf_step = np.log1p(RF) / 252.0
print(f"TC={TC_BPS}bps  seeds={SEEDS}  calibrate {CAL_START[:4]}-{CAL_END[:4]} -> eval {[s[:7] for s in EVAL_STARTS]}")"""))

cells.append(md(r"""## Calibrate on 2016-2019, formation screen, arbitrage map (identical to nb25 -- TC-independent)"""))

cells.append(code(r"""def setup_pair(tickers):
    cal = calibrate_pair_dgp(tickers=tickers, start=CAL_START, end=CAL_END,
                             zscore_window=252, cache_dir=CACHE, beta_mode='johansen')
    p = YFinanceCointegratedPair(tickers=tickers, start=CAL_START, end=CAL_END,
                                 zscore_window=252, cache_dir=CACHE); p.reset()
    la = np.asarray(p._features['log_a']); lb = np.asarray(p._features['log_b']); bw = min(504, la.size // 2)
    betas = [float(np.polyfit(lb[i:i + bw], la[i:i + bw], 1)[0]) for i in range(0, la.size - bw + 1, 21)]
    beta_drift = float(np.clip(round(np.std(betas) / abs(cal['beta']), 2), 0.05, 0.5))
    hl = float(cal['half_life']); zw = int(np.clip(round(4 * hl), 21, 252))
    ep = int(min(max(252, round(12 * hl)), EP_CAP)); warm = max(0, OLS_WINDOW - zw)
    lead = pd.Timedelta(days=int(round((zw + warm) * 365 / 252)) + 14)
    return dict(tickers=tickers, cal=cal, beta=float(cal['beta']), hl=hl, zw=zw, ep=ep,
                warm=warm, lead=lead, beta_drift=beta_drift)


def _ann(pnl):
    pnl = np.asarray(pnl, float); r = np.log1p(np.clip(pnl, -0.999, None)); sd = r.std(ddof=1)
    return float((r.mean() - rf_step) / sd * np.sqrt(252.0)) if (len(r) > 2 and sd > 1e-12) else np.nan


def win(spec, start):
    ws = pd.Timestamp(start); we = ws + pd.DateOffset(months=6)
    return (ws - spec['lead']).strftime('%Y-%m-%d'), we.strftime('%Y-%m-%d')


def zrule_sharpe(spec, fs, fe):
    p = YFinanceCointegratedPair(tickers=spec['tickers'], start=fs, end=fe,
                                 zscore_window=spec['zw'], cache_dir=CACHE); p.reset()
    la = np.asarray(p._features['log_a']); lb = np.asarray(p._features['log_b'])
    sp = la - spec['beta'] * lb; zw = spec['zw']; z = np.full(len(sp), np.nan)
    for t in range(zw, len(sp)):
        w = sp[t - zw:t]; z[t] = (sp[t] - w.mean()) / (w.std() + 1e-12)
    dsp = np.diff(sp); pos = 0.0; pnl = []
    for t in range(zw, len(sp) - 1):
        zt = z[t]
        if pos == 0.0:
            pos = -1.0 if zt > Z_ENTRY else (1.0 if zt < -Z_ENTRY else 0.0)
        elif abs(zt) < Z_EXIT:
            pos = 0.0
        pnl.append(pos * dsp[t])
    return _ann(pnl)


specs = {pn: setup_pair(tk) for pn, tk in PAIRS.items()}
PAIRS_USED = [pn for pn in PAIRS if specs[pn]['beta'] > 0.05 and 10 <= specs[pn]['hl'] <= 150]
print(f"kept {len(PAIRS_USED)}/{len(PAIRS)}: {PAIRS_USED}\n")
ARB = {pn: {st[:7]: zrule_sharpe(specs[pn], *win(specs[pn], st)) for st in EVAL_STARTS} for pn in PAIRS_USED}
print("realized arbitrage (z-rule OOS Sharpe) per kept pair x 2020-2023 window:")
print(pd.DataFrame(ARB).T.round(2).to_string())"""))

cells.append(md(r"""## Train with transaction costs (TC_BPS bps), 4 seeds, resumable"""))

cells.append(code(r"""def train_factory(spec, translator, seed):
    return make_pair_env_factory(
        source='synthetic', cal=spec['cal'], tickers=spec['tickers'], start=CAL_START, end=CAL_END,
        zscore_window=spec['zw'], episode_length=spec['ep'], transaction_cost_bps=TC_BPS, reward=REWARD,
        translator=translator, max_leverage=1.0, synthetic_seed=seed, beta_drift=spec['beta_drift'],
        beta_halflife=BETA_HALFLIFE, beta_hat=BETA_HAT, ols_window=OLS_WINDOW, warmup_steps=spec['warm'],
        risk_free_rate=RF, cache_dir=CACHE, t_df=float(spec['cal']['t_df']))


def eval_factory(spec, translator, fs, fe):
    # TC enabled at eval too so reward_components carries the turnover cost; the deterministic policy
    # does not see the reward, so this only affects bookkeeping, not behaviour.
    return make_pair_env_factory(
        source='yahoo', tickers=spec['tickers'], start=fs, end=fe, zscore_window=spec['zw'],
        beta=spec['beta'], random_start=False, episode_length=None, transaction_cost_bps=TC_BPS,
        reward=REWARD, translator=translator, max_leverage=1.0, risk_free_rate=RF, cache_dir=CACHE)


def make_ppo(fac, seed):
    return make_agent('ppo', env_fn=fac, n_envs=N_ENVS, normalize_obs=True, normalize_reward=True,
                      seed=seed, ppo_kwargs={'n_steps': max(256, 1024 // N_ENVS), 'batch_size': 64,
                                             'learning_rate': 3e-4, 'gamma': 0.99, 'gae_lambda': 0.95,
                                             'clip_range': 0.2, 'ent_coef': 0.0, 'verbose': 0})


def stem_of(pn, cname, seed, mdir=MDIR, tc=True):
    a, b = PAIRS[pn]
    tag = f"__tc{int(TC_BPS)}" if tc else ""
    return mdir / f"{a}_{b}__{cname}__{REWARD}{tag}__s{seed}"


_t0 = time.time(); _done = 0; _trained = 0
_N = len(PAIRS_USED) * len(CONSTRAINTS) * len(SEEDS)
for pn in PAIRS_USED:
    spec = specs[pn]
    for cname, tr in CONSTRAINTS.items():
        for seed in SEEDS:
            _done += 1
            stem = stem_of(pn, cname, seed)
            if stem.with_suffix('.zip').exists() and not FORCE_RETRAIN:
                continue
            agent = make_ppo(train_factory(spec, tr, seed), seed)
            agent.learn(total_timesteps=BUDGET); agent.save(str(stem)); agent.close(); _trained += 1
            print(f"[{_done}/{_N}] {stem.name:<42} ({(time.time() - _t0) / 60:.1f} min, {_trained} trained)", flush=True)
print(f"train complete: {_trained} trained this run, {_N - _trained} cached")"""))

cells.append(md(r"""## Net-of-cost evaluation helpers + per-seed metrics

`_roll` captures the realized position path, per-leg returns and gross exposure for a loaded agent.
`_net_pnl` reconstructs the **net-of-cost** per-step return from a position path -- the same formula the
env applies, so a smoothed path is charged its (lower) turnover too. We report, per (pair, constraint):
net beta-adjusted **alpha-Sharpe**, net **raw Sharpe**, **turnover** (mean L1 position change / step),
and **gross exposure -- mean AND max** (the max answers whether the agent ever pushes to the gross<=1
boundary or stays soft; here gross is capped at 1 by construction, so this is deployment intensity, not
leverage). ± = std over the 4 seeds."""))

cells.append(code(r"""class _Loaded:
    def __init__(self, stem, fac):
        self.model = PPO.load(str(stem.with_suffix('.zip')), device='cpu')
        self.vn = VecNormalize.load(str(stem.with_suffix('.vecnorm.pkl')), DummyVecEnv([fac])); self.vn.training = False
    def predict(self, obs):
        return self.model.predict(self.vn.normalize_obs(np.asarray(obs, np.float32)), deterministic=True)


def _roll(ag, fac, max_steps=400):        # position path, per-leg returns, gross exposure
    env = fac(); obs, _ = env.reset(seed=0); W = []; AR = []; GR = []
    for _ in range(max_steps):
        a, _ = ag.predict(obs); obs, r, term, trunc, info = env.step(a)
        W.append(np.asarray(info['final_position'], float)); AR.append(np.asarray(info['asset_returns'], float))
        GR.append(float(info.get('gross_exposure', np.nan)))
        if term or trunc:
            break
    return np.array(W), np.array(AR), np.array(GR)


def _net_pnl(W, AR, rate=RATE):           # env-consistent net-of-cost per-step return for a position path
    out = []; prev = np.zeros(W.shape[1]) if W.ndim == 2 and len(W) else np.zeros(2)
    for k in range(len(W)):
        g = float(np.sum(np.abs(W[k]))); turn = float(np.sum(np.abs(W[k] - prev)))
        out.append(float(np.dot(W[k], AR[k]) + (1.0 - g) * rf_step - rate * turn)); prev = W[k]
    return np.asarray(out)


def _turnover(W):
    prev = np.zeros(W.shape[1]); t = []
    for k in range(len(W)):
        t.append(float(np.sum(np.abs(W[k] - prev)))); prev = W[k]
    return float(np.mean(t)) if t else np.nan


def _sh(p):                               # simple annualized Sharpe on a net-return stream
    p = np.asarray(p, float); sd = p.std(ddof=1)
    return float((p.mean() - rf_step) / sd * np.sqrt(252.0)) if (len(p) > 2 and sd > 1e-12 and np.isfinite(p).all()) else np.nan


def _alpha(P, B):                         # beta-adjusted alpha-Sharpe of a net-return stream P on basket B
    if len(P) < 15 or not np.isfinite(P).all():
        return np.nan
    bl, al = np.polyfit(B, P, 1); rsd = (P - (al + bl * B)).std(ddof=1)
    return float((al - rf_step) / rsd * np.sqrt(252.0)) if rsd > 1e-12 else np.nan


def _cumret(x):
    x = np.asarray(x, float)
    return float(np.exp(np.log1p(np.clip(x, -0.999, None)).sum()) - 1.0) if len(x) else np.nan


_rows = []
for pn in PAIRS_USED:
    spec = specs[pn]
    for cname, tr in CONSTRAINTS.items():
        facs = {st[:7]: eval_factory(spec, tr, *win(spec, st)) for st in EVAL_STARTS}
        for seed in SEEDS:
            ag = _Loaded(stem_of(pn, cname, seed), facs[EVAL_STARTS[0][:7]])
            for k, fac in facs.items():
                W, AR, GR = _roll(ag, fac)
                if len(W) < 15:
                    a = raw = ret = tn = gm = gx = np.nan
                else:
                    P = _net_pnl(W, AR); B = AR.mean(axis=1)
                    a = _alpha(P, B); raw = _sh(P); ret = _cumret(P); tn = _turnover(W)
                    gm = float(np.nanmean(GR)); gx = float(np.nanmax(GR))
                _rows.append(dict(pair=pn, window=k, cname=cname, seed=seed,
                                  alpha=a, raw=raw, ret=ret, turn=tn, gross=gm, gmax=gx))
    print(f"metrics {pn}", flush=True)
RS = pd.DataFrame(_rows); RS.to_csv(MDIR / 'per_seed_metrics_net.csv', index=False)

LBL = {'general_partial': 'GENERAL (unconstrained)', 'principled_partial': 'PRINCIPLED (market-neutral)'}
WL = [s[:7] for s in EVAL_STARTS]; WLAB = [f"{w[:4]}H{1 if w[5:] == '01' else 2}" for w in WL]


def metric_table(cname, col, pct=False):
    sub = RS[RS.cname == cname]
    mean = sub.groupby(['pair', 'window'])[col].mean().unstack('window').reindex(index=PAIRS_USED, columns=WL)
    std = sub.groupby(['pair', 'window'])[col].std(ddof=1).unstack('window').reindex(index=PAIRS_USED, columns=WL)

    def cell(m, s):
        if not np.isfinite(m):
            return '.'
        if pct:
            return f'{100 * m:+.0f}±{100 * s:.0f}%' if np.isfinite(s) else f'{100 * m:+.0f}%'
        return f'{m:+.2f}±{s:.2f}' if np.isfinite(s) else f'{m:+.2f}'

    return pd.DataFrame([[cell(mean.loc[p, w], std.loc[p, w]) for w in WL] for p in PAIRS_USED],
                        index=PAIRS_USED, columns=WLAB)


for cname in CONSTRAINTS:
    for col, name, pct in [('alpha', 'NET beta-adj alpha-Sharpe', False), ('raw', 'NET raw Sharpe', False),
                           ('turn', 'turnover (L1/step)', False), ('gross', 'gross exposure (mean)', False),
                           ('gmax', 'gross exposure (MAX)', False)]:
        t = metric_table(cname, col, pct)
        print(f"\n===========  {LBL[cname]}  |  {name}  (mean ± std over {len(SEEDS)} seeds)  ===========")
        print(t.to_string()); t.to_csv(MDIR / f"tbl_{cname.split('_')[0]}_{col}.csv")

for cname in CONSTRAINTS:
    sub = RS[RS.cname == cname]
    print(f"\n{LBL[cname]}: net raw Sharpe {sub['raw'].mean():+.2f}, turnover {sub['turn'].mean():.3f}/step, "
          f"gross mean {sub['gross'].mean():.2f} / max {sub['gmax'].mean():.2f}")"""))

cells.append(md(r"""## Net-of-cost dose-response: does principled alpha still scale with arbitrage under TC?

Same regression as nb25 (pool the (pair, window) cells; regress seed-averaged **net** alpha and the
principled-minus-general **advantage** on realized arbitrage; pair-clustered bootstrap CI). If the
advantage slope's CI still excludes 0, the constraint thesis is robust to transaction costs."""))

cells.append(code(r"""agg = RS.groupby(['pair', 'window', 'cname'])['alpha'].mean().unstack('cname').reset_index()
agg['arb'] = [ARB[r.pair].get(r.window, np.nan) for r in agg.itertuples()]
agg = agg.rename(columns={'general_partial': 'gen', 'principled_partial': 'pri'})
agg['adv'] = agg['pri'] - agg['gen']
D = agg.dropna(subset=['arb', 'gen', 'pri']).copy(); x = D['arb'].to_numpy()


def report(ycol, name):
    y = D[ycol].to_numpy()
    pr, pp = stats.pearsonr(x, y); sr, sp = stats.spearmanr(x, y); sl = np.polyfit(x, y, 1)[0]
    rng = np.random.default_rng(0); pairs_u = D['pair'].unique(); boot = []
    for _ in range(5000):
        samp = rng.choice(pairs_u, pairs_u.size, replace=True)
        sub = pd.concat([D[D.pair == p] for p in samp])
        if sub['arb'].std() > 1e-9:
            boot.append(np.polyfit(sub['arb'].to_numpy(), sub[ycol].to_numpy(), 1)[0])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{name:<22} slope={sl:+.2f}  pair-clustered 95% CI [{lo:+.2f}, {hi:+.2f}]  "
          f"Pearson r={pr:+.2f} (p={pp:.3g})  Spearman={sr:+.2f} (p={sp:.3g})  n={len(y)}")
    return sl


print(f"NET-OF-COST dose-response across {len(D)} (pair x window) cells, 2020-2023 (TC={TC_BPS}bps):\n")
s_pri = report('pri', 'principled alpha'); s_adv = report('adv', 'alpha-advantage')

fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for k, (yc, ttl) in enumerate([('pri', 'principled net alpha-Sharpe'), ('adv', 'net alpha-advantage')]):
    ax[k].scatter(D['arb'], D[yc], s=28, c='#9467bd', alpha=0.7, zorder=3)
    xs = np.linspace(D['arb'].min(), D['arb'].max(), 50); b0 = np.polyfit(x, D[yc].to_numpy(), 1)
    ax[k].plot(xs, b0[0] * xs + b0[1], color='grey', ls='--', lw=1.3)
    ax[k].axhline(0, color='grey', lw=0.5); ax[k].axvline(0, color='grey', lw=0.5)
    ax[k].set_xlabel('realized arbitrage (z-rule OOS Sharpe)'); ax[k].set_ylabel(ttl); ax[k].set_title(ttl)
fig.suptitle(f'NET-OF-COST OOS dose-response 2020-2023 ({len(D)} cells, TC={TC_BPS}bps, {len(SEEDS)} seeds)', fontsize=11)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Did TC-aware training help? -- TC vs no-TC, raw vs EMA, all net of cost

The decisive A/B. For the **principled** agent we compare four conditions on the *same* net-of-cost
metric and windows:
* **no-TC raw** -- the nb25 agents (trained frictionless), traded as-is,
* **no-TC + EMA(.15)** -- post-hoc smoothing on the nb25 agents (the deployment fix from nb25),
* **TC raw** -- this notebook's agents (trained with the turnover penalty), traded as-is,
* **TC + EMA(.15)** -- post-hoc smoothing on top of the TC-trained policy.

If TC-training works, *TC raw* should beat *no-TC raw* with lower turnover. The user's hypothesis is that
even *TC raw* stays jittery (PPO won't fully de-jitter), so *TC + EMA* should still add on top -- which is
why the post-processing layer matters regardless. ± = std over seeds."""))

cells.append(code(r"""ALPHA = 0.15


def _ema_path(W, al=ALPHA):
    o = W.copy().astype(float)
    for t in range(1, len(W)):
        o[t] = al * W[t] + (1 - al) * o[t - 1]
    return o


def _cond_stats(mdir, seeds, tc_tag):
    # mean over (seed-mean per window) of net Sharpe & turnover, raw and EMA, for the principled agent
    raw_s, ema_s, raw_t, ema_t = {}, {}, {}, {}
    for pn in PAIRS_USED:
        spec = specs[pn]; tr = CONSTRAINTS['principled_partial']
        facs = {st[:7]: eval_factory(spec, tr, *win(spec, st)) for st in EVAL_STARTS}
        rs = []; es = []; rt = []; et = []
        for seed in seeds:
            stem = stem_of(pn, 'principled_partial', seed, mdir=mdir, tc=tc_tag)
            if not stem.with_suffix('.zip').exists():
                continue
            ag = _Loaded(stem, facs[EVAL_STARTS[0][:7]])
            wrs = []; wes = []; wrt = []; wet = []
            for k, fac in facs.items():
                W, AR, GR = _roll(ag, fac)
                if len(W) < 15:
                    continue
                We = _ema_path(W)
                wrs.append(_sh(_net_pnl(W, AR))); wes.append(_sh(_net_pnl(We, AR)))
                wrt.append(_turnover(W)); wet.append(_turnover(We))
            rs.append(np.nanmean(wrs)); es.append(np.nanmean(wes)); rt.append(np.nanmean(wrt)); et.append(np.nanmean(wet))
        raw_s[pn] = (np.nanmean(rs), np.nanstd(rs)); ema_s[pn] = (np.nanmean(es), np.nanstd(es))
        raw_t[pn] = np.nanmean(rt); ema_t[pn] = np.nanmean(et)
    return raw_s, ema_s, raw_t, ema_t


print("rolling no-TC (nb25) agents net-of-cost ...", flush=True)
n_rs, n_es, n_rt, n_et = _cond_stats(NOTC_DIR, NOTC_SEEDS, tc_tag=False)
print("rolling TC (nb26) agents net-of-cost ...", flush=True)
t_rs, t_es, t_rt, t_et = _cond_stats(MDIR, SEEDS, tc_tag=True)

rows = {}
for pn in PAIRS_USED:
    rows[pn] = {'no-TC raw': f'{n_rs[pn][0]:+.2f}', 'no-TC+EMA': f'{n_es[pn][0]:+.2f}',
                'TC raw': f'{t_rs[pn][0]:+.2f}', 'TC+EMA': f'{t_es[pn][0]:+.2f}',
                'turn no-TC->TC': f'{n_rt[pn]:.3f}->{t_rt[pn]:.3f}'}
CMP = pd.DataFrame(rows).T
print(f"\nPRINCIPLED net-of-cost Sharpe (TC={TC_BPS}bps), per pair:\n"); print(CMP.to_string())
CMP.to_csv(MDIR / 'tc_vs_notc_compare.csv')

mn = lambda d: np.nanmean([d[p][0] if isinstance(d[p], tuple) else d[p] for p in PAIRS_USED])
print(f"\nmean net Sharpe   no-TC raw {mn(n_rs):+.2f} | no-TC+EMA {mn(n_es):+.2f} | "
      f"TC raw {mn(t_rs):+.2f} | TC+EMA {mn(t_es):+.2f}")
print(f"mean turnover     no-TC raw {mn(n_rt):.3f} | no-TC+EMA {mn(n_et):.3f} | "
      f"TC raw {mn(t_rt):.3f} | TC+EMA {mn(t_et):.3f}")

fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
xp = np.arange(len(PAIRS_USED)); bw = 0.2
conds = [('no-TC raw', n_rs, '#ff7f0e'), ('no-TC+EMA', n_es, '#ffbb78'),
         ('TC raw', t_rs, '#1f77b4'), ('TC+EMA', t_es, '#9ecae1')]
for i, (lab, d, c) in enumerate(conds):
    ax[0].bar(xp + (i - 1.5) * bw, [d[p][0] for p in PAIRS_USED], bw,
              yerr=[d[p][1] for p in PAIRS_USED], capsize=2, color=c, label=lab)
ax[0].set_xticks(xp); ax[0].set_xticklabels(PAIRS_USED, rotation=30, ha='right', fontsize=7)
ax[0].axhline(0, color='grey', lw=0.5); ax[0].set_ylabel('mean net Sharpe (±seed)')
ax[0].set_title(f'Principled net-of-cost Sharpe (TC={TC_BPS}bps)'); ax[0].legend(fontsize=7)

ax[1].bar(xp - bw, [n_rt[p] for p in PAIRS_USED], bw * 1.8, color='#ff7f0e', label='no-TC raw')
ax[1].bar(xp + bw, [t_rt[p] for p in PAIRS_USED], bw * 1.8, color='#1f77b4', label='TC raw')
ax[1].set_xticks(xp); ax[1].set_xticklabels(PAIRS_USED, rotation=30, ha='right', fontsize=7)
ax[1].set_ylabel('turnover (L1/step)'); ax[1].set_title('Turnover: no-TC vs TC-trained'); ax[1].legend(fontsize=8)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Why TC-aware training had no effect here: the penalty is invisible to the `dsr` reward

The turnover tables above show TC-training barely changed turnover (mean ~0.156 -> 0.155) and net Sharpe
moved only within seed noise -- while a trivial post-hoc EMA cut turnover ~5x and dominated. The cause is
a **scale mismatch**, not a coding issue. Below we measure, in the *training* env, the magnitude of the
base reward vs the transaction-cost penalty (which is subtracted from it).

`dsr` (differential Sharpe) is **scale-invariant** and O(1); the cost penalty is `rate * turnover`, a
return-unit quantity of O(1e-3). So it is a fraction of a percent of the reward signal -- and
`VecNormalize(normalize_reward=True)` then rescales by the (dsr-dominated) reward std, burying it
further. The agent receives essentially **no gradient to reduce turnover**. This is the *dual* of the
nb25 finding (dsr's scale-invariance also removes the conviction-sizing incentive): the same property
makes the policy **cost-blind**. The contrast with return-scale rewards (`log`, `pnl`) -- where the
penalty is ~40-50% of the signal -- motivates nb27, which retrains with `log`."""))

cells.append(code(r"""def _probe_reward(spec, reward, translator='hedged_partial', n=400, seed=0):
    # measure |base reward| vs |transaction-cost penalty| in the TRAINING env (random-action probe)
    fac = make_pair_env_factory(
        source='synthetic', cal=spec['cal'], tickers=spec['tickers'], start=CAL_START, end=CAL_END,
        zscore_window=spec['zw'], episode_length=spec['ep'], transaction_cost_bps=TC_BPS, reward=reward,
        translator=translator, max_leverage=1.0, synthetic_seed=seed, beta_drift=spec['beta_drift'],
        beta_halflife=BETA_HALFLIFE, beta_hat=BETA_HAT, ols_window=OLS_WINDOW, warmup_steps=spec['warm'],
        risk_free_rate=RF, cache_dir=CACHE, t_df=float(spec['cal']['t_df']))
    env = fac(); obs, _ = env.reset(seed=seed); base = []; tc = []
    for _ in range(n):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        rc = info['reward_components']
        k = [kk for kk in rc if kk not in ('transaction_cost', 'total')][0]
        base.append(rc[k]); tc.append(rc['transaction_cost'])
        if term or trunc:
            break
    return float(np.nanmean(np.abs(base))), float(np.nanmean(np.abs(tc)))


rows = []
for pn in PAIRS_USED:
    b, t = _probe_reward(specs[pn], REWARD)
    rows.append(dict(pair=pn, base=b, tc=t, ratio_pct=100 * t / (b + 1e-12)))
DP = pd.DataFrame(rows).set_index('pair')
print(f"Reward-component scale in the TRAINING env (reward={REWARD}, TC={TC_BPS}bps), random-action probe:\n")
print(DP.round(5).to_string())
print(f"\nmean penalty/base under {REWARD}: {DP['ratio_pct'].mean():.3f}%  <- the cost is ~invisible to the gradient")

print("\nFix preview -- penalty/base on V/MA under different base rewards (same TC, same env):")
ratios = {}
for rwd in ['dsr', 'log', 'pnl']:
    b, t = _probe_reward(specs['V/MA'], rwd)
    ratios[rwd] = 100 * t / (b + 1e-12)
    print(f"  {rwd:>4}: base {b:.5f}  tc {t:.5f}  penalty/base {ratios[rwd]:.2f}%")
print("\n=> dsr (scale-invariant) buries the cost; log/pnl (return units) expose it. nb27 retrains with log.")

fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.bar(range(3), [ratios['dsr'], ratios['log'], ratios['pnl']], color=['#9467bd', '#2ca02c', '#1f77b4'])
ax.set_yscale('log'); ax.set_xticks(range(3)); ax.set_xticklabels(['dsr\n(used here)', 'log', 'pnl'])
ax.set_ylabel('penalty / base reward (%, log scale)')
ax.set_title(f'Transaction-cost penalty salience by reward (V/MA, TC={TC_BPS}bps)')
for i, v in enumerate([ratios['dsr'], ratios['log'], ratios['pnl']]):
    ax.text(i, v, f'{v:.2f}%', ha='center', va='bottom', fontsize=9)
fig.tight_layout(); plt.show()"""))

write_nb(Path(__file__).resolve().parent / "26_transaction_costs.ipynb", cells)
print("wrote 26_transaction_costs.ipynb")
