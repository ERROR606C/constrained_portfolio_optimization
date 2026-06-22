"""Generator for 27_transaction_costs_log.ipynb.

The fix for nb26. nb26 showed a return-unit transaction-cost penalty is invisible to the scale-invariant
`dsr` reward (penalty/base ~ 0.08%), so TC-aware training did nothing. Here we retrain the *same*
experiment with `REWARD='log'` (LogReturnReward), for which the penalty is ~40-50% of the base signal
and therefore actually shapes the policy. Bonus: log-utility (Kelly/growth) is non-scale-invariant, so it
also restores the conviction-sizing incentive the dsr agent lacked.

Everything else is identical to nb26 (same 9 screened pairs, 2 constraints, cal 2016-2019 -> eval
2020-2023, 4 seeds, net-of-cost scoring). The headline comparison loads three agent families and scores
them on the SAME net-of-cost metric:
  * no-TC (dsr)  -- nb25 frictionless agents,
  * dsr+TC       -- nb26 (penalty invisible),
  * log+TC       -- this notebook (penalty bites),
each raw and with post-hoc EMA, reporting net Sharpe and turnover.

`RUN_PAIRS` lets you train a subset first (validation slice) before committing to the full ~72 trainings.

Run:  python -m pairs_rl.notebooks._gen_nb27
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

cells = []

cells.append(md(r"""# 27 - Transaction costs with a return-scale reward (`net_log`): making the penalty bite

**The fix for nb26.** nb26's diagnostic showed the transaction-cost penalty is only ~0.08% of the
scale-invariant `dsr` reward, so TC-aware training had no effect on turnover. Here we retrain the *same*
experiment with **`REWARD='net_log'`** -- the exact net-of-cost log growth `log(1 + pnl - cost)` (cost
folded inside the log) -- for which the cost is ~40-50% of the base signal and therefore actually shapes
the policy. (It equals `log` + an additive turnover penalty to O(cost*pnl)~1e-7 at 10bps; the inside-log
form is the correct one under leverage/large costs.) Log-utility is also **non-scale-invariant** (a
Kelly/growth objective), so it restores the conviction-sizing incentive the `dsr` agent lacked -- it
addresses the nb25 sizing gap and the nb26 cost-blindness at once.

Identical setup otherwise: same 9 formation-screened pairs, general (`polar_partial`) vs principled
(`hedged_partial`), calibrate **2016-2019**, evaluate net-of-cost across the eight 6-month windows of
**2020-2023**, 4 seeds. The **z-rule benchmark now also pays the 10bps** (so realized arbitrage = net
tradeable arbitrage), and we sweep its entry threshold to benchmark against the *best* rule, not a rigid
one. The headline cell scores three agent families on the *same* net metric: **no-TC (dsr, nb25)**,
**dsr+TC (nb26)**, **net_log+TC (here)** -- raw and EMA-smoothed -- reporting net Sharpe and turnover. If
`net_log+TC` cuts turnover below `dsr+TC`/no-TC, TC-aware training works once the reward is
commensurable.

Set `RUN_PAIRS` to a short list to train a **validation slice** first (resumable; the full run reuses
it)."""))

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
REWARD = 'net_log'                                      # <-- exact net-of-cost log growth: log(1+pnl-cost)
CAL_START, CAL_END = '2016-01-01', '2019-12-31'
EP_CAP = 756
BETA_HAT, BETA_HALFLIFE, OLS_WINDOW = 'rolling_ols', 250.0, 126
TC_BPS, RF = 10.0, 0.05
N_ENVS = 8
SEEDS = [0, 1, 2, 3]
BUDGET = 250_000
EVAL_STARTS = [s.strftime('%Y-%m-%d') for s in pd.date_range('2020-01-01', '2023-07-01', freq='6MS')]
Z_ENTRY, Z_EXIT = 2.0, 0.5
ZRULE_ENTRIES = [1.0, 1.5, 2.0, 2.5, 3.0]               # z-rule entry-threshold sweep (exit fixed at Z_EXIT)
MDIR = ROOT / 'models' / '27_tc_log'; MDIR.mkdir(parents=True, exist_ok=True)
NB25_DIR = ROOT / 'models' / '25_oos_doseresponse'      # no-TC dsr agents
NB25_SEEDS = [0, 1, 2]
NB26_DIR = ROOT / 'models' / '26_tc_doseresponse'       # dsr+TC agents
RATE = TC_BPS / 1e4
RUN_PAIRS = None                                        # None -> all kept pairs; or e.g. ['V/MA', 'MCD/YUM']
FORCE_RETRAIN = False
rf_step = np.log1p(RF) / 252.0
print(f"reward={REWARD}  TC={TC_BPS}bps  seeds={SEEDS}  cal {CAL_START[:4]}-{CAL_END[:4]} -> eval {[s[:7] for s in EVAL_STARTS]}")"""))

cells.append(md(r"""## Calibrate on 2016-2019, formation screen, arbitrage map (identical to nb25/nb26)"""))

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


def zrule_net(spec, fs, fe, entry=Z_ENTRY, exit_=Z_EXIT, rate=RATE):
    # textbook z-score reversion rule, scored NET of transaction cost. Worked in gross-1 normalized
    # units (divide the spread pnl by 1+beta) so the cost matches the agents': a full entry/exit moves
    # the gross-1 leg weights by L1 = 1, so cost = rate * |Δpos| (pos in {-1,0,1}; a flip costs 2*rate).
    p = YFinanceCointegratedPair(tickers=spec['tickers'], start=fs, end=fe,
                                 zscore_window=spec['zw'], cache_dir=CACHE); p.reset()
    la = np.asarray(p._features['log_a']); lb = np.asarray(p._features['log_b'])
    sp = la - spec['beta'] * lb; zw = spec['zw']; z = np.full(len(sp), np.nan)
    for t in range(zw, len(sp)):
        w = sp[t - zw:t]; z[t] = (sp[t] - w.mean()) / (w.std() + 1e-12)
    dsp = np.diff(sp); b1 = 1.0 + spec['beta']; pos = 0.0; prev = 0.0; net = []
    for t in range(zw, len(sp) - 1):
        zt = z[t]
        if pos == 0.0:
            pos = -1.0 if zt > entry else (1.0 if zt < -entry else 0.0)
        elif abs(zt) < exit_:
            pos = 0.0
        net.append(pos * dsp[t] / b1 - rate * abs(pos - prev)); prev = pos
    return _ann(net)


specs = {pn: setup_pair(tk) for pn, tk in PAIRS.items()}
PAIRS_USED = [pn for pn in PAIRS if specs[pn]['beta'] > 0.05 and 10 <= specs[pn]['hl'] <= 150]
print(f"kept {len(PAIRS_USED)}/{len(PAIRS)}: {PAIRS_USED}\n")
# realized arbitrage = NET-of-cost z-rule Sharpe (entry |z|>2, exit |z|<0.5) -- the benchmark now pays
# the same 10bps the agents do, so the dose-response x-axis is net tradeable arbitrage.
ARB = {pn: {st[:7]: zrule_net(specs[pn], *win(specs[pn], st)) for st in EVAL_STARTS} for pn in PAIRS_USED}
print(f"realized arbitrage (NET-of-cost z-rule Sharpe, TC={TC_BPS}bps) per kept pair x 2020-2023 window:")
print(pd.DataFrame(ARB).T.round(2).to_string())"""))

cells.append(md(r"""## z-rule benchmark robustness: entry-threshold sweep (net of cost)

The canonical z-rule (enter |z|>2, exit |z|<0.5) is one rigid choice. A fair benchmark for the agent is
the **best** z-rule, not an arbitrary threshold -- and the rule's sensitivity to the entry band is itself
informative. We sweep the entry threshold over {1, 1.5, 2, 2.5, 3} (exit fixed at 0.5), each **net of the
same 10bps**, pooled over all pairs x windows. A lower entry trades more often (more cost, more signal); a
higher entry trades rarely (less cost, fewer opportunities). The best entry by mean net Sharpe is the
benchmark the RL ultimately has to beat."""))

cells.append(code(r"""ZTHRESH = {}
for e in ZRULE_ENTRIES:
    vals = np.array([zrule_net(specs[pn], *win(specs[pn], st), entry=e)
                     for pn in PAIRS_USED for st in EVAL_STARTS], float)
    m = np.isfinite(vals)
    ZTHRESH[e] = dict(meanSharpe=float(np.nanmean(vals)), medianSharpe=float(np.nanmedian(vals)),
                      pct_pos=float(100 * np.mean(vals[m] > 0)), n=int(m.sum()))
ZT = pd.DataFrame(ZTHRESH).T; ZT.index.name = 'entry |z|>'
print(f"z-rule entry-threshold sweep (exit |z|<{Z_EXIT}, NET of {TC_BPS}bps), pooled over "
      f"{len(PAIRS_USED)} pairs x {len(EVAL_STARTS)} windows:\n")
print(ZT.round(3).to_string())
best = max(ZRULE_ENTRIES, key=lambda e: ZTHRESH[e]['meanSharpe'])
print(f"\nbest entry by mean net Sharpe: |z|>{best} ({ZTHRESH[best]['meanSharpe']:+.3f})  |  "
      f"canonical |z|>2.0: {ZTHRESH[2.0]['meanSharpe']:+.3f}")
ZT.to_csv(MDIR / 'zrule_threshold_sweep.csv')

# per-pair: net z-rule Sharpe by entry threshold (mean over windows) + each pair's best
rowsd = {}
for pn in PAIRS_USED:
    perw = {e: float(np.nanmean([zrule_net(specs[pn], *win(specs[pn], st), entry=e) for st in EVAL_STARTS]))
            for e in ZRULE_ENTRIES}
    be = max(ZRULE_ENTRIES, key=lambda e: perw[e] if np.isfinite(perw[e]) else -9)
    rowsd[pn] = {**{f'|z|>{e}': f'{perw[e]:+.2f}' for e in ZRULE_ENTRIES}, 'best': f'|z|>{be}'}
print("\nper-pair net z-rule Sharpe by entry threshold (mean over windows):")
print(pd.DataFrame(rowsd).T.to_string())

fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.plot(ZRULE_ENTRIES, [ZTHRESH[e]['meanSharpe'] for e in ZRULE_ENTRIES], '-o', color='#1f77b4', label='mean')
ax.plot(ZRULE_ENTRIES, [ZTHRESH[e]['medianSharpe'] for e in ZRULE_ENTRIES], '--s', color='#ff7f0e', label='median')
ax.axvline(2.0, color='grey', ls=':', lw=1, label='canonical |z|>2'); ax.axhline(0, color='grey', lw=0.5)
ax.set_xlabel('entry threshold  |z| >'); ax.set_ylabel(f'net z-rule Sharpe (TC={TC_BPS}bps)')
ax.set_title('z-rule entry-threshold sensitivity, net of cost'); ax.legend(fontsize=8)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Train with `net_log` reward + transaction cost (4 seeds, resumable)

Set `RUN_PAIRS = ['V/MA', 'MCD/YUM']` (or any subset) above to train a validation slice first; the full
run reuses whatever is already on disk."""))

cells.append(code(r"""def train_factory(spec, translator, seed):
    return make_pair_env_factory(
        source='synthetic', cal=spec['cal'], tickers=spec['tickers'], start=CAL_START, end=CAL_END,
        zscore_window=spec['zw'], episode_length=spec['ep'], transaction_cost_bps=TC_BPS, reward=REWARD,
        translator=translator, max_leverage=1.0, synthetic_seed=seed, beta_drift=spec['beta_drift'],
        beta_halflife=BETA_HALFLIFE, beta_hat=BETA_HAT, ols_window=OLS_WINDOW, warmup_steps=spec['warm'],
        risk_free_rate=RF, cache_dir=CACHE, t_df=float(spec['cal']['t_df']))


def eval_factory(spec, translator, fs, fe):
    return make_pair_env_factory(
        source='yahoo', tickers=spec['tickers'], start=fs, end=fe, zscore_window=spec['zw'],
        beta=spec['beta'], random_start=False, episode_length=None, transaction_cost_bps=TC_BPS,
        reward=REWARD, translator=translator, max_leverage=1.0, risk_free_rate=RF, cache_dir=CACHE)


def make_ppo(fac, seed):
    return make_agent('ppo', env_fn=fac, n_envs=N_ENVS, normalize_obs=True, normalize_reward=True,
                      seed=seed, ppo_kwargs={'n_steps': max(256, 1024 // N_ENVS), 'batch_size': 64,
                                             'learning_rate': 3e-4, 'gamma': 0.99, 'gae_lambda': 0.95,
                                             'clip_range': 0.2, 'ent_coef': 0.0, 'verbose': 0})


def stem(pn, cname, reward, tc, seed, mdir):
    a, b = PAIRS[pn]; tag = f"__tc{int(TC_BPS)}" if tc else ""
    return mdir / f"{a}_{b}__{cname}__{reward}{tag}__s{seed}"


def stem_of(pn, cname, seed):                 # this notebook's agents: log + TC
    return stem(pn, cname, REWARD, True, seed, MDIR)


TRAIN_PAIRS = RUN_PAIRS if RUN_PAIRS else PAIRS_USED
_t0 = time.time(); _done = 0; _trained = 0
_N = len(TRAIN_PAIRS) * len(CONSTRAINTS) * len(SEEDS)
for pn in TRAIN_PAIRS:
    spec = specs[pn]
    for cname, tr in CONSTRAINTS.items():
        for seed in SEEDS:
            _done += 1
            st = stem_of(pn, cname, seed)
            if st.with_suffix('.zip').exists() and not FORCE_RETRAIN:
                continue
            agent = make_ppo(train_factory(spec, tr, seed), seed)
            agent.learn(total_timesteps=BUDGET); agent.save(str(st)); agent.close(); _trained += 1
            print(f"[{_done}/{_N}] {st.name:<42} ({(time.time() - _t0) / 60:.1f} min, {_trained} trained)", flush=True)
print(f"train complete: {_trained} trained this run, {_N - _trained} cached  (pairs: {TRAIN_PAIRS})")"""))

cells.append(md(r"""## Net-of-cost evaluation helpers + per-seed metrics (net_log+TC agents)"""))

cells.append(code(r"""class _Loaded:
    def __init__(self, st, fac):
        self.model = PPO.load(str(st.with_suffix('.zip')), device='cpu')
        self.vn = VecNormalize.load(str(st.with_suffix('.vecnorm.pkl')), DummyVecEnv([fac])); self.vn.training = False
    def predict(self, obs):
        return self.model.predict(self.vn.normalize_obs(np.asarray(obs, np.float32)), deterministic=True)


def _roll(ag, fac, max_steps=400):
    env = fac(); obs, _ = env.reset(seed=0); W = []; AR = []; GR = []
    for _ in range(max_steps):
        a, _ = ag.predict(obs); obs, r, term, trunc, info = env.step(a)
        W.append(np.asarray(info['final_position'], float)); AR.append(np.asarray(info['asset_returns'], float))
        GR.append(float(info.get('gross_exposure', np.nan)))
        if term or trunc:
            break
    return np.array(W), np.array(AR), np.array(GR)


def _net_pnl(W, AR, rate=RATE):
    out = []; prev = np.zeros(W.shape[1]) if (W.ndim == 2 and len(W)) else np.zeros(2)
    for k in range(len(W)):
        g = float(np.sum(np.abs(W[k]))); turn = float(np.sum(np.abs(W[k] - prev)))
        out.append(float(np.dot(W[k], AR[k]) + (1.0 - g) * rf_step - rate * turn)); prev = W[k]
    return np.asarray(out)


def _turnover(W):
    prev = np.zeros(W.shape[1]); t = []
    for k in range(len(W)):
        t.append(float(np.sum(np.abs(W[k] - prev)))); prev = W[k]
    return float(np.mean(t)) if t else np.nan


def _sh(p):
    p = np.asarray(p, float); sd = p.std(ddof=1)
    return float((p.mean() - rf_step) / sd * np.sqrt(252.0)) if (len(p) > 2 and sd > 1e-12 and np.isfinite(p).all()) else np.nan


def _alpha(P, B):
    if len(P) < 15 or not np.isfinite(P).all():
        return np.nan
    bl, al = np.polyfit(B, P, 1); rsd = (P - (al + bl * B)).std(ddof=1)
    return float((al - rf_step) / rsd * np.sqrt(252.0)) if rsd > 1e-12 else np.nan


CMP_PAIRS = RUN_PAIRS if RUN_PAIRS else PAIRS_USED      # pairs available in this notebook's net_log+TC set
_rows = []
for pn in CMP_PAIRS:
    spec = specs[pn]
    for cname, tr in CONSTRAINTS.items():
        facs = {st[:7]: eval_factory(spec, tr, *win(spec, st)) for st in EVAL_STARTS}
        for seed in SEEDS:
            if not stem_of(pn, cname, seed).with_suffix('.zip').exists():
                continue
            ag = _Loaded(stem_of(pn, cname, seed), facs[EVAL_STARTS[0][:7]])
            for k, fac in facs.items():
                W, AR, GR = _roll(ag, fac)
                if len(W) < 15:
                    a = raw = tn = gm = gx = np.nan
                else:
                    P = _net_pnl(W, AR); B = AR.mean(axis=1)
                    a = _alpha(P, B); raw = _sh(P); tn = _turnover(W); gm = float(np.nanmean(GR)); gx = float(np.nanmax(GR))
                _rows.append(dict(pair=pn, window=k, cname=cname, seed=seed, alpha=a, raw=raw, turn=tn, gross=gm, gmax=gx))
    print(f"metrics {pn}", flush=True)
RS = pd.DataFrame(_rows); RS.to_csv(MDIR / 'per_seed_metrics_net.csv', index=False)

LBL = {'general_partial': 'GENERAL', 'principled_partial': 'PRINCIPLED'}
WL = [s[:7] for s in EVAL_STARTS]; WLAB = [f"{w[:4]}H{1 if w[5:] == '01' else 2}" for w in WL]
for cname in CONSTRAINTS:
    sub = RS[RS.cname == cname]
    if sub.empty:
        continue
    print(f"\n{LBL[cname]} (net_log+TC): net alpha-Sharpe {sub['alpha'].mean():+.2f}, net raw Sharpe {sub['raw'].mean():+.2f}, "
          f"turnover {sub['turn'].mean():.3f}/step, gross mean {sub['gross'].mean():.2f} / max {sub['gmax'].mean():.2f}")"""))

cells.append(md(r"""## Per-asset x per-window matrices, aggregated by seed (net_log+TC)

Rows = pairs, columns = the eight 6-month windows (2020H1 ... 2023H2); each cell = **mean +/- std over
the 4 seeds**. One matrix per (constraint, metric): net beta-adjusted alpha-Sharpe, net raw Sharpe,
turnover, gross exposure. The z-rule net-of-cost Sharpe (= realized arbitrage) is shown in the same
layout for reference. Uses the per-seed metrics `RS` computed above -- no re-rolling. (`.` = no usable data.)"""))

cells.append(code(r"""def metric_table(cname, col, pct=False):
    # rows = pairs, columns = half-year windows, each cell = "mean +/- std" over the seeds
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
                           ('turn', 'turnover (L1/step)', False), ('gross', 'gross exposure (mean)', False)]:
        t = metric_table(cname, col, pct)
        print(f"\n===========  {LBL[cname]}  |  {name}  (mean ± std over {len(SEEDS)} seeds, net_log+TC)  ===========")
        print(t.to_string()); t.to_csv(MDIR / f"tbl27_{cname.split('_')[0]}_{col}.csv")

# z-rule net-of-cost Sharpe (= realized arbitrage), same layout, for reference
zt = pd.DataFrame([[('.' if not np.isfinite(ARB[p].get(w, np.nan)) else f'{ARB[p][w]:+.2f}') for w in WL]
                   for p in PAIRS_USED], index=PAIRS_USED, columns=WLAB)
print(f"\n===========  Z-RULE (net of {TC_BPS}bps, entry|z|>2)  |  Sharpe (= realized arbitrage)  ===========")
print(zt.to_string()); zt.to_csv(MDIR / 'tbl27_zrule_sharpe.csv')"""))

cells.append(md(r"""## Headline: agent vs the z-rule ARRAY (per stock), all net of cost

Two questions in one cell, **principled** agent, same net-of-cost metric and windows:

1. **Did making the penalty bite reduce turnover?** Compare the agent families net_log+TC (here) /
   dsr+TC (nb26) / no-TC (nb25). If net_log internalised the cost, its **turnover** drops below the
   others (right panel).
2. **Does the agent beat the z-rule -- benchmarked against the whole array, not one rigid threshold?**
   For each pair we show the z-rule net Sharpe at **every** entry in {1, 1.5, 2, 2.5, 3}, plus a
   **formation-tuned** z-rule (entry chosen on 2016-2019 -> ex-ante, no look-ahead -- the honest
   deployable benchmark) and the agents. The per-pair **BEST** column shows what wins for that stock;
   the array min-max band shows z-rule sensitivity; the hindsight-best (array max) is an upper bound.

± = std over seeds. Only pairs trained in this notebook's net_log+TC set are shown."""))

cells.append(code(r"""ALPHA = 0.15


def _ema_path(W, al=ALPHA):
    o = W.copy().astype(float)
    for t in range(1, len(W)):
        o[t] = al * W[t] + (1 - al) * o[t - 1]
    return o


def _family_stats(mdir, reward, tc, seeds, pairs):
    # principled agent: per-pair mean (over seeds) of net raw Sharpe, EMA Sharpe, raw turnover, EMA turnover
    out = {}
    for pn in pairs:
        spec = specs[pn]; tr = CONSTRAINTS['principled_partial']
        facs = {st[:7]: eval_factory(spec, tr, *win(spec, st)) for st in EVAL_STARTS}
        rs = []; es = []; rt = []; et = []
        for seed in seeds:
            st = stem(pn, 'principled_partial', reward, tc, seed, mdir)
            if not st.with_suffix('.zip').exists():
                continue
            ag = _Loaded(st, facs[EVAL_STARTS[0][:7]])
            wrs = []; wes = []; wrt = []; wet = []
            for k, fac in facs.items():
                W, AR, GR = _roll(ag, fac)
                if len(W) < 15:
                    continue
                We = _ema_path(W)
                wrs.append(_sh(_net_pnl(W, AR))); wes.append(_sh(_net_pnl(We, AR)))
                wrt.append(_turnover(W)); wet.append(_turnover(We))
            if wrs:
                rs.append(np.nanmean(wrs)); es.append(np.nanmean(wes)); rt.append(np.nanmean(wrt)); et.append(np.nanmean(wet))
        out[pn] = dict(raw=(np.nanmean(rs) if rs else np.nan, np.nanstd(rs) if rs else np.nan),
                       ema=(np.nanmean(es) if es else np.nan), turn=np.nanmean(rt) if rt else np.nan,
                       turn_ema=np.nanmean(et) if et else np.nan)
    return out


SETS = [('no-TC (dsr)', NB25_DIR, 'dsr', False, NB25_SEEDS, '#ff7f0e'),
        ('dsr+TC', NB26_DIR, 'dsr', True, SEEDS, '#9467bd'),
        ('net_log+TC', MDIR, 'net_log', True, SEEDS, '#2ca02c')]
fam = {}
for name, mdir, rwd, tc, seeds, _c in SETS:
    print(f"rolling {name} ...", flush=True)
    fam[name] = _family_stats(mdir, rwd, tc, seeds, CMP_PAIRS)

# per-pair z-rule ARRAY (each entry threshold, eval mean over windows) + formation-tuned entry
# (chosen on 2016-2019 -> ex-ante, no look-ahead), all net of cost
zarr = {}; ztuned = {}
for pn in CMP_PAIRS:
    sp = specs[pn]
    zarr[pn] = {e: float(np.nanmean([zrule_net(sp, *win(sp, st), entry=e) for st in EVAL_STARTS])) for e in ZRULE_ENTRIES}
    is_sh = {e: zrule_net(sp, CAL_START, CAL_END, entry=e) for e in ZRULE_ENTRIES}     # in-sample (formation) tuning
    estar = max(ZRULE_ENTRIES, key=lambda e: is_sh[e] if np.isfinite(is_sh[e]) else -9)
    ztuned[pn] = (estar, float(np.nanmean([zrule_net(sp, *win(sp, st), entry=estar) for st in EVAL_STARTS])))

# combined per-pair table: full z-rule array | formation-tuned z-rule | principled agents (net Sharpe)
AG = {'net_log+TC': 'net_log+TC', 'dsr+TC': 'dsr+TC', 'no-TC': 'no-TC (dsr)'}
rows = {}
for pn in CMP_PAIRS:
    d = {f'z>{e:g}': zarr[pn][e] for e in ZRULE_ENTRIES}
    d['z-tuned'] = ztuned[pn][1]
    for short, full in AG.items():
        d[short] = fam[full][pn]['raw'][0]
    best = max(d, key=lambda k: d[k] if np.isfinite(d[k]) else -9)
    rows[pn] = {**{k: ('.' if not np.isfinite(v) else f'{v:+.2f}') for k, v in d.items()},
                'e*(IS)': f'{ztuned[pn][0]:g}', 'BEST': best}
TBL = pd.DataFrame(rows).T
print(f"\nPer-pair net-of-cost Sharpe (TC={TC_BPS}bps): z-rule ARRAY (entry |z|>e) | formation-tuned | principled agents\n")
print(TBL.to_string()); TBL.to_csv(MDIR / 'per_pair_zrule_array_vs_agent.csv')

print("\nper-pair winner counts:"); print(TBL['BEST'].value_counts().to_string())
print("\nmean over shown pairs:")
for short, full in AG.items():
    print(f"  agent {short:<12} {np.nanmean([fam[full][p]['raw'][0] for p in CMP_PAIRS]):+.2f}"
          f"   (turnover {np.nanmean([fam[full][p]['turn'] for p in CMP_PAIRS]):.3f}, +EMA {np.nanmean([fam[full][p]['turn_ema'] for p in CMP_PAIRS]):.3f})")
print(f"  z-rule best-per-pair (hindsight, upper bound) {np.nanmean([max(zarr[p].values()) for p in CMP_PAIRS]):+.2f}"
      f"   z-rule formation-tuned {np.nanmean([ztuned[p][1] for p in CMP_PAIRS]):+.2f}")

fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
xp = np.arange(len(CMP_PAIRS))
zlo = [min(zarr[p].values()) for p in CMP_PAIRS]; zhi = [max(zarr[p].values()) for p in CMP_PAIRS]
ax[0].fill_between(xp, zlo, zhi, color='#1f77b4', alpha=0.15, label='z-rule array (min-max over entries)')
ax[0].plot(xp, [ztuned[p][1] for p in CMP_PAIRS], 'D', color='#1f77b4', ms=6, label='z-rule formation-tuned')
for nm, c in [('net_log+TC', '#2ca02c'), ('dsr+TC', '#9467bd')]:
    ax[0].errorbar(xp, [fam[AG[nm]][p]['raw'][0] for p in CMP_PAIRS], yerr=[fam[AG[nm]][p]['raw'][1] for p in CMP_PAIRS],
                   fmt='o', color=c, capsize=2, label=nm)
ax[0].set_xticks(xp); ax[0].set_xticklabels(CMP_PAIRS, rotation=30, ha='right', fontsize=8); ax[0].axhline(0, color='grey', lw=0.5)
ax[0].set_ylabel('net Sharpe'); ax[0].set_title('Principled agent vs z-rule array, per pair'); ax[0].legend(fontsize=7)

bw = 0.26
for i, (name, _m, _r, _tc, _s, c) in enumerate(SETS):
    ax[1].bar(xp + (i - 1) * bw, [fam[name][p]['turn'] for p in CMP_PAIRS], bw, color=c, label=name)
ax[1].set_xticks(xp); ax[1].set_xticklabels(CMP_PAIRS, rotation=30, ha='right', fontsize=8)
ax[1].set_ylabel('turnover (L1/step)'); ax[1].set_title('Principled turnover by family (lower=better)'); ax[1].legend(fontsize=8)
fig.suptitle(f'Agent vs z-rule array & tuned benchmark  --  net-of-cost, principled, TC={TC_BPS}bps', fontsize=11)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Regime-oracle constraint switch (net of cost)

Picks between the general and principled agent per cell, on the **net-of-cost** beta-adjusted alpha.
**oracle** = `max(general, principled)` with hindsight -- an upper bound, not a deployable strategy.
**regime switch** = a realizable 1-bit signal: principled when realized (net) arbitrage > 0, else general.
The gap between them is the headroom in regime-awareness and how little a simple signal captures.
± = std over seeds."""))

cells.append(code(r"""_g = RS[RS.cname == 'general_partial'].set_index(['pair', 'window', 'seed'])[['alpha', 'raw']]
_p = RS[RS.cname == 'principled_partial'].set_index(['pair', 'window', 'seed'])[['alpha', 'raw']]
M = _g.add_suffix('_g').join(_p.add_suffix('_p')).reset_index()
M['arb'] = [ARB[r.pair].get(r.window, np.nan) for r in M.itertuples()]
M = M.dropna(subset=['alpha_g', 'alpha_p', 'arb'])
M['oracle'] = M[['alpha_g', 'alpha_p']].max(axis=1)                  # hindsight upper bound
M['switch'] = np.where(M['arb'] > 0, M['alpha_p'], M['alpha_g'])     # 1-bit regime signal


def _b(col):                              # mean +/- std across seeds
    per = M.groupby('seed')[col].mean()
    return per.mean(), (per.std(ddof=1) if per.size > 1 else 0.0)


STRAT = {'always general': 'alpha_g', 'always principled': 'alpha_p',
         'regime switch (arb>0->principled)': 'switch', 'oracle (max/cell, look-ahead)': 'oracle'}
ot = {}
for name, col in STRAT.items():
    m, s = _b(col)
    ot[name] = {'alpha-Sharpe (±seed)': f'{m:+.2f} ± {s:.2f}', '% cells > 0': f'{100 * (M[col] > 0).mean():.0f}%',
                'median': f'{M[col].median():+.2f}'}
OT = pd.DataFrame(ot).T
print("Constraint choice (NET-of-cost alpha-Sharpe; ± = std over seeds):\n")
print(OT.to_string())
print(f"\noracle uplift over best individual (principled): {_b('oracle')[0] - _b('alpha_p')[0]:+.2f}")
print(f"realizable 1-bit switch uplift over principled:  {_b('switch')[0] - _b('alpha_p')[0]:+.2f}")
print("NOTE: oracle = max(general, principled) per cell WITH HINDSIGHT -> upper bound, not a strategy;")
print("      switch picks the constraint from the realized-arbitrage sign (1-bit regime signal).")
OT.to_csv(MDIR / 'oracle_switch_net.csv')

fig, ax = plt.subplots(figsize=(7.5, 3.8))
names = list(STRAT); bs = [_b(STRAT[n]) for n in names]
ax.bar(range(len(names)), [b[0] for b in bs], yerr=[b[1] for b in bs], capsize=4,
       color=['#1f77b4', '#ff7f0e', '#2ca02c', '#bbbbbb'])
ax.set_xticks(range(len(names))); ax.set_xticklabels(['general', 'principled', 'regime\nswitch', 'oracle'], fontsize=9)
ax.axhline(0, color='grey', lw=0.6); ax.set_ylabel('mean NET alpha-Sharpe (±seed)')
ax.set_title('Constraint choice: individual vs regime-switch vs oracle (net of cost, 2020-2023)')
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Interpretability - what did the cost-aware (`net_log`) agent learn? (allocation vs the z-rule)

The same allocation analysis as nb25, now on the **net_log+TC** principled agent. Roll it and record its
market-neutral spread position vs the observed z-score, pooled over windows, against the textbook z-rule.
The question vs nb25's `dsr` agent (constant-magnitude / always-on / no sizing-up): does the return-scale,
cost-aware reward produce a **less jittery, more conviction-sized** policy -- i.e. does the mean |position|
now rise from the |z|<0.5 band to the |z|>2 band? Reuses saved agents; call `analyze_allocation(pair)`."""))

cells.append(code(r"""def agent_trace(pn, cname, st, seed=0, max_steps=400):
    spec = specs[pn]; tr = CONSTRAINTS[cname]; fac = eval_factory(spec, tr, *win(spec, st))
    ag = _Loaded(stem_of(pn, cname, seed), fac)
    env = fac(); obs, _ = env.reset(seed=0); Z = []; W = []
    for _ in range(max_steps):
        z = float(obs[0]); a, _ = ag.predict(obs)
        obs, r, term, trunc, info = env.step(a)
        Z.append(z); W.append(float(np.asarray(info['final_position'], float)[0]))
        if term or trunc:
            break
    return np.array(Z), np.array(W)


def zrule_pos(Z, entry=Z_ENTRY, ex=Z_EXIT):
    pos = 0.0; out = []
    for z in Z:
        if pos == 0.0:
            pos = 1.0 if z < -entry else (-1.0 if z > entry else 0.0)
        elif abs(z) < ex:
            pos = 0.0
        out.append(pos)
    return np.array(out)


def analyze_allocation(pn, cname='principled_partial', seed=0):
    Za = [agent_trace(pn, cname, st, seed) for st in EVAL_STARTS]
    Z = np.concatenate([z for z, w in Za]); W = np.concatenate([w for z, w in Za])
    R = np.concatenate([zrule_pos(z) for z, w in Za])
    intr = np.abs(R) > 0; lo = np.abs(Z) < 0.5; hi = np.abs(Z) > 2
    print(f"=== {pn} | {cname} | net_log+TC | {len(Z)} steps over {len(EVAL_STARTS)} windows ===")
    print(f"  corr(agent position, z) = {np.corrcoef(W, Z)[0, 1]:+.2f}   (negative => mean-reversion)")
    print(f"  corr(agent position, z-rule position) = {np.corrcoef(W, R)[0, 1]:+.2f}")
    print(f"  agrees with z-rule sign when rule trades: {100 * np.mean(np.sign(W[intr]) == np.sign(R[intr])):.0f}%"
          f"  (rule trades {100 * intr.mean():.0f}% of steps; agent positioned {100 * np.mean(np.abs(W) > 0.02):.0f}%)")
    d_lo = np.nanmean(np.abs(W[lo])); d_hi = np.nanmean(np.abs(W[hi]))
    print(f"  mean |position|: |z|<0.5 {d_lo:.3f}  vs  |z|>2 {d_hi:.3f}"
          f"  -> {'sizes with |z| (conviction)' if d_hi - d_lo > 0.04 else '~constant (no sizing-up)'}")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    ax[0].scatter(Z, W, s=7, alpha=0.22, c='#2ca02c')
    bins = np.linspace(-3, 3, 13); idx = np.digitize(Z, bins)
    bc = [(bins[i] + bins[i + 1]) / 2 for i in range(len(bins) - 1)]
    bm = [np.nanmean(W[idx == i + 1]) if (idx == i + 1).sum() > 3 else np.nan for i in range(len(bins) - 1)]
    ax[0].plot(bc, bm, '-o', color='k', lw=2, label='agent mean response')
    for thr in (-2, 2):
        ax[0].axvline(thr, color='red', ls='--', lw=1)
    for thr in (-0.5, 0.5):
        ax[0].axvline(thr, color='green', ls=':', lw=1)
    ax[0].axhline(0, color='grey', lw=0.5); ax[0].set_xlabel('z-score (obs)')
    ax[0].set_ylabel('agent spread position (leg-A weight)')
    ax[0].set_title(f'{pn}: learned response vs z  (red=±2 entry, green=±0.5 exit)'); ax[0].legend(fontsize=8)

    bw = max(EVAL_STARTS, key=lambda s: ARB[pn].get(s[:7], -9) if np.isfinite(ARB[pn].get(s[:7], np.nan)) else -9)
    z, w = agent_trace(pn, cname, bw, seed); zr = zrule_pos(z); wn = w / (np.nanmax(np.abs(w)) + 1e-9)
    ax[1].plot(z, color='grey', lw=1, label='z'); ax[1].plot(wn, color='#2ca02c', lw=1.5, label='agent pos (norm)')
    ax[1].plot(zr, color='#1f77b4', lw=1, ls='--', label='z-rule pos'); ax[1].axhline(0, color='grey', lw=0.4)
    ax[1].set_title(f'{pn} {bw[:7]} (arb={ARB[pn].get(bw[:7], float("nan")):+.2f}) trajectory')
    ax[1].set_xlabel('step'); ax[1].legend(fontsize=8)
    fig.tight_layout(); plt.show()


for _pn in ['PG/CL', 'V/MA', 'JPM/BAC']:
    analyze_allocation(_pn)"""))

write_nb(Path(__file__).resolve().parent / "27_transaction_costs_log.ipynb", cells)
print("wrote 27_transaction_costs_log.ipynb")
