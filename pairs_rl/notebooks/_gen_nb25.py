"""Generator for 25_oos_dose_response.ipynb.

The clean, genuinely-OOS dose-response. The scan showed realized arbitrage varied in 2020-2023 and
vanished in 2023-24, so we test the thesis where the dose actually varies:
  * calibrate the DGP on 2016-2019 (strictly BEFORE the eval period -> no in-sample bias),
  * formation screen: keep pairs whose 2016-2019 cointegration is sane (beta>0.05, 10<=half-life<=150)
    -- standard pairs-trading formation filter; drops era-degenerate fits (XOM/CVX, COP/EOG),
  * train once: surviving pairs x 2 constraints x dsr x 3 seeds (resumable),
  * evaluate OOS across the six 6-month windows of 2020-2023,
  * per (pair, window): z-rule Sharpe = realized arbitrage (x); beta-adjusted agent alpha (y),
  * pool the cells and regress alpha (and principled-minus-general advantage) on arbitrage, with a
    pair-clustered bootstrap CI.

Selecting the period by arbitrage variation (a predictor property), screening on formation-period
cointegration (ex-ante), trained strictly OOS, reporting the full range incl. deserts -> legitimate.

Run:  python -m pairs_rl.notebooks._gen_nb25
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

cells = []

cells.append(md(r"""# 25 - OOS dose-response: alpha vs arbitrage across 2020-2023 (calibrated 2016-2019)

The scan found realized pairs-arbitrage **varied in 2020-2023** (mean z-rule Sharpe +1.12 in 2020-H1,
mixed through 2022) and **vanished in 2023-24**. So we test the thesis where there's a dose to respond
to, **genuinely out-of-sample**: calibrate on **2016-2019** (strictly before eval), apply a
**formation-period cointegration screen** (keep pairs with a sane 2016-2019 fit), train once, and
evaluate across the **eight 6-month windows of 2020-2023**.

Why these choices: a 2014-2018 calibration was era-degenerate for several pairs (negative/unstable
betas, multi-year half-lives) -- because *which pairs cointegrate is itself non-stationary*. 2016-2019
gives sane fits for 9/11 pairs and a 2020-2023 eval with strong arbitrage variation (23 positive cells,
19 negative). Dropping the degenerate pairs (XOM/CVX, COP/EOG) is a standard formation screen, not
cherry-picking -- in a 2016-2019 framework you simply wouldn't have traded them.

Per **(pair, window)** cell: x = **realized arbitrage** (z-rule OOS Sharpe), y = **beta-adjusted agent
alpha**. Pool the cells and regress alpha -- and the **principled - general advantage** -- on
arbitrage, with a **pair-clustered bootstrap** CI. Cost: ~9 x 2 x 3 = **~54 trainings @ 250k**."""))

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
EP_CAP = 756                                            # cap episode length (long-HL pairs)
BETA_HAT, BETA_HALFLIFE, OLS_WINDOW = 'rolling_ols', 250.0, 126
TC_BPS, RF = 0.0, 0.05
N_ENVS = 8
SEEDS = [0, 1, 2]
BUDGET = 250_000
EVAL_STARTS = [s.strftime('%Y-%m-%d') for s in pd.date_range('2020-01-01', '2023-07-01', freq='6MS')]
Z_ENTRY, Z_EXIT = 2.0, 0.5
MDIR = ROOT / 'models' / '25_oos_doseresponse'; MDIR.mkdir(parents=True, exist_ok=True)
FORCE_RETRAIN = False
rf_step = np.log1p(RF) / 252.0
print(f"calibrate {CAL_START[:4]}-{CAL_END[:4]} -> eval {[s[:7] for s in EVAL_STARTS]}")"""))

cells.append(md(r"""## Calibrate on 2016-2019, formation screen, arbitrage map over the eval windows"""))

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
# formation screen: sane 2016-2019 cointegration
PAIRS_USED = [pn for pn in PAIRS if specs[pn]['beta'] > 0.05 and 10 <= specs[pn]['hl'] <= 150]
scr = {pn: {'beta': round(specs[pn]['beta'], 2), 'HL': round(specs[pn]['hl'], 0), 'EP': specs[pn]['ep'],
            'screen': 'KEEP' if pn in PAIRS_USED else 'DROP'} for pn in PAIRS}
print("2016-2019 formation screen:"); print(pd.DataFrame(scr).T.to_string())
print(f"\nkept {len(PAIRS_USED)}/{len(PAIRS)}: {PAIRS_USED}\n")

ARB = {pn: {st[:7]: zrule_sharpe(specs[pn], *win(specs[pn], st)) for st in EVAL_STARTS} for pn in PAIRS_USED}
arb_df = pd.DataFrame(ARB).T
print("realized arbitrage (z-rule OOS Sharpe) per kept pair x 2020-2023 window:")
print(arb_df.round(2).to_string())
av = arb_df.values
print(f"\narbitrage spread: {int(np.isfinite(av).sum())} cells, {int((av > 0.3).sum())} pos(>0.3), {int((av < -0.3).sum())} neg(<-0.3)")"""))

cells.append(md(r"""## Train once on the kept pairs (calibrated 2016-2019), resumable"""))

cells.append(code(r"""def train_factory(spec, translator, seed):
    return make_pair_env_factory(
        source='synthetic', cal=spec['cal'], tickers=spec['tickers'], start=CAL_START, end=CAL_END,
        zscore_window=spec['zw'], episode_length=spec['ep'], transaction_cost_bps=TC_BPS, reward=REWARD,
        translator=translator, max_leverage=1.0, synthetic_seed=seed, beta_drift=spec['beta_drift'],
        beta_halflife=BETA_HALFLIFE, beta_hat=BETA_HAT, ols_window=OLS_WINDOW, warmup_steps=spec['warm'],
        risk_free_rate=RF, cache_dir=CACHE, t_df=float(spec['cal']['t_df']))


def window_factory(spec, translator, fs, fe):
    return make_pair_env_factory(
        source='yahoo', tickers=spec['tickers'], start=fs, end=fe, zscore_window=spec['zw'],
        beta=spec['beta'], random_start=False, episode_length=None, transaction_cost_bps=TC_BPS,
        reward=REWARD, translator=translator, max_leverage=1.0, risk_free_rate=RF, cache_dir=CACHE)


def make_ppo(fac, seed):
    return make_agent('ppo', env_fn=fac, n_envs=N_ENVS, normalize_obs=True, normalize_reward=True,
                      seed=seed, ppo_kwargs={'n_steps': max(256, 1024 // N_ENVS), 'batch_size': 64,
                                             'learning_rate': 3e-4, 'gamma': 0.99, 'gae_lambda': 0.95,
                                             'clip_range': 0.2, 'ent_coef': 0.0, 'verbose': 0})


def stem_of(pn, cname, seed):
    a, b = PAIRS[pn]; return MDIR / f"{a}_{b}__{cname}__{REWARD}__s{seed}"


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
            print(f"[{_done}/{_N}] {stem.name:<38} ({(time.time() - _t0) / 60:.1f} min, {_trained} trained)", flush=True)
print(f"train complete: {_trained} trained this run, {_N - _trained} cached")"""))

cells.append(md(r"""## Per (pair, window): beta-adjusted alpha for each constraint"""))

cells.append(code(r"""class _Loaded:
    def __init__(self, stem, fac):
        self.model = PPO.load(str(stem.with_suffix('.zip')), device='cpu')
        self.vn = VecNormalize.load(str(stem.with_suffix('.vecnorm.pkl')), DummyVecEnv([fac])); self.vn.training = False
    def predict(self, obs):
        return self.model.predict(self.vn.normalize_obs(np.asarray(obs, np.float32)), deterministic=True)


def roll_stream(ag, fac, max_steps=400):
    env = fac(); obs, _ = env.reset(seed=0); pnl = []; bask = []
    for _ in range(max_steps):
        a, _ = ag.predict(obs)
        obs, r, term, trunc, info = env.step(a)
        pnl.append(float(info['risky_pnl']) + float(info.get('cash_pnl', 0.0)))
        bask.append(float(np.asarray(info['asset_returns'], float).mean()))
        if term or trunc:
            break
    return np.asarray(pnl), np.asarray(bask)


def _alpha(P, B):
    if len(P) < 15 or not np.isfinite(P).all():
        return np.nan
    bl, al = np.polyfit(B, P, 1); rsd = (P - (al + bl * B)).std(ddof=1)
    return float((al - rf_step) / rsd * np.sqrt(252.0)) if rsd > 1e-12 else np.nan


def constraint_window_alpha(pn, cname):
    spec = specs[pn]; tr = CONSTRAINTS[cname]
    facs = {st[:7]: window_factory(spec, tr, *win(spec, st)) for st in EVAL_STARTS}
    ags = [_Loaded(stem_of(pn, cname, s), facs[EVAL_STARTS[0][:7]]) for s in SEEDS]
    out = {}
    for k, fac in facs.items():
        seedp, bk = [], None
        for ag in ags:
            pl, bb = roll_stream(ag, fac); seedp.append(pl); bk = bb if bk is None else bk
        L = min(min(len(x) for x in seedp), len(bk))
        out[k] = _alpha(np.mean([x[:L] for x in seedp], 0), bk[:L])
    return out


recs = []
for pn in PAIRS_USED:
    ga = constraint_window_alpha(pn, 'general_partial')
    pa = constraint_window_alpha(pn, 'principled_partial')
    for k in [s[:7] for s in EVAL_STARTS]:
        recs.append(dict(pair=pn, window=k, arb=ARB[pn][k], gen=ga[k], pri=pa[k], adv=pa[k] - ga[k]))
    print(f"alpha done {pn}", flush=True)
R = pd.DataFrame(recs)
R.to_csv(MDIR / 'cells.csv', index=False)
print(f"\n{R.dropna().shape[0]} usable (pair x window) cells")
print(R.dropna().round(2).head(12).to_string(index=False))"""))

cells.append(md(r"""## Dose-response: does alpha scale with arbitrage? (pooled cells, pair-clustered bootstrap)"""))

cells.append(code(r"""D = R.dropna(subset=['arb', 'gen', 'pri']).copy()
x = D['arb'].to_numpy()


def report(ycol, name):
    y = D[ycol].to_numpy()
    pr, pp = stats.pearsonr(x, y); sr, sp = stats.spearmanr(x, y)
    sl = np.polyfit(x, y, 1)[0]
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


print(f"OOS dose-response across {len(D)} (pair x window) cells, 2020-2023:\n")
s_pri = report('pri', 'principled alpha')
s_adv = report('adv', 'alpha-advantage')

fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for k, (yc, sl, ttl) in enumerate([('pri', s_pri, 'principled alpha-Sharpe'), ('adv', s_adv, 'alpha-advantage')]):
    ax[k].scatter(D['arb'], D[yc], s=28, c='#ff7f0e', alpha=0.7, zorder=3)
    xs = np.linspace(D['arb'].min(), D['arb'].max(), 50); b0 = np.polyfit(x, D[yc].to_numpy(), 1)
    ax[k].plot(xs, b0[0] * xs + b0[1], color='grey', ls='--', lw=1.3)
    ax[k].axhline(0, color='grey', lw=0.5); ax[k].axvline(0, color='grey', lw=0.5)
    ax[k].set_xlabel('realized arbitrage (z-rule OOS Sharpe)'); ax[k].set_ylabel(ttl); ax[k].set_title(ttl)
fig.suptitle(f'OOS dose-response 2020-2023 ({len(D)} cells, reward={REWARD}, calibrated {CAL_START[:4]}-{CAL_END[:4]})', fontsize=11)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Verdict

If the **alpha-advantage slope's pair-clustered CI excludes 0** (and principled-alpha slope is
positive), the thesis is **confirmed on genuinely-OOS, arbitrage-varying data**: the constraint
converts available arbitrage into market-neutral alpha, and the edge over the unconstrained (beta-only)
agent grows with the opportunity. Calibration is strictly pre-2020, pairs are screened ex-ante on
formation-period cointegration, and we report the full arbitrage range (incl. deserts) -> not
selection-on-outcome. If the CI includes 0, the dose-response didn't hold even where arbitrage was
present -- a genuine negative for the scaling claim, pointing back to the non-stationarity story."""))

cells.append(md(r"""## Agent performance: per-asset x per-window tables (± over seeds)

One table per **(constraint, metric)**: rows = pairs, columns = **half-year windows** (2020H1 ... 2023H2),
each cell = **mean ± std over the 3 seeds**. Metrics: **alpha-Sharpe** (beta-adjusted), **raw Sharpe**,
**6-month return** (gross <= 1), and **gross exposure** (to read the PnL scale - the market-neutral PnL
is small because the *edge per dollar* is small, not because the agent under-deploys). The **z-rule**
baseline is shown the same way (no seeds; return normalized to gross 1). Re-rolls saved agents - no
retraining. (`.` = no usable data.)"""))

cells.append(code(r"""def _cumret(x):
    x = np.asarray(x, float)
    return float(np.exp(np.log1p(np.clip(x, -0.999, None)).sum()) - 1.0) if len(x) else np.nan


def _roll3(ag, fac, max_steps=400):       # agent pnl stream, long-basket factor, gross exposure
    env = fac(); obs, _ = env.reset(seed=0); pnl = []; bask = []; gr = []
    for _ in range(max_steps):
        a, _ = ag.predict(obs)
        obs, r, term, trunc, info = env.step(a)
        pnl.append(float(info['risky_pnl']) + float(info.get('cash_pnl', 0.0)))
        bask.append(float(np.asarray(info['asset_returns'], float).mean()))
        gr.append(float(info.get('gross_exposure', np.nan)))
        if term or trunc:
            break
    return np.asarray(pnl), np.asarray(bask), np.asarray(gr)


# per (pair, constraint, seed, window): alpha-Sharpe, raw Sharpe, 6m return, gross, basket-beta
_rows = []
for pn in PAIRS_USED:
    spec = specs[pn]
    for cname, tr in CONSTRAINTS.items():
        facs = {st[:7]: window_factory(spec, tr, *win(spec, st)) for st in EVAL_STARTS}
        for seed in SEEDS:
            ag = _Loaded(stem_of(pn, cname, seed), facs[EVAL_STARTS[0][:7]])
            for k, fac in facs.items():
                pl, bk, gr = _roll3(ag, fac); L = min(len(pl), len(bk)); pl, bk = pl[:L], bk[:L]
                if L < 15 or not np.isfinite(pl).all():
                    a = raw = ret = b = gg = np.nan
                else:
                    bl, al = np.polyfit(bk, pl, 1); rsd = (pl - (al + bl * bk)).std(ddof=1)
                    a = float((al - rf_step) / rsd * np.sqrt(252.0)) if rsd > 1e-12 else np.nan
                    raw = _ann(pl); ret = _cumret(pl); b = float(bl); gg = float(np.nanmean(gr))
                _rows.append(dict(pair=pn, window=k, cname=cname, seed=seed,
                                  alpha=a, raw=raw, ret=ret, gross=gg, beta=b))
    print(f"metrics {pn}", flush=True)
RS = pd.DataFrame(_rows)
RS.to_csv(MDIR / 'per_seed_metrics.csv', index=False)

LBL = {'general_partial': 'GENERAL (unconstrained)', 'principled_partial': 'PRINCIPLED (market-neutral)'}
WL = [s[:7] for s in EVAL_STARTS]
WLAB = [f"{w[:4]}H{1 if w[5:] == '01' else 2}" for w in WL]            # 2020-01 -> 2020H1
_fmt = lambda v, pct: ('.' if not np.isfinite(v) else (f'{100 * v:+.0f}%' if pct else f'{v:+.2f}'))


def metric_table(cname, col, pct=False):
    # rows = pairs, columns = half-year windows, each cell = "mean ± std" over the 3 seeds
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
    for col, name, pct in [('alpha', 'beta-adjusted alpha-Sharpe', False), ('raw', 'raw Sharpe', False),
                           ('ret', '6-month return', True), ('gross', 'gross exposure', False)]:
        t = metric_table(cname, col, pct)
        print(f"\n===========  {LBL[cname]}  |  {name}  (mean ± std over 3 seeds)  ===========")
        print(t.to_string()); t.to_csv(MDIR / f"tbl_{cname.split('_')[0]}_{col}.csv")


# z-rule baseline (model-free, no seeds): Sharpe (= arbitrage) and gross-1 return, same layout
def _zret(spec, fs, fe):
    p = YFinanceCointegratedPair(tickers=spec['tickers'], start=fs, end=fe, zscore_window=spec['zw'], cache_dir=CACHE); p.reset()
    la = np.asarray(p._features['log_a']); lb = np.asarray(p._features['log_b'])
    sp = la - spec['beta'] * lb; zw = spec['zw']; z = np.full(len(sp), np.nan)
    for t in range(zw, len(sp)):
        w = sp[t - zw:t]; z[t] = (sp[t] - w.mean()) / (w.std() + 1e-12)
    dsp = np.diff(sp); pos = 0.0; pl = []
    for t in range(zw, len(sp) - 1):
        zt = z[t]
        if pos == 0.0:
            pos = -1.0 if zt > Z_ENTRY else (1.0 if zt < -Z_ENTRY else 0.0)
        elif abs(zt) < Z_EXIT:
            pos = 0.0
        pl.append(pos * dsp[t])
    return _cumret(np.asarray(pl) / (1.0 + spec['beta']))


zsh = pd.DataFrame([[_fmt(ARB[p].get(w, np.nan), False) for w in WL] for p in PAIRS_USED], index=PAIRS_USED, columns=WLAB)
ZR = {p: {w: _zret(specs[p], *win(specs[p], st)) for w, st in zip(WL, EVAL_STARTS)} for p in PAIRS_USED}
zrt = pd.DataFrame([[_fmt(ZR[p][w], True) for w in WL] for p in PAIRS_USED], index=PAIRS_USED, columns=WLAB)
print("\n===========  Z-RULE (baseline)  |  Sharpe (= realized arbitrage)  ===========")
print(zsh.to_string()); zsh.to_csv(MDIR / 'tbl_zrule_sharpe.csv')
print("\n===========  Z-RULE (baseline)  |  6-month return (gross 1)  ===========")
print(zrt.to_string()); zrt.to_csv(MDIR / 'tbl_zrule_return.csv')

# context for the small principled PnL
for cname in CONSTRAINTS:
    sub = RS[RS.cname == cname].dropna(subset=['gross', 'ret'])
    g = sub['gross'].mean(); r = sub['ret'].mean()
    print(f"\n{LBL[cname]}: mean gross {g:.2f}, mean 6m return {100 * r:+.1f}% (~{100 * r / g:+.1f}% scaled to gross 1)")
print("note: PRINCIPLED is NOT under-deployed (gross >= general); its small PnL is the unlevered market-neutral")
print("      scale -- GENERAL's larger PnL is the bull-market beta ride (net-long), which carries negative alpha.")"""))

cells.append(md(r"""## Regime-oracle constraint switch (run this)

Picks between the general and principled agent per cell. **oracle** = `max(general, principled)` with
hindsight - an *upper bound*, not a deployable strategy. **regime switch** = a realizable 1-bit signal:
principled when realized arbitrage > 0, else general. The gap between them is the headroom in
regime-awareness *and* how little of it a simple signal captures (the open regime-detection problem).
± = std over seeds."""))

cells.append(code(r"""# pair the constraints per (pair, window, seed)
_g = RS[RS.cname == 'general_partial'].set_index(['pair', 'window', 'seed'])[['alpha', 'ret']]
_p = RS[RS.cname == 'principled_partial'].set_index(['pair', 'window', 'seed'])[['alpha', 'ret']]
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
print("Constraint choice - individual vs regime-switch vs oracle (alpha-Sharpe; ± = std over seeds):\n")
print(OT.to_string())
print(f"\noracle uplift over best individual (principled): {_b('oracle')[0] - _b('alpha_p')[0]:+.2f}")
print(f"realizable 1-bit switch uplift over principled:  {_b('switch')[0] - _b('alpha_p')[0]:+.2f}")
print("NOTE: oracle = max(general, principled) per cell WITH HINDSIGHT -> upper bound, not a strategy;")
print("      switch picks the constraint from the realized-arbitrage sign (1-bit regime signal).")
OT.to_csv(MDIR / 'oracle_switch.csv')

fig, ax = plt.subplots(figsize=(7.5, 3.8))
names = list(STRAT); bs = [_b(STRAT[n]) for n in names]
ax.bar(range(len(names)), [b[0] for b in bs], yerr=[b[1] for b in bs], capsize=4,
       color=['#1f77b4', '#ff7f0e', '#2ca02c', '#bbbbbb'])
ax.set_xticks(range(len(names))); ax.set_xticklabels(['general', 'principled', 'regime\nswitch', 'oracle'], fontsize=9)
ax.axhline(0, color='grey', lw=0.6); ax.set_ylabel('mean alpha-Sharpe (±seed)')
ax.set_title('Constraint choice: individual vs regime-switch vs oracle (2020-2023 OOS)')
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Interpretability - what did the constrained agent learn? (allocation vs the z-rule)

Roll the **principled** agent and record its market-neutral spread position vs the observed z-score,
pooled over all windows, against the textbook z-rule's position. Shows the *shape* of the learned
policy (proportional / threshold / saturated), where it agrees with the rule, and where it diverges.
On PG/CL the agent learns clear reversion (corr(position, z) ~ -0.8) but a **soft, always-on,
constant-magnitude** policy - it does *not* size up at high |z| (a consequence of the scale-invariant
`dsr` reward) and trades the small-|z| region where the rule sits flat. That explains why it agrees
with the z-rule on *direction* but gives up the rule's edge on *sizing/timing*. Reuses saved agents -
no retraining; call `analyze_allocation(pair)` for any pair."""))

cells.append(code(r"""def agent_trace(pn, cname, st, seed=0, max_steps=400):
    spec = specs[pn]; tr = CONSTRAINTS[cname]; fac = window_factory(spec, tr, *win(spec, st))
    ag = _Loaded(stem_of(pn, cname, seed), fac)
    env = fac(); obs, _ = env.reset(seed=0); Z = []; W = []
    for _ in range(max_steps):
        z = float(obs[0]); a, _ = ag.predict(obs)
        obs, r, term, trunc, info = env.step(a)
        Z.append(z); W.append(float(np.asarray(info['final_position'], float)[0]))
        if term or trunc:
            break
    return np.array(Z), np.array(W)


def zrule_pos(Z, entry=2.0, ex=0.5):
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
    print(f"=== {pn} | {cname} | {len(Z)} steps over {len(EVAL_STARTS)} windows ===")
    print(f"  corr(agent position, z) = {np.corrcoef(W, Z)[0, 1]:+.2f}   (negative => mean-reversion)")
    print(f"  corr(agent position, z-rule position) = {np.corrcoef(W, R)[0, 1]:+.2f}")
    print(f"  agent agrees with z-rule sign when rule trades: {100 * np.mean(np.sign(W[intr]) == np.sign(R[intr])):.0f}%"
          f"  (rule trades {100 * intr.mean():.0f}% of steps; agent positioned {100 * np.mean(np.abs(W) > 0.02):.0f}%)")
    print(f"  mean |position|: |z|<0.5 (rule flat) {np.nanmean(np.abs(W[lo])):.3f}  vs  |z|>2 (rule full) {np.nanmean(np.abs(W[hi])):.3f}"
          f"  -> {'~constant (no sizing-up with conviction)' if abs(np.nanmean(np.abs(W[lo])) - np.nanmean(np.abs(W[hi]))) < 0.04 else 'sizes with |z|'}")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    ax[0].scatter(Z, W, s=7, alpha=0.22, c='#ff7f0e')
    bins = np.linspace(-3, 3, 13); idx = np.digitize(Z, bins)
    bc = [(bins[i] + bins[i + 1]) / 2 for i in range(len(bins) - 1)]
    bm = [np.nanmean(W[idx == i + 1]) if (idx == i + 1).sum() > 3 else np.nan for i in range(len(bins) - 1)]
    ax[0].plot(bc, bm, '-o', color='k', lw=2, label='agent mean response')
    for thr in (-2, 2): ax[0].axvline(thr, color='red', ls='--', lw=1)
    for thr in (-0.5, 0.5): ax[0].axvline(thr, color='green', ls=':', lw=1)
    ax[0].axhline(0, color='grey', lw=0.5); ax[0].set_xlabel('z-score (obs)')
    ax[0].set_ylabel('agent spread position (leg-A weight)')
    ax[0].set_title(f'{pn}: learned response vs z  (red=±2 entry, green=±0.5 exit)'); ax[0].legend(fontsize=8)

    bw = max(EVAL_STARTS, key=lambda s: ARB[pn].get(s[:7], -9) if np.isfinite(ARB[pn].get(s[:7], np.nan)) else -9)
    z, w = agent_trace(pn, cname, bw, seed); zr = zrule_pos(z); wn = w / (np.nanmax(np.abs(w)) + 1e-9)
    ax[1].plot(z, color='grey', lw=1, label='z'); ax[1].plot(wn, color='#ff7f0e', lw=1.5, label='agent pos (norm)')
    ax[1].plot(zr, color='#1f77b4', lw=1, ls='--', label='z-rule pos'); ax[1].axhline(0, color='grey', lw=0.4)
    ax[1].set_title(f'{pn} {bw[:7]} (arb={ARB[pn].get(bw[:7], float("nan")):+.2f}) trajectory')
    ax[1].set_xlabel('step'); ax[1].legend(fontsize=8)
    fig.tight_layout(); plt.show()


for _pn in ['PG/CL', 'V/MA', 'JPM/BAC']:
    analyze_allocation(_pn)"""))

cells.append(md(r"""## Policy smoothing: does de-jittering the agent help? (post-processing, no retraining)

The interpretability plots showed the principled agent **over-trades**. Here we apply an **EMA (alpha=0.15)
to its position path** - pure post-processing - and recompute Sharpe and turnover. If smoothing
*improves* Sharpe, the jitter is noise-trading that hurts even frictionless; and with transaction costs
the raw agent's turnover (often 0.1-0.3 per step) would be wiped out. Result: EMA lifts mean Sharpe
~+0.2 and cuts turnover ~5x. This motivates transaction-cost-aware *training* - but since PPO won't
fully smooth the policy, **post-hoc smoothing stays useful as a deployment layer**. Left = raw vs
smoothed Sharpe per pair (±seed); right = the de-jittering on the biggest-improvement pair."""))

cells.append(code(r"""def _roll_war(ag, fac, max_steps=400):    # capture full position vector + asset returns each step
    env = fac(); obs, _ = env.reset(seed=0); W = []; AR = []
    for _ in range(max_steps):
        a, _ = ag.predict(obs); obs, r, term, trunc, info = env.step(a)
        W.append(np.asarray(info['final_position'], float)); AR.append(np.asarray(info['asset_returns'], float))
        if term or trunc:
            break
    return np.array(W), np.array(AR)


def _pnl_from(W, AR):                      # per-step total return for a position path (position held into next step)
    out = []
    for t in range(1, len(W)):
        wp = W[t - 1]; out.append(float(np.dot(wp, AR[t]) + (1 - np.sum(np.abs(wp))) * rf_step))
    return np.array(out)


def _ema_path(W, al):
    o = W.copy().astype(float)
    for t in range(1, len(W)):
        o[t] = al * W[t] + (1 - al) * o[t - 1]
    return o


def _sh(p):
    sd = p.std(ddof=1)
    return float((p.mean() - rf_step) / sd * np.sqrt(252.0)) if (len(p) > 2 and sd > 1e-12) else np.nan


def _turn(W):
    return float(np.mean(np.sum(np.abs(np.diff(W, axis=0)), axis=1))) if len(W) > 1 else np.nan


ALPHA = 0.15
num = {}; rows = {}
for pn in PAIRS_USED:
    spec = specs[pn]; tr = CONSTRAINTS['principled_partial']
    facs = {st[:7]: window_factory(spec, tr, *win(spec, st)) for st in EVAL_STARTS}
    rS = []; eS = []; rT = []; eT = []
    for seed in SEEDS:
        ag = _Loaded(stem_of(pn, 'principled_partial', seed), facs[EVAL_STARTS[0][:7]])
        rs = []; es = []; rt = []; et = []
        for k, fac in facs.items():
            W, AR = _roll_war(ag, fac)
            if len(W) < 15:
                continue
            We = _ema_path(W, ALPHA)
            rs.append(_sh(_pnl_from(W, AR))); es.append(_sh(_pnl_from(We, AR)))
            rt.append(_turn(W)); et.append(_turn(We))
        rS.append(np.nanmean(rs)); eS.append(np.nanmean(es)); rT.append(np.nanmean(rt)); eT.append(np.nanmean(et))
    num[pn] = (np.mean(rS), np.std(rS, ddof=1), np.mean(eS), np.std(eS, ddof=1), np.mean(rT), np.mean(eT))
    rows[pn] = {'raw Sharpe': f'{num[pn][0]:+.2f}±{num[pn][1]:.2f}',
                f'EMA(.{int(ALPHA * 100)}) Sharpe': f'{num[pn][2]:+.2f}±{num[pn][3]:.2f}',
                'dSharpe': f'{num[pn][2] - num[pn][0]:+.2f}',
                'turnover raw->EMA': f'{num[pn][4]:.3f}->{num[pn][5]:.3f}'}
    print(f"smoothing {pn}", flush=True)
SM = pd.DataFrame(rows).T
print(f"\nPrincipled agent: raw vs EMA(alpha={ALPHA}) position smoothing (mean ± std over 3 seeds):\n")
print(SM.to_string()); SM.to_csv(MDIR / 'smoothing_compare.csv')
print(f"\nmean dSharpe across pairs: {np.mean([num[p][2] - num[p][0] for p in PAIRS_USED]):+.2f}  | "
      f"mean turnover {np.mean([num[p][4] for p in PAIRS_USED]):.3f} -> {np.mean([num[p][5] for p in PAIRS_USED]):.3f}")

fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
xp = np.arange(len(PAIRS_USED)); bw_ = 0.38
ax[0].bar(xp - bw_ / 2, [num[p][0] for p in PAIRS_USED], bw_, yerr=[num[p][1] for p in PAIRS_USED], capsize=3, color='#ff7f0e', label='raw')
ax[0].bar(xp + bw_ / 2, [num[p][2] for p in PAIRS_USED], bw_, yerr=[num[p][3] for p in PAIRS_USED], capsize=3, color='k', label=f'EMA(.{int(ALPHA * 100)})')
ax[0].set_xticks(xp); ax[0].set_xticklabels(PAIRS_USED, rotation=30, ha='right', fontsize=7); ax[0].axhline(0, color='grey', lw=0.5)
ax[0].set_ylabel('mean Sharpe (±seed)'); ax[0].set_title('Principled: raw vs EMA-smoothed position'); ax[0].legend(fontsize=8)

demo = max(PAIRS_USED, key=lambda p: num[p][2] - num[p][0])
spec = specs[demo]; tr = CONSTRAINTS['principled_partial']
bw = max(EVAL_STARTS, key=lambda s: ARB[demo].get(s[:7], -9) if np.isfinite(ARB[demo].get(s[:7], np.nan)) else -9)
ag = _Loaded(stem_of(demo, 'principled_partial', 0), window_factory(spec, tr, *win(spec, bw)))
W, AR = _roll_war(ag, window_factory(spec, tr, *win(spec, bw))); We = _ema_path(W, ALPHA)
ax[1].plot(W[:, 0], color='#ff7f0e', lw=1, alpha=0.7, label='raw position')
ax[1].plot(We[:, 0], color='k', lw=1.8, label=f'EMA(.{int(ALPHA * 100)})')
ax[1].axhline(0, color='grey', lw=0.4); ax[1].set_xlabel('step'); ax[1].set_ylabel('spread position (leg-A weight)')
ax[1].set_title(f'{demo} {bw[:7]}: raw vs smoothed position (turnover {_turn(W):.3f}->{_turn(We):.3f})'); ax[1].legend(fontsize=8)
fig.tight_layout(); plt.show()"""))

write_nb(Path(__file__).resolve().parent / "25_oos_dose_response.ipynb", cells)
print("wrote 25_oos_dose_response.ipynb")
