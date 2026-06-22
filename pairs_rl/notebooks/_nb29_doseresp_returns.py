"""Redo the nb29 dose-response scatter in RETURN units (not alpha), excluding PG/CL (degenerate beta).
Per (pair x window) cell, net of 10 bps: x = z-rule window return (realised arbitrage),
y = agent window return. Left = constrained, right = free. Saves figs/nb29_dose_response_returns.pdf.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path('D:/rp/code'); sys.path.insert(0, str(ROOT))
CACHE = ROOT / '.cache' / 'pairs_rl'
from pairs_rl.data import calibrate_pair_dgp, YFinanceCointegratedPair
from pairs_rl.env_factory import make_pair_env_factory
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PAIRS = {'V/MA': ('V', 'MA'), 'XOM/CVX': ('XOM', 'CVX'), 'KO/PEP': ('KO', 'PEP'), 'PSX/MPC': ('PSX', 'MPC'),
         'COP/EOG': ('COP', 'EOG'), 'GS/MS': ('GS', 'MS'), 'HD/LOW': ('HD', 'LOW'), 'JPM/BAC': ('JPM', 'BAC'),
         'LMT/NOC': ('LMT', 'NOC'), 'MCD/YUM': ('MCD', 'YUM'), 'PG/CL': ('PG', 'CL')}
EXCLUDE = {'PG/CL'}                                # degenerate beta (~5.8)
CONSTRAINTS = {'principled_partial': 'hedged_partial', 'general_partial': 'polar_partial'}
CAL_START, CAL_END = '2016-01-01', '2019-12-31'
EVAL_STARTS = [s.strftime('%Y-%m-%d') for s in pd.date_range('2020-01-01', '2023-07-01', freq='6MS')]
Z_ENTRY, Z_EXIT, Z_STOP = 2.0, 0.5, 3.0
OLS_WINDOW, RF, BETA_MAX = 126, 0.05, 10.0
SEEDS = [0, 1, 2, 3]
REWARD, TCTAG, MDIR = 'net_log', '__tc10', ROOT / 'models' / '27_tc_log'
RATE = 0.001                                       # 10 bps
rf_step = np.log1p(RF) / 252.0
FIGDIR = ROOT / 'pairs_rl' / 'notebooks' / 'figs'; FIGDIR.mkdir(parents=True, exist_ok=True)


def setup(tk):
    cal = calibrate_pair_dgp(tickers=tk, start=CAL_START, end=CAL_END, zscore_window=252, cache_dir=CACHE, beta_mode='johansen')
    hl = float(cal['half_life']); zw = int(np.clip(round(4 * hl), 21, 252))
    warm = max(0, OLS_WINDOW - zw); lead = pd.Timedelta(days=int(round((zw + warm) * 365 / 252)) + 14)
    return dict(tickers=tk, beta=float(cal['beta']), hl=hl, zw=zw, lead=lead)


def logs(tk, fs, fe, zw):
    p = YFinanceCointegratedPair(tickers=tk, start=fs, end=fe, zscore_window=zw, cache_dir=CACHE); p.reset()
    return np.asarray(p._features['log_a']), np.asarray(p._features['log_b'])


def win(spec, st):
    ws = pd.Timestamp(st); we = ws + pd.DateOffset(months=6)
    return (ws - spec['lead']).strftime('%Y-%m-%d'), we.strftime('%Y-%m-%d')


def fac(spec, tr, fs, fe):
    return make_pair_env_factory(source='yahoo', tickers=spec['tickers'], start=fs, end=fe, zscore_window=spec['zw'],
                                 beta=spec['beta'], random_start=False, episode_length=None, transaction_cost_bps=0.0,
                                 reward=REWARD, translator=tr, max_leverage=1.0, risk_free_rate=RF, cache_dir=CACHE)


class Lo:
    def __init__(s, stem, f):
        s.m = PPO.load(str(stem.with_suffix('.zip')), device='cpu')
        s.v = VecNormalize.load(str(stem.with_suffix('.vecnorm.pkl')), DummyVecEnv([f])); s.v.training = False
    def predict(s, o):
        return s.m.predict(s.v.normalize_obs(np.asarray(o, np.float32)), deterministic=True)


def roll(ag, f, n=400):
    e = f(); o, _ = e.reset(seed=0); pnl = []; prev = np.zeros(2)
    for _ in range(n):
        a, _ = ag.predict(o); o, r, term, trunc, info = e.step(a)
        pos = np.asarray(info['final_position'], float); g = float(info['risky_pnl']) + float(info.get('cash_pnl', 0.0))
        pnl.append(g - RATE * float(np.sum(np.abs(pos - prev)))); prev = pos
        if term or trunc:
            break
    return np.array(pnl)


def cumret(p):
    p = np.asarray(p, float)
    return float(np.exp(np.log1p(np.clip(p, -0.999, None)).sum()) - 1.0) if len(p) else np.nan


def zrule(spec, fs, fe, stop=Z_STOP):
    la, lb = logs(spec['tickers'], fs, fe, spec['zw']); sp = la - spec['beta'] * lb; zw = spec['zw']
    z = np.full(len(sp), np.nan)
    for t in range(zw, len(sp)):
        w = sp[t - zw:t]; z[t] = (sp[t] - w.mean()) / (w.std() + 1e-12)
    dsp = np.diff(sp); b1 = 1.0 + spec['beta']; pos = 0.0; prev = 0.0; out = []
    for t in range(zw, len(sp) - 1):
        zt = z[t]
        if pos == 0.0:
            pos = -1.0 if zt > Z_ENTRY else (1.0 if zt < -Z_ENTRY else 0.0)
        elif (abs(zt) < Z_EXIT) or (abs(zt) > stop):
            pos = 0.0
        out.append(pos * dsp[t] / b1 + (1.0 - abs(pos)) * rf_step - RATE * abs(pos - prev)); prev = pos
    return np.array(out)


specs = {pn: setup(tk) for pn, tk in PAIRS.items()}
USED = [pn for pn in PAIRS if 0.05 < specs[pn]['beta'] <= BETA_MAX and 10 <= specs[pn]['hl'] <= 150 and pn not in EXCLUDE]
print('pairs used (PG/CL excluded):', USED)

cells = []
for pn in USED:
    sp = specs[pn]; pw = {}; gw = {}
    for cname in CONSTRAINTS:
        store = pw if cname == 'principled_partial' else gw
        for s in SEEDS:
            ag = Lo(MDIR / f"{PAIRS[pn][0]}_{PAIRS[pn][1]}__{cname}__{REWARD}{TCTAG}__s{s}", fac(sp, CONSTRAINTS[cname], *win(sp, EVAL_STARTS[0])))
            for st in EVAL_STARTS:
                pl = roll(ag, fac(sp, CONSTRAINTS[cname], *win(sp, st)))
                if len(pl) >= 15:
                    store.setdefault(st, []).append(pl)
    for st in EVAL_STARTS:
        if st not in pw or st not in gw:
            continue
        Lp = min(map(len, pw[st])); Gp = min(map(len, gw[st]))
        pri = cumret(np.mean([x[:Lp] for x in pw[st]], 0)); gen = cumret(np.mean([x[:Gp] for x in gw[st]], 0))
        arb = cumret(zrule(sp, *win(sp, st)))
        cells.append(dict(pair=pn, pri=pri, gen=gen, arb=arb))
    print(f"  {pn} done", flush=True)

C = pd.DataFrame(cells).dropna(); x = 100 * C['arb'].to_numpy()
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6)); cmap = plt.cm.tab10; pu = list(C['pair'].unique())
for k, (yc, ttl) in enumerate([('pri', 'Constrained agent'), ('gen', 'Free agent')]):
    y = 100 * C[yc].to_numpy()
    for i, p in enumerate(pu):
        s = C[C.pair == p]
        ax[k].scatter(100 * s['arb'], 100 * s[yc], s=28, color=cmap(i % 10), label=p, alpha=0.85)
    sl, ic = np.polyfit(x, y, 1); r, pval = stats.pearsonr(x, y)
    xs = np.linspace(x.min(), x.max(), 50); ax[k].plot(xs, sl * xs + ic, 'k--', lw=1.4)
    ax[k].axhline(0, color='grey', lw=0.5); ax[k].axvline(0, color='grey', lw=0.5)
    ax[k].set_xlabel('Z-rule window return (%), realised arbitrage'); ax[k].set_ylabel(f'{ttl} window return (%)')
    ax[k].set_title(f'{ttl}: slope {sl:+.2f}, $r={r:+.2f}$ ($p={pval:.1e}$)')
    print(f"{ttl:<18} slope {sl:+.3f}  Pearson r {r:+.3f}  p={pval:.3g}  (n={len(C)})")
ax[1].legend(fontsize=7, ncol=2)
fig.suptitle('Dose-response (net of 10 bps, PG/CL excluded): agent return vs z-rule return per (pair x window)', fontsize=12)
fig.tight_layout(); fig.savefig(FIGDIR / 'nb29_dose_response_returns.pdf', bbox_inches='tight')
C.to_csv(FIGDIR / 'nb29_dose_response_returns.csv', index=False)
print(f"saved -> {FIGDIR / 'nb29_dose_response_returns.pdf'}  (n={len(C)} cells)")
