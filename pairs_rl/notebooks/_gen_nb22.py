"""Generator for 22_walkforward_recalibration.ipynb.

Walk-forward / rolling recalibration, scoped. Tests whether recalibrating (sliding the in-sample
window forward) beats the static 2018-2022 calibration, and whether the constraint winner is
regime-dependent. Mirrors nb21's four 6-month validation windows EXACTLY (2023-01, 2023-07,
2024-01, 2024-07) so the two are directly comparable -- the only change is that each fold here
recalibrates the DGP on a rolling 5-year window ending just before that fold's trade start.

Scope (concise, as agreed): V/MA + XOM/CVX (the two pairs that worked), both constraints, one
reward (log), 5 seeds, 250k -> 4 folds x 2 pairs x 2 constraints x 5 seeds = 80 trainings.

Run:  python -m pairs_rl.notebooks._gen_nb22
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

cells = []

cells.append(md(r"""# 22 - Walk-forward: does rolling recalibration beat the frozen 2018-2022 model?

nb21 froze the calibration at 2018-2022 and traded out to 2024; the ladder showed the loss is
**temporal drift** (real-IS +0.36 -> real-OOS -0.13), and part of that is a stale hedge ratio
(beta-drift up to 0.32). This notebook does the **correct trading setup**: at each 6-month fold we
**recalibrate on a rolling 5-year window** ending just before the fold, retrain, and trade the next
6 months — sliding both calibration and trade window forward.

We reuse nb21's **exact four windows** (2023-01, 2023-07, 2024-01, 2024-07) so the recalibrated
results drop straight onto the static ones. Two questions:
1. **Recal vs static** — does fresh calibration lift OOS Sharpe? (Fold 1's cal == nb21's, so it's a
   sanity check; folds 2-4 are the real test.)
2. **Pattern across regimes** — does the constraint winner (general vs principled) flip fold to fold?

**Scope:** V/MA + XOM/CVX, both constraints, reward=`log`, 5 seeds, 250k -> **80 trainings**.
Resumable (skips agents already on disk)."""))

cells.append(code(r"""%load_ext autoreload
%autoreload 2

import sys, time, pickle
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
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PAIRS = {'V/MA': ('V', 'MA'), 'XOM/CVX': ('XOM', 'CVX')}
CONSTRAINTS = {'general_partial': 'polar_partial', 'principled_partial': 'hedged_partial'}
REWARD = 'log'                                 # one reward; matches an nb21 column for static compare
BETA_HAT, BETA_HALFLIFE, OLS_WINDOW = 'rolling_ols', 250.0, 126
TC_BPS, RF = 0.0, 0.05
N_ENVS = 8                                     # drop to 4 if the machine has < 8 cores
SEEDS  = [0, 1, 2, 3, 4]
BUDGET = 250_000
CAL_YEARS = 5                                  # rolling in-sample length (matches nb21's 2018-2022)
FOLD_STARTS = ['2023-01-01', '2023-07-01', '2024-01-01', '2024-07-01']   # trade-window starts
FOLDS = [s[:7] for s in FOLD_STARTS]

MDIR = ROOT / 'models' / '22_walkforward'; MDIR.mkdir(parents=True, exist_ok=True)
STATIC_PKL = ROOT / 'models' / '21_matrix' / 'validation.pkl'   # nb21 frozen-cal results
FORCE_RETRAIN = False
rf_step = np.log1p(RF) / 252.0
_N = len(FOLD_STARTS) * len(PAIRS) * len(CONSTRAINTS) * len(SEEDS)
print(f"walk-forward = {len(FOLD_STARTS)} folds x {len(PAIRS)} pairs x {len(CONSTRAINTS)} constraints "
      f"x {len(SEEDS)} seeds = {_N} trainings @ {BUDGET // 1000}k (reward={REWARD}, {CAL_YEARS}y rolling cal)")"""))

cells.append(md(r"""## Per-fold rolling calibration (5y ending just before each trade window)

Each fold recalibrates on `[trade_start - 5y, trade_start)`. The table shows how half-life / beta /
window-scaling **drift across folds** — that drift is exactly what the static model misses."""))

cells.append(code(r"""def setup_window(tickers, trade_start):
    cs = (pd.Timestamp(trade_start) - pd.DateOffset(years=CAL_YEARS)).strftime('%Y-%m-%d')
    ce = (pd.Timestamp(trade_start) - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    cal = calibrate_pair_dgp(tickers=tickers, start=cs, end=ce, zscore_window=252,
                             cache_dir=CACHE, beta_mode='johansen')
    p = YFinanceCointegratedPair(tickers=tickers, start=cs, end=ce, zscore_window=252,
                                 cache_dir=CACHE); p.reset()
    la = np.asarray(p._features['log_a']); lb = np.asarray(p._features['log_b'])
    bw = min(504, la.size // 2)
    betas = [float(np.polyfit(lb[i:i + bw], la[i:i + bw], 1)[0]) for i in range(0, la.size - bw + 1, 21)]
    beta_drift = float(np.clip(round(np.std(betas) / abs(cal['beta']), 2), 0.05, 0.5))
    hl = float(cal['half_life']); zw = int(np.clip(round(4 * hl), 21, 252))
    ep = int(max(252, round(12 * hl))); warm = max(0, OLS_WINDOW - zw)
    lead = pd.Timedelta(days=int(round((zw + warm) * 365 / 252)) + 14)
    return dict(tickers=tickers, cal=cal, cs=cs, ce=ce, ts=trade_start, beta_drift=beta_drift,
                hl=hl, zw=zw, ep=ep, warm=warm, lead=lead)


specs = {(pn, st[:7]): setup_window(tk, st) for pn, tk in PAIRS.items() for st in FOLD_STARTS}
for pn in PAIRS:
    print(f"\n{pn}:")
    print(pd.DataFrame({f: {'cal': f"{specs[(pn,f)]['cs'][:7]}..{specs[(pn,f)]['ce'][:7]}",
                            'half_life': f"{specs[(pn,f)]['hl']:.1f}d", 'beta': f"{specs[(pn,f)]['cal']['beta']:.3f}",
                            'beta_drift': specs[(pn,f)]['beta_drift'], 'ZW': specs[(pn,f)]['zw'],
                            'EP': specs[(pn,f)]['ep']} for f in FOLDS}).T.to_string())"""))

cells.append(md(r"""## Builders"""))

cells.append(code(r"""def train_factory(spec, translator, seed):
    return make_pair_env_factory(
        source='synthetic', cal=spec['cal'], tickers=spec['tickers'], start=spec['cs'], end=spec['ce'],
        zscore_window=spec['zw'], episode_length=spec['ep'], transaction_cost_bps=TC_BPS,
        reward=REWARD, translator=translator, max_leverage=1.0, synthetic_seed=seed,
        beta_drift=spec['beta_drift'], beta_halflife=BETA_HALFLIFE, beta_hat=BETA_HAT,
        ols_window=OLS_WINDOW, warmup_steps=spec['warm'], risk_free_rate=RF,
        cache_dir=CACHE, t_df=float(spec['cal']['t_df']))


def window_factory(spec, translator, fetch_start, fetch_end):
    return make_pair_env_factory(
        source='yahoo', tickers=spec['tickers'], start=fetch_start, end=fetch_end,
        zscore_window=spec['zw'], beta=float(spec['cal']['beta']), random_start=False,
        episode_length=None, transaction_cost_bps=TC_BPS, reward=REWARD,
        translator=translator, max_leverage=1.0, risk_free_rate=RF, cache_dir=CACHE)


def make_ppo(fac, seed):
    return make_agent('ppo', env_fn=fac, n_envs=N_ENVS, normalize_obs=True, normalize_reward=True,
                      seed=seed, ppo_kwargs={'n_steps': max(256, 1024 // N_ENVS), 'batch_size': 64,
                                             'learning_rate': 3e-4, 'gamma': 0.99,
                                             'gae_lambda': 0.95, 'clip_range': 0.2,
                                             'ent_coef': 0.0, 'verbose': 0})


class _Loaded:  # reload a saved PPO agent for inference (re-applies saved obs-normalisation)
    def __init__(self, stem, fac):
        self.model = PPO.load(str(stem.with_suffix('.zip')), device='cpu')
        self.vn = VecNormalize.load(str(stem.with_suffix('.vecnorm.pkl')), DummyVecEnv([fac]))
        self.vn.training = False
    def predict(self, obs, deterministic=True):
        return self.model.predict(self.vn.normalize_obs(np.asarray(obs, np.float32)),
                                  deterministic=deterministic)


def _stream(ag, fac, max_steps=400):
    env = fac(); obs, _ = env.reset(seed=0); s = []
    for _ in range(max_steps):
        a, _ = ag.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        s.append(float(info['risky_pnl']) + float(info.get('cash_pnl', 0.0)))
        if term or trunc:
            break
    return np.asarray(s)


def _naive(x):
    r = np.log1p(np.clip(x, -0.999, None)); sd = r.std(ddof=1)
    return float((r.mean() - rf_step) / sd * np.sqrt(252.0)) if (len(r) > 2 and sd > 1e-12) else np.nan


def stem_of(pn, fold, cname, seed):
    a, b = PAIRS[pn]
    return MDIR / f"{a}_{b}__{fold}__{cname}__s{seed}"


def fold_win(spec):
    ws = pd.Timestamp(spec['ts']); we = ws + pd.DateOffset(months=6)
    return (ws - spec['lead']).strftime('%Y-%m-%d'), we.strftime('%Y-%m-%d')

print("builders ready")"""))

cells.append(md(r"""## Train + save (resumable, ~80 trainings)"""))

cells.append(code(r"""_t0 = time.time(); _done = 0; _trained = 0
for st in FOLD_STARTS:
    fold = st[:7]
    for pn in PAIRS:
        spec = specs[(pn, fold)]
        for cname, tr in CONSTRAINTS.items():
            for seed in SEEDS:
                _done += 1
                stem = stem_of(pn, fold, cname, seed)
                if stem.with_suffix('.zip').exists() and not FORCE_RETRAIN:
                    continue
                agent = make_ppo(train_factory(spec, tr, seed), seed)
                agent.learn(total_timesteps=BUDGET)
                agent.save(str(stem)); agent.close(); _trained += 1
                print(f"[{_done}/{_N}] {stem.name:<40} ({(time.time() - _t0) / 60:.1f} min)", flush=True)
print(f"train+save complete: {_trained} trained this run, {_N - _trained} already on disk")"""))

cells.append(md(r"""## Evaluate each fold on its forward 6-month window + load nb21 static for compare"""))

cells.append(code(r"""WF_PKL = MDIR / 'walkforward.pkl'
FORCE_REEVAL = False


def _roll(ag, fac, max_steps=400):  # per-window roll: return stream, cumulative return, |net|/gross
    env = fac(); obs, _ = env.reset(seed=0); s = []; g = []; n = []
    for _ in range(max_steps):
        a, _ = ag.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        s.append(float(info['risky_pnl']) + float(info.get('cash_pnl', 0.0)))
        g.append(float(info.get('gross_exposure', np.nan)))
        n.append(float(np.sum(np.asarray(info.get('final_position', [np.nan, np.nan]), float))))
        if term or trunc:
            break
    s = np.asarray(s); gm = float(np.nanmean(g))
    return dict(stream=s, cumret=float(np.exp(np.log1p(np.clip(s, -0.999, None)).sum()) - 1.0),
                net=(float(np.nanmean(np.abs(n))) / gm if gm > 1e-9 else np.nan))


_cached = pickle.load(open(WF_PKL, 'rb')) if WF_PKL.exists() else {}
if _cached and not FORCE_REEVAL and 'net' in next(iter(_cached.values())):
    wf = _cached
    print(f"loaded cached walk-forward eval with net/ret ({len(wf)} cells)")
else:
    wf = {}
    for (pn, fold), spec in specs.items():
        fs, fe = fold_win(spec)
        for cname, tr in CONSTRAINTS.items():
            wfac = window_factory(spec, tr, fs, fe)
            rolls = [_roll(_Loaded(stem_of(pn, fold, cname, s), wfac), wfac) for s in SEEDS]
            streams = [r['stream'] for r in rolls]; Lm = min(len(x) for x in streams)
            wf[(pn, fold, cname)] = dict(
                single=[_naive(x) for x in streams],
                fund=_naive(np.mean([x[:Lm] for x in streams], 0)),
                ret=float(np.nanmean([r['cumret'] for r in rolls])),
                net=float(np.nanmean([r['net'] for r in rolls])))
        print(f"evaluated {pn} {fold}", flush=True)
    pickle.dump(wf, open(WF_PKL, 'wb'))
    print(f"saved -> {WF_PKL}")

static = pickle.load(open(STATIC_PKL, 'rb'))     # nb21: (pair, cname, reward, seed) -> {windows: {fold: {...}}}
def static_single(pn, cname, fold):
    return [static[(pn, cname, REWARD, s)]['windows'][fold]['sharpe'] for s in SEEDS]
def static_ret(pn, cname, fold):
    return float(np.nanmean([static[(pn, cname, REWARD, s)]['windows'][fold]['cumret'] for s in SEEDS]))
print("static (nb21 frozen-cal) loaded for comparison")"""))

cells.append(md(r"""## Recal vs static, and the constraint pattern across folds"""))

cells.append(code(r"""rows = {}
for pn in PAIRS:
    for cname in CONSTRAINTS:
        for fold in FOLDS:
            rec = np.array(wf[(pn, fold, cname)]['single'], float); rec = rec[np.isfinite(rec)]
            sta = np.array(static_single(pn, cname, fold), float); sta = sta[np.isfinite(sta)]
            rows[(pn, cname, fold)] = {
                'recal Sh': f'{rec.mean():+.2f}±{rec.std(ddof=1):.2f}' if rec.size > 1 else 'nan',
                'static Sh': f'{sta.mean():+.2f}±{sta.std(ddof=1):.2f}' if sta.size > 1 else 'nan',
                'dSh': f'{rec.mean() - sta.mean():+.2f}',
                'recal ret': f'{wf[(pn, fold, cname)]["ret"]:+.3f}',
                'static ret': f'{static_ret(pn, cname, fold):+.3f}',
                '|net|/gross': f'{wf[(pn, fold, cname)]["net"]:.2f}'}
df = pd.DataFrame(rows).T
df.index = pd.MultiIndex.from_tuples(df.index, names=['pair', 'constraint', 'fold'])
print(df.to_string())
df.to_csv(MDIR / 'recal_vs_static.csv')

# recal vs static over folds 2-4 (fold 1 cal == nb21's, so it's a sanity check)
deltas = [np.nanmean(wf[(pn, f, c)]['single']) - np.nanmean(static_single(pn, c, f))
          for pn in PAIRS for c in CONSTRAINTS for f in FOLDS[1:]]
print(f"\nMean (recal - static) over folds 2-4: {np.nanmean(deltas):+.2f} Sharpe")

# beta vs alpha: |net|/gross ~0 => market-neutral pairs alpha; >0.5 => directional/beta tilt
print("\n|net|/gross by config (mean over folds)  [~0 = market-neutral alpha, >0.5 = directional/beta]:")
for pn in PAIRS:
    for cname in CONSTRAINTS:
        nm = np.nanmean([wf[(pn, f, cname)]['net'] for f in FOLDS])
        tag = 'DIRECTIONAL/beta' if nm > 0.5 else 'market-neutral'
        print(f"  {pn:<9} {cname.split('_')[0]:<11} |net|/gross = {nm:.2f}  -> {tag}")"""))

cells.append(code(r"""COL = {'general_partial': '#1f77b4', 'principled_partial': '#ff7f0e'}
x = np.arange(len(FOLDS))
fig, ax = plt.subplots(1, len(PAIRS), figsize=(6.2 * len(PAIRS), 4.2), sharey=True)
for k, pn in enumerate(PAIRS):
    for cname in CONSTRAINTS:
        rec = [np.nanmean(wf[(pn, f, cname)]['single']) for f in FOLDS]
        rsd = [np.nanstd(wf[(pn, f, cname)]['single'], ddof=1) for f in FOLDS]
        sta = [np.nanmean(static_single(pn, cname, f)) for f in FOLDS]
        ax[k].plot(x, rec, '-o', color=COL[cname], label=f'{cname.split("_")[0]} recal')
        ax[k].fill_between(x, np.array(rec) - np.array(rsd), np.array(rec) + np.array(rsd),
                           color=COL[cname], alpha=0.15)
        ax[k].plot(x, sta, '--s', color=COL[cname], alpha=0.7, label=f'{cname.split("_")[0]} static')
    ax[k].axhline(0, color='grey', lw=0.6); ax[k].set_xticks(x); ax[k].set_xticklabels(FOLDS, fontsize=8)
    ax[k].set_title(pn); ax[k].set_xlabel('fold (trade window)'); ax[k].legend(fontsize=7)
ax[0].set_ylabel('OOS Sharpe (naive, mean±std over seeds)')
fig.suptitle(f'Walk-forward recal (solid) vs frozen 2018-2022 (dashed) — reward={REWARD}', fontsize=11)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Verdict

Read three things: (1) **recal − static** averaged over folds 2-4 — is rolling recalibration worth
it? (2) the **per-fold lines** — does the general/principled winner flip with regime (the thing you
flagged: sometimes the hedged pairs-trade wins, sometimes the free-weight does)? (3) **fold 1** as a
consistency check (its cal equals nb21's, so recal ≈ static there). If recalibration doesn't close
the drift gap, the problem isn't a stale model — it's that the edge itself is non-stationary, and the
honest takeaway is to report the rolling near-OOS Sharpe with its across-fold band as the real number."""))

write_nb(Path(__file__).resolve().parent / "22_walkforward_recalibration.ipynb", cells)
print("wrote 22_walkforward_recalibration.ipynb")
