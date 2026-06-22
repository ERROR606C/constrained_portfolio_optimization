"""Generator for 21_general_matrix_no_leverage.ipynb.

The general result matrix, no leverage (max_leverage=1.0): the cointegration-strength pair
spectrum x both constraints x all four rewards x 5 seeds, each trained 250k on the 2018-2022
synthetic DGP. Same procedure for every cell:
  * calibrate per pair on 2018-2022 (in-sample), asset-scale ZW/EP/WARMUP/LEAD per half-life;
  * train 250k, SAVE every agent keyed by (pair, constraint, reward, seed) -> resumable + lets us
    re-run the held-out test later with whatever reward wins;
  * validate on 2023-2024 (four disjoint 6-month windows);
  * the 2025-2026 test is run AFTERWARDS with the chosen reward (last cell, loads saved agents).
Per-pair result cells so the four pairs can be compared side by side.

Run:  python -m pairs_rl.notebooks._gen_nb21
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

cells = []

cells.append(md(r"""# 21 - General matrix (no leverage): pair spectrum x constraints x rewards

The paper's core result. **No leverage** (`max_leverage=1.0`) across a cointegration-strength
**pair spectrum** — robust **V/MA**, regime-dependent **XOM/CVX**, fragile **KO/PEP**, and the
non-cointegrated control **PSX/MPC** — times both constraints (`general_partial` = free-weight
polar, `principled_partial` = market-neutral hedged), times **three distinct rewards** (`pnl` =
arithmetic, `log` = geometric/Kelly, `dsr` = differential Sharpe), times **5 seeds**, each trained
**250k** on the 2018-2022 synthetic DGP.

> `mean_var` is **excluded**: at `max_leverage=1.0` its variance penalty `lambda*pnl^2` is ~0.1% of
> `|pnl|` (pnl ~ 1%/day, lambda=0.1), so it collapses to `pnl`. Mean-variance disciplines *bet size*,
> which is moot when leverage is capped at 1 — it would just duplicate the `pnl` column.

Procedure (identical per pair): calibrate 2018-2022 in-sample, asset-scale the windows to the
half-life, train + **save every agent** (keyed by pair/constraint/reward/seed), then validate on
**2023-2024** (four disjoint 6-month windows). The **2025-2026 test runs afterwards** with whichever
reward wins validation (final cell; it just loads the saved agents). Results are reported in a
separate cell per pair so they can be compared.

**Cost:** 4 pairs × 2 constraints × 3 rewards × 5 seeds = **120 trainings × 250k**. The train cell
**skips any agent already on disk**, so it is fully resumable — run it in chunks / overnight."""))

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
from pairs_rl.diagnostics import rollout, summarize
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# --- the cointegration-strength spectrum (nb14): robust -> regime -> fragile -> control ---
PAIRS = {'V/MA': ('V', 'MA'), 'XOM/CVX': ('XOM', 'CVX'),
         'KO/PEP': ('KO', 'PEP'), 'PSX/MPC': ('PSX', 'MPC')}
TRAIN_START, TRAIN_END = '2018-01-01', '2022-12-31'
BETA_HAT, BETA_HALFLIFE, OLS_WINDOW = 'rolling_ols', 250.0, 126
TC_BPS, RF = 0.0, 0.05
N_ENVS  = 8                                   # drop to 4 if the machine has < 8 cores
SEEDS   = [0, 1, 2, 3, 4]
BUDGET  = 250_000
CONSTRAINTS = {'general_partial': 'polar_partial', 'principled_partial': 'hedged_partial'}
REWARDS = ['pnl', 'log', 'dsr']               # mean_var excluded: == pnl at max_leverage=1.0

VALID_STARTS = ['2023-01-01', '2023-07-01', '2024-01-01', '2024-07-01']      # 4 disjoint 6m
TODAY = pd.Timestamp('2026-06-13')
TEST_STARTS  = [d.strftime('%Y-%m-%d') for d in pd.date_range('2025-01-01', '2026-07-01', freq='6MS')
                if d <= TODAY]                # 2025-2026, only windows that have data yet
WINS_V = [s[:7] for s in VALID_STARTS]
WINS_T = [s[:7] for s in TEST_STARTS]

MDIR = ROOT / 'models' / '21_matrix'; MDIR.mkdir(parents=True, exist_ok=True)
FORCE_RETRAIN = False
rf_step = np.log1p(RF) / 252.0
_N = len(PAIRS) * len(CONSTRAINTS) * len(REWARDS) * len(SEEDS)
print(f"matrix = {len(PAIRS)} pairs x {len(CONSTRAINTS)} constraints x {len(REWARDS)} rewards "
      f"x {len(SEEDS)} seeds = {_N} trainings @ {BUDGET // 1000}k")
print(f"validation: {WINS_V} | test (afterwards): {WINS_T}")"""))

cells.append(md(r"""## Per-pair calibration (2018-2022) + half-life-scaled windows"""))

cells.append(code(r"""def setup_pair(tickers):
    cal = calibrate_pair_dgp(tickers=tickers, start=TRAIN_START, end=TRAIN_END,
                             zscore_window=252, cache_dir=CACHE, beta_mode='johansen')
    p = YFinanceCointegratedPair(tickers=tickers, start=TRAIN_START, end=TRAIN_END,
                                 zscore_window=252, cache_dir=CACHE); p.reset()
    la = np.asarray(p._features['log_a']); lb = np.asarray(p._features['log_b'])
    bw = min(504, la.size // 2)
    betas = [float(np.polyfit(lb[i:i + bw], la[i:i + bw], 1)[0]) for i in range(0, la.size - bw + 1, 21)]
    beta_drift = float(np.clip(round(np.std(betas) / abs(cal['beta']), 2), 0.05, 0.5))
    hl = float(cal['half_life'])
    zw = int(np.clip(round(4 * hl), 21, 252))
    ep = int(max(252, round(12 * hl)))
    warm = max(0, OLS_WINDOW - zw)
    lead = pd.Timedelta(days=int(round((zw + warm) * 365 / 252)) + 14)
    return dict(tickers=tickers, cal=cal, beta_drift=beta_drift, hl=hl, zw=zw, ep=ep,
                warm=warm, lead=lead)


specs = {name: setup_pair(t) for name, t in PAIRS.items()}
print(pd.DataFrame({n: {'half_life': f"{s['hl']:.1f}d", 't_df': f"{s['cal']['t_df']:.2f}",
                        'beta': f"{s['cal']['beta']:.3f}", 'beta_drift': s['beta_drift'],
                        'ZW': s['zw'], 'EP': s['ep']} for n, s in specs.items()}).T.to_string())"""))

cells.append(md(r"""## Builders (factories take the per-pair spec; everything at max_leverage=1.0)"""))

cells.append(code(r"""def train_factory(spec, translator, reward, seed):
    return make_pair_env_factory(
        source='synthetic', cal=spec['cal'], tickers=spec['tickers'], start=TRAIN_START, end=TRAIN_END,
        zscore_window=spec['zw'], episode_length=spec['ep'], transaction_cost_bps=TC_BPS,
        reward=reward, translator=translator, max_leverage=1.0, synthetic_seed=seed,
        beta_drift=spec['beta_drift'], beta_halflife=BETA_HALFLIFE, beta_hat=BETA_HAT,
        ols_window=OLS_WINDOW, warmup_steps=spec['warm'], risk_free_rate=RF,
        cache_dir=CACHE, t_df=float(spec['cal']['t_df']))


def window_factory(spec, translator, reward, fetch_start, fetch_end):
    return make_pair_env_factory(
        source='yahoo', tickers=spec['tickers'], start=fetch_start, end=fetch_end,
        zscore_window=spec['zw'], beta=float(spec['cal']['beta']), random_start=False,
        episode_length=None, transaction_cost_bps=TC_BPS, reward=reward,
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


def synth_sharpe(agent, fac, n_ep=20):
    return summarize(rollout(agent, fac, n_ep=n_ep, seed0=20_000, max_steps=400), rf=RF)['sharpe_daily']


class _Loaded:  # reload a saved PPO agent for inference (re-applies saved obs-normalisation)
    def __init__(self, stem, fac):
        self.model = PPO.load(str(stem.with_suffix('.zip')), device='cpu')
        self.vn = VecNormalize.load(str(stem.with_suffix('.vecnorm.pkl')), DummyVecEnv([fac]))
        self.vn.training = False
    def predict(self, obs, deterministic=True):
        return self.model.predict(self.vn.normalize_obs(np.asarray(obs, np.float32)),
                                  deterministic=deterministic)


def stem_of(pname, cname, reward, seed):
    a, b = PAIRS[pname]
    return MDIR / f"{a}_{b}__{cname}__{reward}__s{seed}"


def win(spec, start):
    ws = pd.Timestamp(start); we = ws + pd.DateOffset(months=6)
    return (ws - spec['lead']).strftime('%Y-%m-%d'), we.strftime('%Y-%m-%d')


def eval_windows(ag, spec, tr, reward, starts):
    return {s[:7]: real_eval(ag, window_factory(spec, tr, reward, *win(spec, s))) for s in starts}

print("builders ready")"""))

cells.append(md(r"""## Train + save the whole matrix (resumable — skips agents already on disk)

Long run (~160 × 250k). Interrupt any time; re-running continues where it stopped."""))

cells.append(code(r"""_t0 = time.time(); _done = 0; _trained = 0
for pname in PAIRS:
    spec = specs[pname]
    for cname, tr in CONSTRAINTS.items():
        for reward in REWARDS:
            for seed in SEEDS:
                _done += 1
                stem = stem_of(pname, cname, reward, seed)
                if stem.with_suffix('.zip').exists() and not FORCE_RETRAIN:
                    continue
                agent = make_ppo(train_factory(spec, tr, reward, seed), seed)
                agent.learn(total_timesteps=BUDGET)
                agent.save(str(stem)); agent.close(); _trained += 1
                el = (time.time() - _t0) / 60
                print(f"[{_done}/{_N}] {stem.name:<42} ({el:.1f} min, {_trained} trained)", flush=True)
print(f"train+save complete: {_trained} trained this run, {_N - _trained} already on disk")"""))

cells.append(md(r"""## Validate on 2023-2024 (load each agent; cached to `validation.pkl`)"""))

cells.append(code(r"""VAL_PKL = MDIR / 'validation.pkl'
FORCE_REVAL = False

if VAL_PKL.exists() and not FORCE_REVAL:
    val = pickle.load(open(VAL_PKL, 'rb'))
    print(f"loaded {len(val)} cached validation results from {VAL_PKL.name}")
else:
    val = {}; _t0 = time.time(); _i = 0
    for pname in PAIRS:
        spec = specs[pname]
        for cname, tr in CONSTRAINTS.items():
            for reward in REWARDS:
                for seed in SEEDS:
                    _i += 1
                    stem = stem_of(pname, cname, reward, seed)
                    if not stem.with_suffix('.zip').exists():
                        raise FileNotFoundError(f"{stem}.zip missing -- run the train cell first")
                    ag = _Loaded(stem, window_factory(spec, tr, reward, *win(spec, VALID_STARTS[0])))
                    val[(pname, cname, reward, seed)] = dict(
                        synth=synth_sharpe(ag, train_factory(spec, tr, reward, 99_999)),
                        windows=eval_windows(ag, spec, tr, reward, VALID_STARTS))
        print(f"validated {pname}  ({(time.time() - _t0) / 60:.1f} min)", flush=True)
    pickle.dump(val, open(VAL_PKL, 'wb'))
    print(f"saved {len(val)} results -> {VAL_PKL}")"""))

cells.append(md(r"""## Results per pair (compare across constraints x rewards)

For each pair: pooled validation Sharpe (over 4 windows × 5 seeds) with seed dispersion, the synthetic
(training-distribution) Sharpe for the overfitting gap, mean return and `|net|/gross`, plus a
reward×constraint heatmap. `seed-spread` = std of the per-seed mean Sharpe (lower = steadier)."""))

cells.append(code(r"""def _pool(pname, cname, reward, key):
    return np.array([val[(pname, cname, reward, s)]['windows'][w][key]
                     for s in SEEDS for w in WINS_V], float)

def report_pair(pname):
    rows = {}
    for cname in CONSTRAINTS:
        for reward in REWARDS:
            sh = _pool(pname, cname, reward, 'sharpe'); sh = sh[np.isfinite(sh)]
            per_seed = np.array([np.nanmean([val[(pname, cname, reward, s)]['windows'][w]['sharpe']
                                             for w in WINS_V]) for s in SEEDS])
            syn = float(np.nanmean([val[(pname, cname, reward, s)]['synth'] for s in SEEDS]))
            ret = float(np.nanmean(_pool(pname, cname, reward, 'cumret')))
            net = float(np.nanmean(_pool(pname, cname, reward, 'net_ratio')))
            rows[(cname, reward)] = {'synth Sh': f'{syn:.2f}',
                                     'val Sh': f'{sh.mean():.2f}±{sh.std(ddof=1):.2f}' if sh.size > 1 else 'nan',
                                     'seed-spread': f'{np.nanstd(per_seed, ddof=1):.2f}',
                                     'val ret': f'{ret:+.3f}', '|net|/gross': f'{net:.2f}'}
    df = pd.DataFrame(rows).T
    df.index = pd.MultiIndex.from_tuples(df.index, names=['constraint', 'reward'])
    print(f"=== {pname} | validation 2023-2024 (4x6m, {len(SEEDS)} seeds) ===")
    print(df.to_string())
    df.to_csv(MDIR / f"val_{pname.replace('/', '_')}.csv")

    H = np.array([[np.nanmean(_pool(pname, c, r, 'sharpe')) for c in CONSTRAINTS] for r in REWARDS])
    fig, axh = plt.subplots(figsize=(4.6, 3.4))
    im = axh.imshow(H, cmap='RdYlGn', aspect='auto', vmin=-0.6, vmax=0.8)
    axh.set_xticks(range(len(CONSTRAINTS))); axh.set_xticklabels(list(CONSTRAINTS), rotation=15, ha='right', fontsize=8)
    axh.set_yticks(range(len(REWARDS))); axh.set_yticklabels(REWARDS, fontsize=9)
    for i in range(len(REWARDS)):
        for j in range(len(CONSTRAINTS)):
            axh.text(j, i, f'{H[i, j]:.2f}', ha='center', va='center', fontsize=9)
    axh.set_title(f'{pname}: pooled validation Sharpe'); fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); plt.show()
    return df

print("report_pair() ready")"""))

for _pn in ['V/MA', 'XOM/CVX', 'KO/PEP', 'PSX/MPC']:
    cells.append(code(f"report_pair({_pn!r})"))

cells.append(md(r"""## Cross-pair summary: which reward generalises best per pair?"""))

cells.append(code(r"""best = {}
for pname in PAIRS:
    row = {}
    for reward in REWARDS:
        cands = {c: float(np.nanmean(_pool(pname, c, reward, 'sharpe'))) for c in CONSTRAINTS}
        c_best = max(cands, key=lambda c: cands[c] if np.isfinite(cands[c]) else -9)
        row[reward] = f"{cands[c_best]:+.2f} ({c_best.split('_')[0]})"
    best[pname] = row
print("Best validation Sharpe per (pair, reward) [constraint that wins in brackets]:\n")
print(pd.DataFrame(best).T.to_string())"""))

cells.append(md(r"""## Seed vs window: where does the validation variance come from?

Each (pair, constraint, reward) gives a **5-seed x 4-window** grid of validation Sharpe. A two-way
random-effects decomposition splits the spread into:
- **seed** - training-seed luck (*reducible*: fix the seed, or average K seeds -> the mean's seed term shrinks ~ 1/sqrt(K));
- **window** - genuine OOS variability between 6-month market periods (*irreducible*);
- **residual** - seed x window interaction + within-window noise.

`sigma_seed` is the Sharpe std you'd eat by committing to one random seed; `sigma_win` the std across
market periods. If seed dominates we need more/selected seeds; if window dominates, the spread is
real OOS uncertainty and the across-window mean is the honest estimate."""))

cells.append(code(r"""def var_decomp(M):
    # M: seeds x windows of Sharpe -> (var_seed, var_window, var_resid) via balanced 2-way ANOVA.
    M = np.asarray(M, float)
    if not np.isfinite(M).all():
        return None
    S, W = M.shape
    g = M.mean(); sm = M.mean(1); wm = M.mean(0)
    MS_s = W * np.sum((sm - g) ** 2) / (S - 1)
    MS_w = S * np.sum((wm - g) ** 2) / (W - 1)
    MS_e = np.sum((M - sm[:, None] - wm[None, :] + g) ** 2) / ((S - 1) * (W - 1))
    return max(0.0, (MS_s - MS_e) / W), max(0.0, (MS_w - MS_e) / S), MS_e

rows = {}; fracs = []; labs = []
for pname in PAIRS:
    for cname in CONSTRAINTS:
        for reward in REWARDS:
            M = np.array([[val[(pname, cname, reward, s)]['windows'][w]['sharpe'] for w in WINS_V]
                          for s in SEEDS], float)
            d = var_decomp(M)
            if d is None:
                rows[(pname, cname, reward)] = {k: 'nan' for k in
                                                ['seed%', 'window%', 'resid%', 'sig_seed', 'sig_win', 'tot_sig']}
                continue
            vs, vw, ve = d; tot = vs + vw + ve
            rows[(pname, cname, reward)] = {
                'seed%': f'{100 * vs / tot:.0f}', 'window%': f'{100 * vw / tot:.0f}',
                'resid%': f'{100 * ve / tot:.0f}', 'sig_seed': f'{vs ** .5:.2f}',
                'sig_win': f'{vw ** .5:.2f}', 'tot_sig': f'{tot ** .5:.2f}'}
            fracs.append([vs / tot, vw / tot, ve / tot])
            labs.append(f'{pname}/{cname.split("_")[0]}/{reward}')

df = pd.DataFrame(rows).T; df.index = pd.MultiIndex.from_tuples(df.index, names=['pair', 'constraint', 'reward'])
print("Validation-Sharpe variance split (5 seeds x 4 windows per config):\n")
print(df.to_string())
F = np.array(fracs)
print(f"\nMean across {len(F)} configs:  seed {F[:, 0].mean():.0%}  |  window {F[:, 1].mean():.0%}  "
      f"|  residual {F[:, 2].mean():.0%}")
df.to_csv(MDIR / 'variance_decomposition.csv')

fig, axv = plt.subplots(figsize=(13, 4)); x = np.arange(len(labs))
axv.bar(x, F[:, 0], label='seed', color='#d62728')
axv.bar(x, F[:, 1], bottom=F[:, 0], label='window', color='#1f77b4')
axv.bar(x, F[:, 2], bottom=F[:, 0] + F[:, 1], label='residual', color='#bbbbbb')
axv.set_xticks(x); axv.set_xticklabels(labs, rotation=90, fontsize=7)
axv.set_ylabel('variance fraction'); axv.set_ylim(0, 1)
axv.set_title('Validation-Sharpe variance: seed vs window vs residual'); axv.legend(fontsize=8, ncol=3)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Portfolio value evolution (validation windows)

Per-window equity curves (each starts at 1.0), one thin line per seed + bold mean, for a chosen
(pair, constraint, reward). Visual companion to the decomposition: spread **within** a panel = seed
variance; differences **across** panels = window variance. Loads the saved agents - no retraining.
Change the `(constraint, reward)` in the call to inspect other slices."""))

cells.append(code(r"""def _equity(ag, spec, tr, reward, start, max_steps=400):
    env = window_factory(spec, tr, reward, *win(spec, start))()
    obs, _ = env.reset(seed=0); lr = []
    for _ in range(max_steps):
        a, _ = ag.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        pr = float(info['risky_pnl']) + float(info.get('cash_pnl', 0.0))
        lr.append(np.log(max(1.0 + pr, 1e-12)))
        if term or trunc:
            break
    return np.exp(np.cumsum(lr)) if lr else np.array([1.0])


def plot_equity(pname, cname='general_partial', reward='log'):
    spec = specs[pname]; tr = CONSTRAINTS[cname]
    ags = [_Loaded(stem_of(pname, cname, reward, s),
                   window_factory(spec, tr, reward, *win(spec, VALID_STARTS[0]))) for s in SEEDS]
    fig, axe = plt.subplots(1, len(VALID_STARTS), figsize=(3.6 * len(VALID_STARTS), 3.3), sharey=True)
    for j, start in enumerate(VALID_STARTS):
        curves = [_equity(ag, spec, tr, reward, start) for ag in ags]
        for e in curves:
            axe[j].plot(e, color='#1f77b4', alpha=0.35, lw=0.9)
        L = min(len(c) for c in curves)
        axe[j].plot(np.mean([c[:L] for c in curves], axis=0), color='k', lw=2)
        axe[j].axhline(1.0, color='grey', lw=0.6, ls=':')
        axe[j].set_title(WINS_V[j], fontsize=9); axe[j].set_xlabel('step')
    axe[0].set_ylabel('equity (start=1)')
    fig.suptitle(f'{pname} | {cname} | {reward}  - per-window equity (thin=seed, bold=mean)', fontsize=10)
    fig.tight_layout(); plt.show()


for _pn in PAIRS:                       # default slice: general_partial + log; change args to explore
    plot_equity(_pn, 'general_partial', 'log')"""))

cells.append(md(r"""## Diagnostic A - the ladder: synth -> real-IS -> real-OOS (NW-consistent)

Locates *where* performance is lost. Puts synth (NW), real in-sample 2018-2022 (NW), and real OOS
2023-2024 (the 4 windows **pooled** into one ~2y stream -> NW) on the **same Newey-West annualized
basis** - fixing the naive sqrt(252) that `real_eval` used (which inflates autocorrelated mean-reversion
P&L). **sim gap** = synth - real-IS (DGP fidelity); **oos gap** = real-IS - real-OOS (temporal drift).
Loads the saved agents; the IS pass is ~1300 steps x 120 agents, so this cell takes a few minutes."""))

cells.append(code(r"""from pairs_rl.diagnostics import annualized_daily_sharpe as _nwsharpe


def _stream(ag, fac, max_steps=2000):
    env = fac(); obs, _ = env.reset(seed=0); s = []
    for _ in range(max_steps):
        a, _ = ag.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        s.append(float(info['risky_pnl']) + float(info.get('cash_pnl', 0.0)))
        if term or trunc:
            break
    return np.asarray(s)


ladder = {}
for pname in PAIRS:
    spec = specs[pname]
    for cname, tr in CONSTRAINTS.items():
        for reward in REWARDS:
            isfac = window_factory(spec, tr, reward, TRAIN_START, TRAIN_END)
            ags = [_Loaded(stem_of(pname, cname, reward, s), isfac) for s in SEEDS]
            isS = float(np.nanmean([_nwsharpe(_stream(a, isfac), rf=RF) for a in ags]))
            oos = float(np.nanmean([_nwsharpe(
                np.concatenate([_stream(a, window_factory(spec, tr, reward, *win(spec, st)))
                                for st in VALID_STARTS]), rf=RF) for a in ags]))
            syn = float(np.nanmean([val[(pname, cname, reward, s)]['synth'] for s in SEEDS]))
            ladder[(pname, cname, reward)] = (syn, isS, oos)
    print(f"laddered {pname}", flush=True)

rows = {k: {'synth': f'{s:.2f}', 'real-IS': f'{i:.2f}', 'real-OOS': f'{o:.2f}',
            'sim gap': f'{s - i:+.2f}', 'oos gap': f'{i - o:+.2f}'} for k, (s, i, o) in ladder.items()}
dfL = pd.DataFrame(rows).T
dfL.index = pd.MultiIndex.from_tuples(dfL.index, names=['pair', 'constraint', 'reward'])
print("\nLadder (NW-annualized): synth -> real-IS(2018-22) -> real-OOS(2023-24 pooled)\n")
print(dfL.to_string())
A = np.array(list(ladder.values()), float)
print(f"\nMEAN  synth {A[:, 0].mean():.2f} | real-IS {A[:, 1].mean():.2f} | real-OOS {np.nanmean(A[:, 2]):.2f}"
      f"   sim gap {(A[:, 0] - A[:, 1]).mean():+.2f} | oos gap {np.nanmean(A[:, 1] - A[:, 2]):+.2f}")
dfL.to_csv(MDIR / 'ladder_nw.csv')"""))

cells.append(md(r"""## Diagnostic B - seed ensemble: equal-weight fund of the 5 seeds

By linearity of per-step P&L in position, an equal-weight **fund** of the 5 seed-agents has return =
mean of their per-step return streams. Compares the single-agent pooled validation Sharpe (5 seeds x
4 windows) to the fund's per-window Sharpe (naive sqrt(252), matching the validation tables). `sigma drop` =
how much the fund cuts the spread - expected to be material only where the seed x window interaction is
large (the reducible part), and ~0 where window variance dominates."""))

cells.append(code(r"""def _naive(x):
    r = np.log1p(np.clip(x, -0.999, None)); sd = r.std(ddof=1)
    return float((r.mean() - rf_step) / sd * np.sqrt(252.0)) if (len(r) > 2 and sd > 1e-12) else np.nan


ens = {}
for pname in PAIRS:
    spec = specs[pname]
    for cname, tr in CONSTRAINTS.items():
        for reward in REWARDS:
            ags = [_Loaded(stem_of(pname, cname, reward, s),
                           window_factory(spec, tr, reward, *win(spec, VALID_STARTS[0]))) for s in SEEDS]
            single = []; fund = []
            for st in VALID_STARTS:
                streams = [_stream(a, window_factory(spec, tr, reward, *win(spec, st))) for a in ags]
                single += [_naive(x) for x in streams]
                Lm = min(len(x) for x in streams)
                fund.append(_naive(np.mean([x[:Lm] for x in streams], 0)))
            single = np.array(single, float); fund = np.array(fund, float)
            ens[(pname, cname, reward)] = (np.nanmean(single), np.nanstd(single, ddof=1),
                                           np.nanmean(fund), np.nanstd(fund, ddof=1))

rows = {}
for k, (sm, ss, fm, fs) in ens.items():
    rows[k] = {'single mu': f'{sm:.2f}', 'single sd': f'{ss:.2f}', 'fund mu': f'{fm:.2f}',
               'fund sd': f'{fs:.2f}', 'sd drop': f'{1 - fs / ss:.0%}' if ss > 0 else 'nan'}
dfE = pd.DataFrame(rows).T
dfE.index = pd.MultiIndex.from_tuples(dfE.index, names=['pair', 'constraint', 'reward'])
print("Seed ensemble (naive per-6m-window Sharpe): single-agent vs equal-weight 5-seed fund\n")
print(dfE.to_string())
E = np.array(list(ens.values()), float)
print(f"\nMEAN  single {E[:, 0].mean():.2f}+/-{E[:, 1].mean():.2f} | fund {E[:, 2].mean():.2f}+/-{E[:, 3].mean():.2f}"
      f" | mean sd drop {np.nanmean(1 - E[:, 3] / E[:, 1]):.0%}")
dfE.to_csv(MDIR / 'ensemble.csv')"""))

cells.append(md(r"""## Held-out test 2025-2026 (run AFTERWARDS, once a reward is chosen)

Set `BEST_REWARD` from the validation tables above, then run this cell — it loads the saved agents
for that reward (no retraining) and evaluates them on the 2025-2026 windows."""))

cells.append(code(r"""BEST_REWARD = 'log'        # <-- set from validation, then run

test = {}
for pname in PAIRS:
    spec = specs[pname]
    for cname, tr in CONSTRAINTS.items():
        for seed in SEEDS:
            stem = stem_of(pname, cname, BEST_REWARD, seed)
            if not stem.with_suffix('.zip').exists():
                raise FileNotFoundError(f"no saved agent for reward={BEST_REWARD}: {stem}.zip")
            ag = _Loaded(stem, window_factory(spec, tr, BEST_REWARD, *win(spec, TEST_STARTS[0])))
            test[(pname, cname, seed)] = eval_windows(ag, spec, tr, BEST_REWARD, TEST_STARTS)

rows = {}
for pname in PAIRS:
    for cname in CONSTRAINTS:
        sh = np.array([test[(pname, cname, s)][w]['sharpe'] for s in SEEDS for w in WINS_T], float)
        sh = sh[np.isfinite(sh)]
        ret = float(np.nanmean([test[(pname, cname, s)][w]['cumret'] for s in SEEDS for w in WINS_T]))
        rows[(pname, cname)] = {'test Sh': f'{sh.mean():.2f}±{sh.std(ddof=1):.2f}' if sh.size > 1 else 'nan',
                                'test ret': f'{ret:+.3f}'}
df = pd.DataFrame(rows).T
df.index = pd.MultiIndex.from_tuples(df.index, names=['pair', 'constraint'])
print(f"=== Held-out test {WINS_T} | reward={BEST_REWARD} ({len(SEEDS)} seeds) ===")
print(df.to_string())
df.to_csv(MDIR / f'test_{BEST_REWARD}.csv')"""))

write_nb(Path(__file__).resolve().parent / "21_general_matrix_no_leverage.ipynb", cells)
print("wrote 21_general_matrix_no_leverage.ipynb")
