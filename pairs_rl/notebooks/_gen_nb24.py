"""Generator for 24_dose_response_significance.ipynb.

Scales the nb23 thesis test from 4 to ~11 pairs to get significance: does the constraint's
beta-adjusted alpha-advantage scale with available arbitrage? Same recipe as nb23 (model-free z-rule
arbitrage score + long-basket beta-adjustment), reward = dsr, both constraints, 5 seeds, 250k, static
2018-2022 calibration -> 2023-2024 OOS. Reuses the 4 dsr agents already in models/21_matrix and trains
only the 7 new pairs (-> ~70 new trainings). Then regresses alpha-advantage (and principled alpha) on
the arbitrage score across pairs, with Pearson/Spearman + a bootstrap CI on the slope.

Run:  python -m pairs_rl.notebooks._gen_nb24
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

cells = []

cells.append(md(r"""# 24 - Dose-response significance: does the constraint's alpha scale with arbitrage? (n=11)

nb23 showed at n=4 that the constrained agent's **beta-adjusted alpha tracks realized arbitrage**
(corr +0.75) while the unconstrained agent is pure beta. This notebook scales to **~11 pairs** to test
whether that slope is **significant**, not an artifact of four points.

Same recipe: model-free **z-rule** = arbitrage score; regress each agent's returns on a **long-basket
factor** to isolate **alpha** (skill) from **beta** (directional ride); reward = **`dsr`**. Reuses the
4 `dsr` agents in `models/21_matrix/`; trains only the **7 new pairs** (~70 trainings @ 250k,
resumable). Then regress **alpha-advantage (principled - general)** on the **arbitrage score** across
pairs, with Pearson/Spearman correlations and a bootstrap 95% CI on the slope."""))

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

# 11-pair universe (cointegration spectrum); the 4 with existing nb21 dsr agents + 7 new.
PAIRS = {'V/MA': ('V', 'MA'), 'XOM/CVX': ('XOM', 'CVX'), 'KO/PEP': ('KO', 'PEP'), 'PSX/MPC': ('PSX', 'MPC'),
         'COP/EOG': ('COP', 'EOG'), 'GS/MS': ('GS', 'MS'), 'HD/LOW': ('HD', 'LOW'), 'JPM/BAC': ('JPM', 'BAC'),
         'LMT/NOC': ('LMT', 'NOC'), 'MCD/YUM': ('MCD', 'YUM'), 'PG/CL': ('PG', 'CL')}
CONSTRAINTS = {'general_partial': 'polar_partial', 'principled_partial': 'hedged_partial'}
REWARD = 'dsr'
BETA_HAT, BETA_HALFLIFE, OLS_WINDOW = 'rolling_ols', 250.0, 126
TC_BPS, RF = 0.0, 0.05
N_ENVS = 8                                     # drop to 4 if the machine has < 8 cores
SEEDS = [0, 1, 2, 3, 4]
BUDGET = 250_000
FOLD_STARTS = ['2023-01-01', '2023-07-01', '2024-01-01', '2024-07-01']
Z_ENTRY, Z_EXIT = 2.0, 0.5
MATRIX = ROOT / 'models' / '21_matrix'         # existing dsr agents (V/MA, XOM/CVX, KO/PEP, PSX/MPC)
DOSE = ROOT / 'models' / '24_dose'; DOSE.mkdir(parents=True, exist_ok=True)   # new pairs trained here
FORCE_RETRAIN = False
rf_step = np.log1p(RF) / 252.0
print(f"{len(PAIRS)} pairs x {len(CONSTRAINTS)} constraints x {len(SEEDS)} seeds, reward={REWARD}")"""))

cells.append(md(r"""## Per-pair calibration + realized-arbitrage score (z-rule)"""))

cells.append(code(r"""def setup_pair(tickers):
    cal = calibrate_pair_dgp(tickers=tickers, start='2018-01-01', end='2022-12-31',
                             zscore_window=252, cache_dir=CACHE, beta_mode='johansen')
    p = YFinanceCointegratedPair(tickers=tickers, start='2018-01-01', end='2022-12-31',
                                 zscore_window=252, cache_dir=CACHE); p.reset()
    la = np.asarray(p._features['log_a']); lb = np.asarray(p._features['log_b']); bw = min(504, la.size // 2)
    betas = [float(np.polyfit(lb[i:i + bw], la[i:i + bw], 1)[0]) for i in range(0, la.size - bw + 1, 21)]
    beta_drift = float(np.clip(round(np.std(betas) / abs(cal['beta']), 2), 0.05, 0.5))
    hl = float(cal['half_life']); zw = int(np.clip(round(4 * hl), 21, 252))
    ep = int(max(252, round(12 * hl))); warm = max(0, OLS_WINDOW - zw)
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
arb = {pn: float(np.nanmean([zrule_sharpe(specs[pn], *win(specs[pn], st)) for st in FOLD_STARTS])) for pn in PAIRS}
_t = pd.DataFrame({pn: {'half_life': f"{specs[pn]['hl']:.0f}d", 'beta': f"{specs[pn]['beta']:.2f}",
                        'ZW': specs[pn]['zw'], 'EP': specs[pn]['ep'], 'arb': round(arb[pn], 2)} for pn in PAIRS}).T
print(_t.sort_values('arb', ascending=False).to_string())"""))

cells.append(md(r"""## Builders + train the 7 new pairs (reuse the 4 nb21 dsr agents; resumable)"""))

cells.append(code(r"""def train_factory(spec, translator, seed):
    return make_pair_env_factory(
        source='synthetic', cal=spec['cal'], tickers=spec['tickers'], start='2018-01-01', end='2022-12-31',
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
    a, b = PAIRS[pn]; name = f"{a}_{b}__{cname}__{REWARD}__s{seed}"
    m = MATRIX / name
    return m if m.with_suffix('.zip').exists() else DOSE / name


_t0 = time.time(); _done = 0; _trained = 0
_N = len(PAIRS) * len(CONSTRAINTS) * len(SEEDS)
for pn in PAIRS:
    spec = specs[pn]
    for cname, tr in CONSTRAINTS.items():
        for seed in SEEDS:
            _done += 1
            stem = stem_of(pn, cname, seed)
            if stem.with_suffix('.zip').exists() and not FORCE_RETRAIN:
                continue
            agent = make_ppo(train_factory(spec, tr, seed), seed)
            agent.learn(total_timesteps=BUDGET); agent.save(str(stem)); agent.close(); _trained += 1
            print(f"[{_done}/{_N}] {stem.name:<40} ({(time.time() - _t0) / 60:.1f} min, {_trained} trained)", flush=True)
print(f"train complete: {_trained} trained this run, {_N - _trained} reused/cached")"""))

cells.append(md(r"""## Beta-adjusted alpha per (pair, constraint)"""))

cells.append(code(r"""def roll_basket(stem, fac, max_steps=400):
    model = PPO.load(str(stem.with_suffix('.zip')), device='cpu')
    vn = VecNormalize.load(str(stem.with_suffix('.vecnorm.pkl')), DummyVecEnv([fac])); vn.training = False
    env = fac(); obs, _ = env.reset(seed=0); pnl = []; bask = []
    for _ in range(max_steps):
        a, _ = model.predict(vn.normalize_obs(np.asarray(obs, np.float32)), deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        pnl.append(float(info['risky_pnl']) + float(info.get('cash_pnl', 0.0)))
        bask.append(float(np.asarray(info['asset_returns'], float).mean()))
        if term or trunc:
            break
    return np.asarray(pnl), np.asarray(bask)


def alpha_sharpe(pn, cname):
    spec = specs[pn]; tr = CONSTRAINTS[cname]; allp, allb = [], []
    for st in FOLD_STARTS:
        fs, fe = win(spec, st); seedp, bk = [], None
        for s in SEEDS:
            pl, bb = roll_basket(stem_of(pn, cname, s), window_factory(spec, tr, fs, fe))
            seedp.append(pl); bk = bb if bk is None else bk
        L = min(min(len(x) for x in seedp), len(bk))
        allp.append(np.mean([x[:L] for x in seedp], 0)); allb.append(bk[:L])
    P = np.concatenate(allp); B = np.concatenate(allb)
    bl, al = np.polyfit(B, P, 1); rsd = (P - (al + bl * B)).std(ddof=1)
    return (float((al - rf_step) / rsd * np.sqrt(252.0)) if rsd > 1e-12 else np.nan), float(bl)


genA = {}; priA = {}; betaG = {}
for pn in PAIRS:
    priA[pn], _ = alpha_sharpe(pn, 'principled_partial')
    genA[pn], betaG[pn] = alpha_sharpe(pn, 'general_partial')
    print(f"alpha {pn}: gen {genA[pn]:+.2f} (beta {betaG[pn]:.2f}) | pri {priA[pn]:+.2f} | arb {arb[pn]:+.2f}", flush=True)
df = pd.DataFrame({pn: {'arb': round(arb[pn], 2), 'gen alpha-Sh': round(genA[pn], 2),
                        'pri alpha-Sh': round(priA[pn], 2), 'advantage': round(priA[pn] - genA[pn], 2),
                        'gen beta': round(betaG[pn], 2)} for pn in PAIRS}).T
print('\n', df.sort_values('arb', ascending=False).to_string())
df.to_csv(DOSE / 'dose_response.csv')"""))

cells.append(md(r"""## Significance: regress alpha on arbitrage across the 11 pairs"""))

cells.append(code(r"""x = np.array([arb[pn] for pn in PAIRS]); pv = np.array([priA[pn] for pn in PAIRS])
av = np.array([priA[pn] - genA[pn] for pn in PAIRS]); m = np.isfinite(x) & np.isfinite(av)


def report(y, name):
    pr, pp = stats.pearsonr(x[m], y[m]); sr, sp = stats.spearmanr(x[m], y[m])
    sl = np.polyfit(x[m], y[m], 1)[0]
    boot = []
    rng = np.random.default_rng(0); idx = np.where(m)[0]
    for _ in range(5000):
        b = rng.choice(idx, size=idx.size, replace=True)
        if np.ptp(x[b]) > 1e-9:
            boot.append(np.polyfit(x[b], y[b], 1)[0])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{name:<22} slope={sl:+.2f} [95% CI {lo:+.2f},{hi:+.2f}]  Pearson r={pr:+.2f} (p={pp:.3f})  "
          f"Spearman rho={sr:+.2f} (p={sp:.3f})  n={int(m.sum())}")
    return sl


print("Does beta-adjusted alpha scale with realized arbitrage?\n")
s1 = report(pv, 'principled alpha')
s2 = report(av, 'alpha-advantage')

fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for k, (y, sl, ttl) in enumerate([(pv, s1, 'principled alpha-Sharpe'), (av, s2, 'alpha-advantage (pri-gen)')]):
    ax[k].scatter(x[m], y[m], s=55, c='#ff7f0e', zorder=3)
    for pn in PAIRS:
        if np.isfinite(arb[pn]):
            ax[k].annotate(pn, (arb[pn], (priA[pn] if k == 0 else priA[pn] - genA[pn])), fontsize=6,
                           xytext=(3, 3), textcoords='offset points')
    xs = np.linspace(x[m].min(), x[m].max(), 50); b0 = np.polyfit(x[m], y[m], 1)
    ax[k].plot(xs, b0[0] * xs + b0[1], color='grey', lw=1.2, ls='--')
    ax[k].axhline(0, color='grey', lw=0.5); ax[k].axvline(0, color='grey', lw=0.5)
    ax[k].set_xlabel('realized arbitrage (z-rule OOS Sharpe)'); ax[k].set_ylabel(ttl); ax[k].set_title(ttl)
fig.suptitle(f'Dose-response across {int(m.sum())} pairs (reward={REWARD})', fontsize=11)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Verdict

If the slope's bootstrap CI excludes 0 (and Pearson/Spearman p < 0.05), the thesis is **confirmed**:
the constraint's beta-adjusted alpha scales significantly with available arbitrage — the unconstrained
agent is pure beta, the constrained agent converts arbitrage into market-neutral alpha. If the CI
includes 0, it stays **suggestive** (the n=4 shape didn't generalize / too noisy) and we'd look at more
pairs, finer windows, or whether the arbitrage measure needs work. Spearman is the robust read (less
sensitive to the KO/PEP-style breakdown outliers)."""))

write_nb(Path(__file__).resolve().parent / "24_dose_response_significance.ipynb", cells)
print("wrote 24_dose_response_significance.ipynb")
