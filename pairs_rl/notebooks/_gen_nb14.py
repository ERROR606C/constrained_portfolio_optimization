"""Generator for 14_data_generation.ipynb.

A proper, look-ahead-free data-generation protocol:
  1. Cointegration diagnostics on the calibration window only (<= 2022): Engle-Granger,
     Johansen trace, ADF on the spread, mean-reversion half-life, Hurst, and beta
     stability across sub-windows.
  2. Extract the DGP parameters (calibrate_pair_dgp, single Johansen beta).
  3. Assess fidelity: generate synthetic realisations from the calibrated parameters
     and compare their spread / increment / leg statistics to the real ones.

Two pairs: PSX/MPC (refiners) and MCD/YUM (fast food). All tests stop at 2022-12-31,
before any out-of-sample trading window.

Run:  python -m pairs_rl.notebooks._gen_nb14
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

cells = []

cells.append(md(r"""# 14 - Proper data generation: diagnose, calibrate, validate

A statistically grounded replacement for the hand-wavy calibration. Everything below
uses **only the calibration window (2018-2022)** -- before any out-of-sample trading --
so the assessment of whether a tradeable signal exists is **look-ahead-free**.

For each candidate pair we:
1. **Diagnose cointegration** -- Engle-Granger and Johansen tests, ADF on the spread,
   the mean-reversion half-life, the Hurst exponent, and the stability of the Johansen
   beta across sub-windows. A pair only earns an OU mean-reversion model if it actually
   passes (unit-root rejected, Hurst < 0.5).
2. **Extract the DGP parameters** with a single, consistent Johansen hedge ratio for
   both the spread definition and the agent's hedge.
3. **Assess fidelity** -- draw synthetic realisations from the calibrated parameters and
   check that the synthetic spread reproduces the real spread's stationarity, half-life,
   Hurst, volatility, fat tails (kurtosis), and volatility clustering.

Pairs: **PSX/MPC** (refiners) and **MCD/YUM** (fast food)."""))

cells.append(code(r"""%load_ext autoreload
%autoreload 2

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kurtosis
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

ROOT = Path.cwd()
while ROOT.name and not (ROOT / 'pairs_rl').is_dir():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CACHE = ROOT / '.cache' / 'pairs_rl'

from pairs_rl.data import calibrate_pair_dgp, YFinanceCointegratedPair
from pairs_rl.data.synthetic_pair import simulate_pair

# --- config: calibration window ends 2022, before any OOS test ---
# A cointegration-strength spectrum: robust (V/MA), regime-dependent (XOM/CVX),
# full-sample-only/fragile (KO/PEP), and a non-cointegrated control (PSX/MPC).
PAIRS = {'V/MA': ('V', 'MA'), 'XOM/CVX': ('XOM', 'CVX'),
         'KO/PEP': ('KO', 'PEP'), 'PSX/MPC': ('PSX', 'MPC')}
TRAIN_START, TRAIN_END = '2018-01-01', '2022-12-31'
ZSCORE_WINDOW = 252      # one trading year (only affects z/vol, not the tests below)
T_DF = 6.0               # fallback Student-t dof (calibration now fits t_df per pair)
N_SYNTH = 60             # synthetic realisations for the fidelity check


def adf_p(s):
    s = np.asarray(s, float); s = s[np.isfinite(s)]
    return float(adfuller(s, autolag='AIC')[1]) if s.size >= 20 else float('nan')


def half_life(s):
    s = pd.Series(np.asarray(s, float)).dropna()
    ds, sl = s.diff().dropna(), s.shift(1).dropna()
    idx = ds.index.intersection(sl.index)
    if idx.size < 10:
        return float('nan')
    b = float(np.polyfit(sl.loc[idx].to_numpy(), ds.loc[idx].to_numpy(), 1)[0])
    phi = 1.0 + b
    return float(-np.log(2) / np.log(phi)) if 0 < phi < 1 else float('nan')


def hurst(s):
    s = np.asarray(s, float); s = s[np.isfinite(s)]
    if s.size < 40:
        return float('nan')
    lags = list(range(2, 20))
    tau = np.array([np.std(s[l:] - s[:-l]) for l in lags])
    return float(np.polyfit(np.log(lags), np.log(tau), 1)[0]) if np.all(tau > 0) else float('nan')


def vol_cluster(x, lag=1):
    # autocorrelation of squared increments: a positive value = volatility clustering
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    x2 = (x - x.mean()) ** 2
    if x2.size < lag + 5 or x2.std() < 1e-18:
        return float('nan')
    return float(np.corrcoef(x2[:-lag], x2[lag:])[0, 1])


def load_real(tickers):
    pair = YFinanceCointegratedPair(tickers=tickers, start=TRAIN_START, end=TRAIN_END,
                                    zscore_window=ZSCORE_WINDOW, cache_dir=CACHE)
    pair.reset()
    f = pair._features
    return dict(beta=float(pair.beta),
                spread=np.asarray(f['spread'], float),
                log_a=np.asarray(f['log_a'], float),
                log_b=np.asarray(f['log_b'], float))

print('config ok; pairs:', list(PAIRS))"""))

cells.append(md(r"""## 1. Cointegration diagnostics (calibration window, 2018-2022)

* **Engle-Granger** `coint` p-value: $H_0$ = no cointegration; small $p$ rejects it.
* **Johansen trace** (rank $r{=}0$): trace statistic vs the 95% critical value; exceeding
  it rejects "no cointegrating vector".
* **ADF on the spread**: small $p$ = the spread is stationary (mean-reverting).
* **Half-life** of reversion and **Hurst** exponent (<0.5 = mean-reverting).

A pair is flagged \"cointegrated\" only if EG and ADF reject at 5% and Hurst < 0.5."""))

cells.append(code(r"""def johansen_trace(log_a, log_b):
    res = coint_johansen(np.column_stack([log_a, log_b]), det_order=0, k_ar_diff=1)
    return float(res.lr1[0]), float(res.cvt[0, 1])   # trace stat (r=0), 95% crit


reals, diag = {}, {}
for name, tk in PAIRS.items():
    r = load_real(tk); reals[name] = r
    s, la, lb = r['spread'], r['log_a'], r['log_b']
    eg_p = float(coint(la, lb)[1])
    tr, cr = johansen_trace(la, lb)
    a_p, hl, hu = adf_p(s), half_life(s), hurst(s)
    coint_ok = (eg_p < 0.05) and (a_p < 0.05) and (hu < 0.5)
    diag[name] = {'beta (Joh.)': r['beta'], 'EG p': eg_p,
                  'Joh. trace': tr, 'Joh. 95%': cr, 'Joh. rejects': tr > cr,
                  'ADF p (spread)': a_p, 'half-life (d)': hl, 'Hurst': hu,
                  'n': int(s.size), 'cointegrated': coint_ok}
diag_df = pd.DataFrame(diag).T
print('=== cointegration diagnostics (2018-2022, look-ahead-free) ===')
print(diag_df.to_string())"""))

cells.append(code(r"""# beta stability: refit the Johansen hedge ratio on expanding sub-windows
from pairs_rl.data.yahoo_pair import fit_johansen_beta

fig, ax = plt.subplots(1, len(PAIRS), figsize=(6.5 * len(PAIRS), 4), squeeze=False)
for j, (name, r) in enumerate(reals.items()):
    la, lb = r['log_a'], r['log_b']
    n = la.size
    pts = range(252, n, 21)   # monthly, after a 1y minimum window
    betas = [fit_johansen_beta(la[:k], lb[:k]) for k in pts]
    ax[0][j].plot(list(pts), betas, marker='.')
    ax[0][j].axhline(r['beta'], color='grey', ls='--', label=f"full-window {r['beta']:.3f}")
    ax[0][j].set_title(f"{name}: expanding-window Johansen beta")
    ax[0][j].set_xlabel('trading days in window'); ax[0][j].legend(fontsize=8)
    print(f"{name}: beta range [{min(betas):.3f}, {max(betas):.3f}], "
          f"std {np.std(betas):.3f}")
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""### Hedge-ratio estimator: Johansen vs OLS

Does the choice of estimator change the conclusion? We compare the **Johansen**
eigenvector to the **OLS** cointegrating regression in levels (both directions,
`log_a~log_b` and `log_b~log_a`) and to the **returns** OLS hedge, and report the
stationarity of each resulting spread. Johansen finds the *most-stationary* linear
combination and is symmetric in the two legs; OLS-levels minimises residual variance
in one direction, so it is sensitive to which series is the regressand."""))

cells.append(code(r"""from pairs_rl.data.yahoo_pair import fit_johansen_beta

def beta_diag(la, lb, b):
    s = la - b * lb
    return {'beta': b, 'ADF p': adf_p(s), 'half-life (d)': half_life(s), 'Hurst': hurst(s)}

for name, r in reals.items():
    la, lb = r['log_a'], r['log_b']
    ra, rb = np.diff(la), np.diff(lb)
    est = {'Johansen':         fit_johansen_beta(la, lb),
           'OLS levels a~b':   float(np.polyfit(lb, la, 1)[0]),
           'OLS levels b~a':   1.0 / float(np.polyfit(la, lb, 1)[0]),
           'OLS returns':      float(np.dot(ra, rb) / np.dot(rb, rb))}
    tbl = pd.DataFrame({k: beta_diag(la, lb, b) for k, b in est.items()}).T
    print(f"\n=== {name}: hedge-ratio estimator vs spread stationarity ===")
    print(tbl.round(3).to_string())"""))

cells.append(md(r"""## 1b. Scan a candidate universe

Neither hand-picked pair clears the *formal* tests, so we screen a list of same-sector,
economically linked candidates through the identical gate (downloads each on first run).
A pair **PASSES** only if Engle-Granger rejects (p<0.05) **and** the Johansen trace clears
its 95% critical value **and** Hurst < 0.5 -- i.e. cointegration is established by the
proper tests, not just a favorable ADF on the fitted spread. We also report the
expanding-window β stability (low = a reliable hedge ratio). Promote any passing pair into
`PAIRS` at the top and re-run sections 2-3 to calibrate it."""))

cells.append(code(r"""from pairs_rl.data.yahoo_pair import fit_johansen_beta

# Same-sector / economically linked candidates. Edit freely.
CANDIDATES = [
    ('KO', 'PEP'), ('V', 'MA'), ('HD', 'LOW'), ('JPM', 'BAC'), ('GS', 'MS'),
    ('XOM', 'CVX'), ('COP', 'EOG'), ('MCD', 'YUM'), ('WMT', 'TGT'),
    ('UPS', 'FDX'), ('VZ', 'T'), ('LMT', 'NOC'), ('PG', 'CL'), ('PSX', 'MPC'),
]


def beta_std_expanding(la, lb, step=63):
    pts = list(range(252, la.size, step))
    if len(pts) < 2:
        return float('nan')
    return float(np.std([fit_johansen_beta(la[:k], lb[:k]) for k in pts]))


scan_rows = {}
for ta, tb in CANDIDATES:
    name = f'{ta}/{tb}'
    try:
        r = load_real((ta, tb))
        s, la, lb = r['spread'], r['log_a'], r['log_b']
        tr, cr = johansen_trace(la, lb)
        eg, a_p, hu = float(coint(la, lb)[1]), adf_p(s), hurst(s)
        scan_rows[name] = {'beta': r['beta'], 'EG p': eg, 'Joh trace': tr,
                           'Joh>crit': bool(tr > cr), 'ADF p': a_p,
                           'half-life': half_life(s), 'Hurst': hu,
                           'beta std': beta_std_expanding(la, lb),
                           'PASS': bool((eg < 0.05) and (tr > cr) and (hu < 0.5))}
    except Exception as e:
        print(f"skip {name}: {type(e).__name__}: {e}", flush=True)

scan_df = pd.DataFrame(scan_rows).T
for c in ['beta', 'EG p', 'Joh trace', 'ADF p', 'half-life', 'Hurst', 'beta std']:
    scan_df[c] = scan_df[c].astype(float)
scan_df = scan_df.sort_values('EG p')
print('=== candidate scan (2018-2022): ranked by Engle-Granger p ===')
print(scan_df.round(3).to_string())
winners = list(scan_df.index[scan_df['PASS'] == True])
print(f"\nPASS the formal gate: {winners if winners else 'none'}")"""))

cells.append(md(r"""## 1c. Rolling-window cointegration (does the relationship hold over time?)

The full-sample test gives one verdict; sliding it asks whether the tether is *stable*.
For each candidate we slide a window (default 504 ≈ 2y and 756 ≈ 3y, step 42d), refit the
Johansen β in-window, and record (i) whether the Johansen trace clears its 95% critical
value and (ii) whether the spread's ADF rejects. The headline is the **fraction of windows
that are cointegrated** -- a pair that holds in most windows with a stable β is robust;
one that passes the full sample but only a few windows is fragile.

**Read it descriptively, not inferentially:** overlapping windows share ~95% of their data
so the series are heavily autocorrelated (the percentages are not independent tests), and a
2-3y window has limited power against a slow-reverting spread (so expect more failures than
the full-sample test purely from short samples). The COVID break (early 2020) sits mid-window
and will show up as a regime in any window spanning it."""))

cells.append(code(r"""ROLL_STEP = 42
ROLL_WINDOWS = [504, 756]   # ~2y and ~3y; shorter = more time-resolution, less power


def _frac(mask):
    mask = np.asarray(mask, bool)
    return float(100.0 * mask.mean()) if mask.size else float('nan')


def rolling_coint(la, lb, W, step):
    ends, trace, crit, betas, adfs, hls = [], [], [], [], [], []
    for i in range(0, la.size - W + 1, step):
        a, b = la[i:i + W], lb[i:i + W]
        tr, cr = johansen_trace(a, b)
        bw = fit_johansen_beta(a, b)
        sw = a - bw * b
        ends.append(i + W); trace.append(tr); crit.append(cr)
        betas.append(bw); adfs.append(adf_p(sw)); hls.append(half_life(sw))
    return {k: np.asarray(v) for k, v in
            dict(ends=ends, trace=trace, crit=crit, beta=betas, adf=adfs, hl=hls).items()}


roll, roll_rows = {}, {}
for ta, tb in CANDIDATES:
    name = f'{ta}/{tb}'
    try:
        r = load_real((ta, tb)); la, lb = r['log_a'], r['log_b']
        roll[name] = {}
        row = {}
        for W in ROLL_WINDOWS:
            res = rolling_coint(la, lb, W, ROLL_STEP)
            roll[name][W] = res
            row[f'%coint W{W}'] = _frac(res['trace'] > res['crit'])
            row[f'%ADF W{W}'] = _frac(res['adf'] < 0.05)
        big = roll[name][max(ROLL_WINDOWS)]
        row['beta std'] = float(np.std(big['beta'])) if big['beta'].size else float('nan')
        row['hl med'] = float(np.nanmedian(big['hl'])) if big['hl'].size else float('nan')
        roll_rows[name] = row
    except Exception as e:
        print(f"skip {name}: {type(e).__name__}: {e}", flush=True)

roll_df = pd.DataFrame(roll_rows).T
sortcol = f'%coint W{max(ROLL_WINDOWS)}'
roll_df = roll_df.sort_values(sortcol, ascending=False)
print(f'=== rolling-window cointegration (2018-2022, step {ROLL_STEP}d) ===')
print('   %coint = windows whose Johansen trace clears 95%; %ADF = windows ADF rejects at 5%')
print(roll_df.round(1).to_string())"""))

cells.append(code(r"""# trajectories at the longer window: Johansen trace vs crit (blue) and beta (red)
Wp = max(ROLL_WINDOWS)
names = list(roll_df.index)
ncols = 3
nrows = int(np.ceil(len(names) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.1 * nrows), squeeze=False)
for k, name in enumerate(names):
    ax = axes[k // ncols][k % ncols]; res = roll[name][Wp]; x = res['ends']
    ax.plot(x, res['trace'], 'b-o', ms=3, label='Joh trace')
    ax.plot(x, res['crit'], 'b--', lw=0.8, label='95% crit')
    ax.set_title(name, fontsize=10); ax.tick_params(labelsize=7)
    ax2 = ax.twinx(); ax2.plot(x, res['beta'], 'r-', alpha=0.6)
    ax2.tick_params(labelsize=7, colors='r')
    if k == 0:
        ax.legend(fontsize=7, loc='upper left')
for k in range(len(names), nrows * ncols):
    axes[k // ncols][k % ncols].axis('off')
fig.suptitle(f'Rolling Johansen trace (blue, vs dashed 95% crit) and beta (red), '
             f'window={Wp}d, step={ROLL_STEP}d', fontsize=12)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""### Cointegration-strength score

One ranking that combines the full-sample tests with the rolling stability. Each pair gets
four interpretable 0-1 sub-scores -- **eg** (Engle-Granger rejection), **joh** (Johansen
trace relative to its 95% critical value), **roll** (fraction of 3y windows cointegrated),
**beta** (rolling β stability) -- and their equal-weighted mean is the strength. Keep the
components in view: a pair can land mid-table either by being *full-sample-decent but
fragile* (high eg/joh, low roll) or *regime-dependent* (low eg, high roll), and the score
alone can't tell those apart -- the columns can."""))

cells.append(code(r"""# combine full-sample (scan_df) and rolling (roll_df) into one strength score
JOH_CRIT95 = 15.4943   # Johansen trace 95% crit (r=0, 2 vars, det_order=0): constant here
common = scan_df.index.intersection(roll_df.index)
S = pd.DataFrame(index=common)
S['eg']   = (1 - np.minimum(scan_df.loc[common, 'EG p'].astype(float) / 0.10, 1.0)).clip(0, 1)
S['joh']  = np.clip(scan_df.loc[common, 'Joh trace'].astype(float) / JOH_CRIT95, 0, 2) / 2.0
S['roll'] = roll_df.loc[common, '%coint W756'].astype(float) / 100.0
S['beta'] = np.exp(-roll_df.loc[common, 'beta std'].astype(float))
S['strength'] = S[['eg', 'joh', 'roll', 'beta']].mean(axis=1)
S['Hurst'] = scan_df.loc[common, 'Hurst'].astype(float)
S['hl med'] = roll_df.loc[common, 'hl med'].astype(float)
S = S.sort_values('strength', ascending=False)
print('=== cointegration-strength score (0-1; mean of eg/joh/roll/beta sub-scores) ===')
print(S.round(3).to_string())
print(f"\nstudy spectrum: {[p for p in PAIRS]}")"""))

cells.append(md(r"""## 2. Extract the DGP parameters

We calibrate with a single **Johansen** hedge ratio (`beta_mode='johansen'`) used for
both the spread definition and the agent's hedge -- no levels/returns split. The OU
spread parameters ($\phi$, half-life, $\theta$, shock scale) and the regime parameters
(calm vol, turbulent multiplier, transition rates, reversion damping) are read off the
2018-2022 window."""))

cells.append(code(r"""KEYS = ['beta', 'beta_johansen', 'phi', 'half_life', 'theta', 'resid_std',
        'sigma_b', 'drift_b', 'vol_mult', 't_df', 'p_enter', 'p_exit', 'revert_damp', 'n']
cals = {}
for name, tk in PAIRS.items():
    cals[name] = calibrate_pair_dgp(tickers=tk, start=TRAIN_START, end=TRAIN_END,
                                    zscore_window=ZSCORE_WINDOW, cache_dir=CACHE,
                                    beta_mode='johansen')
param_df = pd.DataFrame({name: {k: cal[k] for k in KEYS} for name, cal in cals.items()})
print('=== extracted DGP parameters (Johansen beta) ===')
print(param_df.round(4).to_string())"""))

cells.append(md(r"""## 3. Fidelity assessment

For each pair we draw `N_SYNTH` realisations from the calibrated parameters
(`randomize=False`, so the central DGP, not the training-time domain randomisation) at
the real length, and compare to the real series on:

* **spread level** -- ADF $p$, half-life, Hurst, std (does the synthetic revert like the
  real spread?);
* **spread increments** -- std, **tail-crossing frequency** (% of days beyond 3σ/5σ; the
  primary fat-tail check -- a count, so far lower sampling variance than a 4th moment;
  Gaussian ≈ 0.27% at 3σ), **vol-clustering** (lag-1 autocorrelation of squared
  increments), and excess kurtosis kept only as a *secondary descriptive*;
* **driver leg** -- tail-crossing frequency and excess kurtosis of leg-B returns.

$\phi$ and the shock scale are fit directly, so half-life should match almost by
construction; the informative checks are the **tails and volatility clustering**. Note
kurtosis is a 4th-moment statistic with huge sampling variance (its synth sd is often as
large as its mean), so we grade tails on the **crossing frequencies** and treat kurtosis
as descriptive only."""))

cells.append(code(r"""def tail_freq(x, k):
    # % of observations beyond k std-devs (Gaussian: 0.27% at 3sd, ~6e-5% at 5sd)
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if x.size < 8 or x.std() < 1e-18:
        return float('nan')
    return float(100.0 * np.mean(np.abs((x - x.mean()) / x.std()) > k))


def series_stats(spread, log_b):
    dspr, dlb = np.diff(spread), np.diff(log_b)
    return {'ADF p': adf_p(spread), 'half-life (d)': half_life(spread),
            'Hurst': hurst(spread), 'spread std': float(np.std(spread)),
            'd-spread std': float(np.std(dspr)),
            'd >3sd %': tail_freq(dspr, 3), 'd >5sd %': tail_freq(dspr, 5),
            'legB >3sd %': tail_freq(dlb, 3), 'vol-cluster': vol_cluster(dspr),
            'd-spread kurt': float(kurtosis(dspr)), 'leg-B kurt': float(kurtosis(dlb))}


fidelity = {}
for name, cal in cals.items():
    r = reals[name]
    real_row = series_stats(r['spread'], r['log_b'])
    syn = []
    for k in range(N_SYNTH):
        rng = np.random.default_rng(1000 + k)
        sim = simulate_pair(rng, cal, randomize=False, fat_tails=True,
                            t_df=cal.get('t_df', T_DF), n=int(cal['n']))
        syn.append(series_stats(sim['spread'], sim['log_b']))
    syn_df = pd.DataFrame(syn)
    tbl = pd.DataFrame({'real': real_row,
                        'synth (mean)': syn_df.mean(),
                        'synth (sd)': syn_df.std(ddof=1)})
    fidelity[name] = tbl
    print(f"\n=== fidelity: {name} (real vs {N_SYNTH} synthetic realisations) ===")
    print(tbl.round(3).to_string())"""))

cells.append(code(r"""# visual fidelity: spread paths, increment tails, volatility clustering
for name, cal in cals.items():
    r = reals[name]
    rng = np.random.default_rng(0)
    sims = [simulate_pair(rng, cal, randomize=False, fat_tails=True,
                          t_df=cal.get('t_df', T_DF), n=int(cal['n'])) for _ in range(3)]
    fig, ax = plt.subplots(1, 3, figsize=(19, 4.3))
    # (a) spread paths (de-meaned)
    ax[0].plot(r['spread'] - r['spread'].mean(), color='k', lw=1.4, label='real')
    for i, sim in enumerate(sims):
        ax[0].plot(sim['spread'] - sim['spread'].mean(), alpha=0.6, lw=0.9,
                   label=f'synth {i+1}')
    ax[0].set_title(f'{name}: spread (de-meaned)'); ax[0].set_xlabel('day')
    ax[0].legend(fontsize=8)
    # (b) increment distribution (log-y to expose tails)
    real_d = np.diff(r['spread'])
    syn_d = np.concatenate([np.diff(s['spread']) for s in sims])
    lo, hi = np.percentile(np.concatenate([real_d, syn_d]), [0.5, 99.5])
    bins = np.linspace(lo, hi, 60)
    ax[1].hist(real_d, bins=bins, density=True, histtype='step', color='k', label='real')
    ax[1].hist(syn_d, bins=bins, density=True, histtype='step', color='C1', label='synth')
    ax[1].set_yscale('log'); ax[1].set_title(f'{name}: spread increments'); ax[1].legend(fontsize=8)
    # (c) volatility clustering: ACF of squared increments
    def acf2(x, L=20):
        x2 = (x - x.mean()) ** 2
        return [float(np.corrcoef(x2[:-k], x2[k:])[0, 1]) for k in range(1, L + 1)]
    ax[2].plot(range(1, 21), acf2(real_d), 'k-o', ms=3, label='real')
    ax[2].plot(range(1, 21), acf2(syn_d[:real_d.size]), 'C1-s', ms=3, label='synth')
    ax[2].axhline(0, color='grey', lw=0.6); ax[2].set_title(f'{name}: ACF of squared increments')
    ax[2].set_xlabel('lag'); ax[2].legend(fontsize=8)
    fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Visual confirmation: example episodes

A qualitative check that synthetic paths *look like* the real pair. **Top:** the spread over
a 252-day episode (standardized), real vs three fresh synthetic draws -- the reversion
texture and excursion sizes should be comparable. **Bottom:** the two leg prices (normalized
to 100), real vs one synthetic realization -- the legs should drift *together*
(cointegrated) with the gap between them staying bounded rather than wandering apart."""))

cells.append(code(r"""EP_LEN = 252
fig, axes = plt.subplots(2, 2, figsize=(15, 8))
for ax, name in zip(axes.ravel(), cals):
    rs = reals[name]['spread']
    i0 = max(0, (rs.size - EP_LEN) // 2)
    re = rs[i0:i0 + EP_LEN]; re = (re - re.mean()) / re.std()
    ax.plot(re, color='k', lw=1.7, label='real', zorder=3)
    for j in range(3):
        sim = simulate_pair(np.random.default_rng(100 + j), cals[name], randomize=False,
                            fat_tails=True, t_df=cals[name].get('t_df', T_DF),
                            n=int(cals[name]['n']))
        ss = sim['spread'][:EP_LEN]; ss = (ss - ss.mean()) / ss.std()
        ax.plot(ss, alpha=0.6, lw=0.9, label=f'synth {j + 1}')
    ax.axhline(0, color='grey', lw=0.5)
    ax.set_title(f'{name}: spread episode (standardized, {EP_LEN}d)', fontsize=10)
    ax.set_xlabel('day'); ax.legend(fontsize=7)
fig.suptitle('Spread episodes: real vs synthetic', fontsize=13)
fig.tight_layout(); plt.show()"""))

cells.append(code(r"""fig, axes = plt.subplots(2, 2, figsize=(15, 8))
for ax, name in zip(axes.ravel(), cals):
    ta, tb = PAIRS[name]; r = reals[name]
    la, lb = np.exp(r['log_a']), np.exp(r['log_b'])
    ax.plot(100 * la / la[0], 'k-', lw=1.4, label=f'{ta} real')
    ax.plot(100 * lb / lb[0], color='dimgray', lw=1.4, label=f'{tb} real')
    sim = simulate_pair(np.random.default_rng(7), cals[name], randomize=False,
                        fat_tails=True, t_df=cals[name].get('t_df', T_DF), n=int(cals[name]['n']))
    sa, sb = np.exp(sim['log_a']), np.exp(sim['log_b'])
    ax.plot(100 * sa / sa[0], 'C0--', lw=1.0, label=f'{ta} synth')
    ax.plot(100 * sb / sb[0], 'C1--', lw=1.0, label=f'{tb} synth')
    ax.set_title(f'{name}: leg prices (norm. to 100)', fontsize=10); ax.legend(fontsize=7)
fig.suptitle('Leg price paths: real vs one synthetic realization', fontsize=13)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## Summary

Read the diagnostics table (1) to decide which pairs carry a genuine, look-ahead-free
mean-reversion signal: a pair is suitable for the market-neutral study only if EG and
ADF reject and Hurst < 0.5. The parameter table (2) records exactly what the simulator
is built from, and the fidelity tables/plots (3) confirm whether the calibrated DGP
reproduces the real spread's reversion **and** its fat tails / volatility clustering.
Pairs that fail (1) are kept only as a non-cointegrated contrast, not as a basis for
claims about statistical-arbitrage performance."""))

write_nb(Path(__file__).resolve().parent / "14_data_generation.ipynb", cells)
print("wrote 14_data_generation.ipynb")
