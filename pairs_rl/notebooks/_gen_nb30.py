"""Generator for 30_sim_vs_real_2019.ipynb -- a quick visual sanity check of the synthetic DGP.

Calibrate the V/MA DGP on 2015-2018 (the budget-sweep window), then compare a *simulated* 2019 against
the *real* 2019: spread, spread z-score, and the leg-return distribution, plus a small moment-matching
table (spread vol, z-range, return vol, excess kurtosis, AR(1) half-life). The simulated and real paths
are NOT expected to line up point-by-point (different randomness) -- the check is distributional: does
the calibrated process reproduce the reversion speed, volatility, z-range and tail heaviness of the real
pair?

Run:  python _gen_nb30.py   (from pairs_rl/notebooks/)
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

INTRO = r"""# 30 - Simulated vs real data: does the calibrated DGP look like 2019 V/MA?

A quick visual check of the synthetic data generator. We calibrate the V/MA DGP on **2015-2018** (the
window used for the budget sweep) and compare a **simulated 2019** against the **real 2019**:

* the **spread** (demeaned) and its **z-score**,
* the **leg-return distribution**,
* a **moment-matching table** (spread vol, z-range, return vol, excess kurtosis, AR(1) half-life).

The paths are not expected to overlap point-by-point -- the randomness is independent. The question is
whether the calibrated process reproduces the **character** of the real series: reversion speed,
volatility, z-score range, and tail heaviness. Several simulated draws are overlaid to show the DGP's
natural spread around the single real realisation."""

CONFIG = r"""%load_ext autoreload
%autoreload 2

import sys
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

from pairs_rl.data import calibrate_pair_dgp, simulate_pair, YFinanceCointegratedPair

PAIR, TICKERS = 'V/MA', ('V', 'MA')
CAL_START, CAL_END = '2015-01-01', '2018-12-31'      # calibrate on 2015-2018
REAL_START, REAL_END = '2018-06-01', '2020-01-01'    # fetch with a lead so the z-score is warm by 2019
N = 252                                              # ~one trading year (2019); take the last N rows = 2019
K = 8                                                # simulated draws to overlay
FIGDIR = ROOT / 'pairs_rl' / 'notebooks' / 'figs'; FIGDIR.mkdir(parents=True, exist_ok=True)

cal = calibrate_pair_dgp(tickers=TICKERS, start=CAL_START, end=CAL_END,
                         zscore_window=252, cache_dir=CACHE, beta_mode='johansen')
BETA = float(cal['beta']); HL = float(cal['half_life'])
ZW = int(np.clip(round(4 * HL), 21, 252))
print(f"{PAIR} calibrated {CAL_START[:4]}-{CAL_END[:4]}: beta={BETA:.3f}  half-life={HL:.1f}d  "
      f"t_df={cal['t_df']:.2f}  vol_mult={cal['vol_mult']:.2f}  z-window={ZW}")"""

HELPERS = r"""def rollz(s, zw):                         # causal rolling z-score (same recipe as the env)
    s = np.asarray(s, float); z = np.full(len(s), np.nan)
    for t in range(zw, len(s)):
        w = s[t - zw:t]; z[t] = (s[t] - w.mean()) / (w.std() + 1e-12)
    return z


# --- real 2019: spread = log_a - beta*log_b (same beta as the DGP), z over a trailing window -----------
pr = YFinanceCointegratedPair(tickers=TICKERS, start=REAL_START, end=REAL_END,
                              zscore_window=ZW, cache_dir=CACHE); pr.reset()
la = np.asarray(pr._features['log_a']); lb = np.asarray(pr._features['log_b'])
sp_real = (la - BETA * lb)[-N:]
z_real = rollz(la - BETA * lb, ZW)[-N:]
rb_real = np.diff(lb)[-N:]                 # leg-B daily log returns over the 2019 window


def sim_one(seed):                         # one simulated 2019 (calibrated params, no domain randomization)
    rng = np.random.default_rng(seed)
    sim = simulate_pair(rng, cal, randomize=False, fat_tails=True, t_df=float(cal['t_df']), n=ZW + N)
    s = np.asarray(sim['spread']); lb_s = np.asarray(sim['log_b'])
    return s[-N:], rollz(s, ZW)[-N:], np.diff(lb_s)[-N:]


sims = [sim_one(1000 + i) for i in range(K)]
print(f"real 2019: {len(sp_real)} days  |  {K} simulated draws of {N} days each")"""

PLOT = r"""x = np.arange(N)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))

# (1) spread, demeaned
for s, z, r in sims:
    ax[0].plot(x, s - np.nanmean(s), color='#1f77b4', alpha=0.25, lw=0.9)
ax[0].plot(x, sp_real - np.nanmean(sp_real), color='k', lw=2)
ax[0].plot([], [], color='#1f77b4', lw=1.5, label=f'Simulated ({K} draws)')
ax[0].plot([], [], color='k', lw=2, label='Real 2019')
ax[0].axhline(0, color='grey', lw=0.5); ax[0].set_xlabel('Trading day'); ax[0].set_ylabel('Spread - mean')
ax[0].set_title('Spread (demeaned)'); ax[0].legend(fontsize=8)

# (2) z-score
for s, z, r in sims:
    ax[1].plot(x, z, color='#1f77b4', alpha=0.25, lw=0.9)
ax[1].plot(x, z_real, color='k', lw=2)
for thr in (-2, 2):
    ax[1].axhline(thr, color='red', ls='--', lw=0.8)
ax[1].axhline(0, color='grey', lw=0.5); ax[1].set_xlabel('Trading day'); ax[1].set_ylabel('Spread z-score')
ax[1].set_title('Spread z-score (entry bands at ±2)')

# (3) leg-return distribution
allr = np.concatenate([r for s, z, r in sims])
lo = min(rb_real.min(), allr.min()); hi = max(rb_real.max(), allr.max())
bins = np.linspace(lo, hi, 40)
ax[2].hist(allr, bins=bins, density=True, color='#1f77b4', alpha=0.5, label=f'Simulated ({K} draws)')
ax[2].hist(rb_real, bins=bins, density=True, color='k', histtype='step', lw=2, label='Real 2019')
ax[2].set_xlabel('Daily log return (leg B)'); ax[2].set_ylabel('Density')
ax[2].set_title('Leg-return distribution'); ax[2].legend(fontsize=8)

fig.suptitle(f'{PAIR} -- real 2019 vs DGP simulated (calibrated {CAL_START[:4]}-{CAL_END[:4]})', fontsize=13)
fig.tight_layout(); fig.savefig(FIGDIR / 'nb30_sim_vs_real.pdf', bbox_inches='tight'); plt.show()"""

STOCKS = r"""EP_SEED = 7                               # one representative simulated episode (change for another draw)


def rebase(p):                            # index a price path to 100 at the start of the window
    p = np.asarray(p, float)
    return 100.0 * p / p[0]


A_real = rebase(np.exp(la[-N:])); B_real = rebase(np.exp(lb[-N:]))     # real 2019 two-stock paths
_rng = np.random.default_rng(EP_SEED)                                 # one simulated episode (calibrated params)
_sim = simulate_pair(_rng, cal, randomize=False, fat_tails=True, t_df=float(cal['t_df']), n=ZW + N)
A_sim = rebase(np.exp(np.asarray(_sim['log_a'])[-N:])); B_sim = rebase(np.exp(np.asarray(_sim['log_b'])[-N:]))

x = np.arange(N)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
for a, (PA, PB, ttl) in zip(ax, [(A_real, B_real, 'Real 2019'),
                                 (A_sim, B_sim, f'Simulated episode (seed {EP_SEED})')]):
    a.plot(x, PA, color='#2ca02c', lw=1.8, label=TICKERS[0])
    a.plot(x, PB, color='#1f77b4', lw=1.8, label=TICKERS[1])
    a.axhline(100, color='grey', lw=0.5); a.set_xlabel('Trading day'); a.set_title(ttl); a.legend(fontsize=9)
ax[0].set_ylabel('Price (rebased to 100)')
fig.suptitle(f'{PAIR} two-stock evolution: real 2019 vs a simulated episode '
             f'(calibrated {CAL_START[:4]}-{CAL_END[:4]})', fontsize=13)
fig.tight_layout(); fig.savefig(FIGDIR / 'nb30_stock_paths.pdf', bbox_inches='tight'); plt.show()
print(f"saved figure -> {FIGDIR / 'nb30_stock_paths.pdf'}")"""

STATS = r"""def hl_of(s):                             # AR(1) half-life of a mean-reverting series
    s = np.asarray(s, float); phi = float(np.polyfit(s[:-1], s[1:], 1)[0])
    return float(np.log(2) / (-np.log(phi))) if 0.0 < phi < 1.0 else np.nan


def exkurt(r):                            # excess (Fisher) kurtosis; 0 for a Gaussian
    r = np.asarray(r, float); m, sd = r.mean(), r.std()
    return float(((r - m) ** 4).mean() / sd ** 4 - 3.0) if sd > 1e-12 else np.nan


def moments(s, z, r):
    return dict(spread_std=float(np.nanstd(s)), z_std=float(np.nanstd(z)), absz_max=float(np.nanmax(np.abs(z))),
                ret_std=float(np.nanstd(r)), ret_exkurt=exkurt(r), AR1_halflife=hl_of(s))


real_m = moments(sp_real, z_real, rb_real); sim_m = [moments(*sm) for sm in sims]
rows = {}
for k in ['spread_std', 'z_std', 'absz_max', 'ret_std', 'ret_exkurt', 'AR1_halflife']:
    sv = np.array([d[k] for d in sim_m], float)
    rows[k] = {'real 2019': f'{real_m[k]:.4f}', f'simulated (mean±std, n={K})': f'{np.nanmean(sv):.4f} ± {np.nanstd(sv):.4f}'}
STATSDF = pd.DataFrame(rows).T
print(f"Moment match -- {PAIR} real 2019 vs simulated (calibrated {CAL_START[:4]}-{CAL_END[:4]}):\n")
print(STATSDF.to_string())
STATSDF.to_csv(FIGDIR / 'nb30_moments.csv')
print(f"\nsaved figure -> {FIGDIR / 'nb30_sim_vs_real.pdf'}   |   moments -> {FIGDIR / 'nb30_moments.csv'}")"""

VERDICT = r"""## How to read it

The black line is the single real 2019 realisation; the blue lines are independent simulated draws from
the DGP calibrated on 2015-2018. They will **not** coincide point-by-point -- they share a
data-generating process, not a random seed. What should match is the **character**: a comparable spread
amplitude and reversion cadence, a z-score that ranges over similar magnitudes (crossing the ±2 entry
bands at a similar rate), and a return distribution with similar width and tail heaviness.

The moment table makes this quantitative -- the real values should sit inside (or near) the simulated
mean ± std for spread volatility, z-range, return volatility, excess kurtosis, and the AR(1) half-life.
Large mismatches there would flag a calibration the agent's training distribution does not actually
resemble the deployment data."""


def build():
    return [
        md(INTRO),
        code(CONFIG),
        md("## Build the real 2019 series and the simulated draws"), code(HELPERS),
        md("## Visual comparison: spread, z-score, return distribution (saved to figs/)"), code(PLOT),
        md("## Two-stock evolution: real 2019 vs a simulated episode (rebased to 100; saved to figs/)"),
        code(STOCKS),
        md("## Moment match: spread vol, z-range, return vol, excess kurtosis, half-life"), code(STATS),
        md(VERDICT),
    ]


if __name__ == '__main__':
    out = Path(__file__).resolve().parent / '30_sim_vs_real_2019.ipynb'
    write_nb(out, build())
    print(f"wrote {out.name}")
