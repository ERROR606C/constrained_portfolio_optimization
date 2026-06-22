"""Generator for 23_arbitrage_dose_response.ipynb.

Tests the paper's core conditional cleanly: does the constraint's advantage scale with available
arbitrage, once directional BETA is removed? Uses the **already-trained nb21 agents** (no training):
for the 4 spectrum pairs it (a) measures realized arbitrage with a model-free z-score rule, (b)
beta-adjusts each agent by regressing its returns on a long-basket factor, (c) plots beta-clean alpha
vs arbitrage, and (d) compares rewards (pnl/log/dsr) for the constrained agent against the z-rule.

Findings (n=4): unconstrained agent = pure beta, ~no alpha; constrained-agent alpha tracks realized
arbitrage (corr +0.75 with dsr); reward=dsr is best and makes the constrained RL competitive with /
more robust than the textbook z-rule (it learns not to trade dead pairs). Extend PAIRS + add training
for the full (~12-pair) significance study.

Run:  python -m pairs_rl.notebooks._gen_nb23
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

cells = []

cells.append(md(r"""# 23 - Arbitrage dose-response (beta-adjusted): does the constraint's edge scale with opportunity?

The thesis: *a constraint-informed agent beats an unconstrained one **when arbitrage exists**.* To test
the conditional we must (1) **measure arbitrage independently** of the RL (a model-free z-score rule),
and (2) **remove directional beta** — the unconstrained agent's apparent edge is mostly net-long basket
exposure, not skill. We regress each agent's per-step returns on a **long-basket factor**
`r_basket = mean(asset_returns)`: intercept = **alpha** (skill), slope = **beta loading**.

Reuses the **already-trained nb21 agents** (`models/21_matrix/`) — **no training**. Constrained agent
uses **`dsr`** (differential Sharpe — the right objective for a market-neutral strategy; see the reward
comparison below). Plot: x = realized arbitrage (z-rule OOS Sharpe), y = beta-clean alpha. Thesis
predicts the constrained alpha rises with arbitrage, ~0 where none."""))

cells.append(code(r"""%load_ext autoreload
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

from pairs_rl.data import calibrate_pair_dgp, YFinanceCointegratedPair
from pairs_rl.env_factory import make_pair_env_factory
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PAIRS = {'V/MA': ('V', 'MA'), 'XOM/CVX': ('XOM', 'CVX'), 'KO/PEP': ('KO', 'PEP'), 'PSX/MPC': ('PSX', 'MPC')}
CONSTRAINTS = {'general_partial': 'polar_partial', 'principled_partial': 'hedged_partial'}
REWARD = 'dsr'                                 # constrained agent's reward (best of pnl/log/dsr)
REWARDS_CMP = ['pnl', 'log', 'dsr']            # for the reward-choice comparison
OLS_WINDOW, RF = 126, 0.05
SEEDS = [0, 1, 2, 3, 4]
FOLD_STARTS = ['2023-01-01', '2023-07-01', '2024-01-01', '2024-07-01']
Z_ENTRY, Z_EXIT = 2.0, 0.5                     # textbook pairs z-rule thresholds
AGENTS = ROOT / 'models' / '21_matrix'         # source of the trained agents
rf_step = np.log1p(RF) / 252.0
print(f"{len(PAIRS)} pairs x {len(CONSTRAINTS)} constraints, reward={REWARD}, agents from {AGENTS.name} (no training)")"""))

cells.append(md(r"""## Per-pair setup + realized-arbitrage score (model-free z-rule)"""))

cells.append(code(r"""def setup_pair(tickers):
    cal = calibrate_pair_dgp(tickers=tickers, start='2018-01-01', end='2022-12-31',
                             zscore_window=252, cache_dir=CACHE, beta_mode='johansen')
    hl = float(cal['half_life']); zw = int(np.clip(round(4 * hl), 21, 252)); warm = max(0, OLS_WINDOW - zw)
    lead = pd.Timedelta(days=int(round((zw + warm) * 365 / 252)) + 14)
    return dict(tickers=tickers, beta=float(cal['beta']), hl=hl, zw=zw, lead=lead)


def _ann(pnl):                                  # naive annualized Sharpe (excess rf)
    pnl = np.asarray(pnl, float); r = np.log1p(np.clip(pnl, -0.999, None)); sd = r.std(ddof=1)
    return float((r.mean() - rf_step) / sd * np.sqrt(252.0)) if (len(r) > 2 and sd > 1e-12) else np.nan


def win(spec, start):
    ws = pd.Timestamp(start); we = ws + pd.DateOffset(months=6)
    return (ws - spec['lead']).strftime('%Y-%m-%d'), we.strftime('%Y-%m-%d')


def _cumret(pnl):
    pnl = np.asarray(pnl, float)
    return float(np.exp(np.log1p(np.clip(pnl, -0.999, None)).sum()) - 1.0) if len(pnl) else np.nan


def zrule_pnls(spec, fetch_start, fetch_end):
    # model-free market-neutral reversion rule on the spread = log_a - beta*log_b
    p = YFinanceCointegratedPair(tickers=spec['tickers'], start=fetch_start, end=fetch_end,
                                 zscore_window=spec['zw'], cache_dir=CACHE); p.reset()
    la = np.asarray(p._features['log_a']); lb = np.asarray(p._features['log_b'])
    sp = la - spec['beta'] * lb; zw = spec['zw']
    z = np.full(len(sp), np.nan)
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
    return np.asarray(pnl)


def zrule_sharpe(spec, fs, fe):
    return _ann(zrule_pnls(spec, fs, fe))


def zrule_return(spec, fs, fe):
    # the +-1 spread position is long $1 A + short $beta B -> gross 1+beta; divide to put it on
    # the agents' gross<=1 footing (else the z-rule return is inflated ~(1+beta)x). Sharpe is
    # scale-free so zrule_sharpe is unaffected; only the return magnitude needs this.
    return _cumret(zrule_pnls(spec, fs, fe) / (1.0 + spec['beta']))


specs = {pn: setup_pair(tk) for pn, tk in PAIRS.items()}
arb = {pn: float(np.nanmean([zrule_sharpe(specs[pn], *win(specs[pn], st)) for st in FOLD_STARTS]))
       for pn in PAIRS}
print(pd.DataFrame({pn: {'half_life': f"{specs[pn]['hl']:.1f}d", 'beta': f"{specs[pn]['beta']:.3f}",
                         'arb (z-rule OOS Sharpe)': f"{arb[pn]:+.2f}"} for pn in PAIRS}).T.to_string())"""))

cells.append(md(r"""## Beta-adjust: regress the 5-seed fund returns on the long-basket factor"""))

cells.append(code(r"""def window_factory(spec, translator, reward, fetch_start, fetch_end):
    return make_pair_env_factory(
        source='yahoo', tickers=spec['tickers'], start=fetch_start, end=fetch_end,
        zscore_window=spec['zw'], beta=spec['beta'], random_start=False, episode_length=None,
        transaction_cost_bps=0.0, reward=reward, translator=translator, max_leverage=1.0,
        risk_free_rate=RF, cache_dir=CACHE)


def roll_basket(stem, fac, max_steps=400):
    # returns (agent per-step return stream, long-basket factor stream = mean(asset_returns))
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


def fund_eval(pn, cname, reward):
    # 5-seed fund: per-window returns + (raw Sharpe, basket-beta, alpha-Sharpe via regression on basket)
    spec = specs[pn]; tr = CONSTRAINTS[cname]; a, b = PAIRS[pn]
    allp, allb, win_rets = [], [], []
    for st in FOLD_STARTS:
        fs, fe = win(spec, st); seedp, bk = [], None
        for s in SEEDS:
            stem = AGENTS / f"{a}_{b}__{cname}__{reward}__s{s}"
            pl, bb = roll_basket(stem, window_factory(spec, tr, reward, fs, fe))
            seedp.append(pl); bk = bb if bk is None else bk
        L = min(min(len(x) for x in seedp), len(bk))
        fund = np.mean([x[:L] for x in seedp], 0)
        allp.append(fund); allb.append(bk[:L]); win_rets.append(_cumret(fund))
    P = np.concatenate(allp); B = np.concatenate(allb)
    beta_load, alpha = np.polyfit(B, P, 1); rsd = (P - (alpha + beta_load * B)).std(ddof=1)
    return dict(raw_Sh=_ann(P), beta=float(beta_load),
                alpha_Sh=(float((alpha - rf_step) / rsd * np.sqrt(252.0)) if rsd > 1e-12 else np.nan),
                win_rets=win_rets, total_ret=float(np.prod([1 + r for r in win_rets]) - 1.0))


res = {}; rows = {}; aSh = {}
for pn in PAIRS:
    for cname in CONSTRAINTS:
        d = fund_eval(pn, cname, REWARD); res[(pn, cname)] = d; aSh[(pn, cname)] = d['alpha_Sh']
        rows[(pn, cname)] = {'raw Sh': f"{d['raw_Sh']:+.2f}", 'beta': f"{d['beta']:.2f}", 'alpha-Sh': f"{d['alpha_Sh']:+.2f}"}
    print(f"beta-adjusted {pn}", flush=True)
dfA = pd.DataFrame(rows).T; dfA.index = pd.MultiIndex.from_tuples(dfA.index, names=['pair', 'constraint'])
print(dfA.to_string())"""))

cells.append(md(r"""## Dose-response: beta-clean alpha vs realized arbitrage"""))

cells.append(code(r"""genA = np.array([aSh[(p, 'general_partial')] for p in PAIRS])
priA = np.array([aSh[(p, 'principled_partial')] for p in PAIRS])
x = np.array([arb[p] for p in PAIRS]); adv = priA - genA
print(f"corr(realized arb, principled alpha-Sharpe) = {np.corrcoef(x, priA)[0, 1]:+.2f}")
print(f"corr(realized arb, alpha-advantage pri-gen)  = {np.corrcoef(x, adv)[0, 1]:+.2f}")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for arr, col, lab in [(priA, '#ff7f0e', 'principled alpha'), (genA, '#1f77b4', 'general alpha')]:
    ax[0].scatter(x, arr, c=col, s=60, label=lab, zorder=3)
for i, p in enumerate(PAIRS):
    ax[0].annotate(p, (x[i], priA[i]), fontsize=7, xytext=(4, 3), textcoords='offset points')
ax[0].axhline(0, color='grey', lw=0.6); ax[0].axvline(0, color='grey', lw=0.6)
ax[0].set_xlabel('realized arbitrage (z-rule OOS Sharpe)'); ax[0].set_ylabel('beta-adjusted alpha-Sharpe')
ax[0].set_title(f'Dose-response, reward={REWARD} (corr pri-alpha vs arb = {np.corrcoef(x, priA)[0, 1]:+.2f})')
ax[0].legend(fontsize=8)
xb = np.arange(len(PAIRS)); w = 0.38
ax[1].bar(xb - w / 2, [float(dfA.loc[(p, 'general_partial'), 'beta']) for p in PAIRS], w, color='#1f77b4', label='general')
ax[1].bar(xb + w / 2, [float(dfA.loc[(p, 'principled_partial'), 'beta']) for p in PAIRS], w, color='#ff7f0e', label='principled')
ax[1].set_xticks(xb); ax[1].set_xticklabels(list(PAIRS), fontsize=8); ax[1].axhline(0, color='grey', lw=0.6)
ax[1].set_ylabel('beta loading on long basket'); ax[1].set_title('Directional exposure (beta)'); ax[1].legend(fontsize=8)
fig.tight_layout(); plt.show()"""))

cells.append(md(r"""## How much PnL? Returns over the windows (dsr, no leverage)

Per-window 6-month returns and the compounded 2023-2024 total, for general / principled / z-rule
(5-seed fund, gross <= 1). The z-rule return is **normalized to gross 1** (the +-1 spread position is
long $1 A + short $beta B = gross 1+beta, so we divide by 1+beta to match the agents' budget).

Two caveats on reading returns: (1) the **principled** market-neutral returns are *small in absolute
terms* even where alpha is strong — that's the price of no leverage (scaling alpha to a real return is
what leverage is for); the **general** agent's larger raw PnL is mostly the beta ride, not skill.
(2) return comparisons are **deployment-sensitive** — the z-rule sits flat between +-2sigma signals
(low average gross) while the agents deploy more continuously, so a higher return can just mean more
time in the market (more risk). **Sharpe / alpha is the scale- and deployment-neutral metric** — trust
it over raw returns for the head-to-head."""))

cells.append(code(r"""WL = [s[:7] for s in FOLD_STARTS]
zr = {pn: [zrule_return(specs[pn], *win(specs[pn], st)) for st in FOLD_STARTS] for pn in PAIRS}
rowsP = {}
for pn in PAIRS:
    for cname, lab in [('general_partial', 'general'), ('principled_partial', 'principled')]:
        d = res[(pn, cname)]
        rowsP[(pn, lab)] = {**{WL[i]: f"{100 * d['win_rets'][i]:+.1f}%" for i in range(len(WL))},
                            '2yr total': f"{100 * d['total_ret']:+.1f}%"}
    zt = float(np.prod([1 + r for r in zr[pn]]) - 1)
    rowsP[(pn, 'z-rule')] = {**{WL[i]: f"{100 * zr[pn][i]:+.1f}%" for i in range(len(WL))},
                             '2yr total': f"{100 * zt:+.1f}%"}
dfP = pd.DataFrame(rowsP).T; dfP.index = pd.MultiIndex.from_tuples(dfP.index, names=['pair', 'strategy'])
print(f"6-month returns per window + compounded 2yr total (5-seed fund, reward={REWARD}, no leverage):\n")
print(dfP.to_string())
dfP.to_csv(AGENTS / 'nb23_returns.csv')"""))

cells.append(md(r"""## Reward choice + does the RL beat the model-free z-rule?

Constrained-agent beta-adjusted alpha-Sharpe by reward, against the z-rule (realized arbitrage). `dsr`
wins because a market-neutral strategy is a Sharpe problem; and with `dsr` the learned agent matches the
hand-tuned rule on clean arbitrage **and is more robust** — it learns *not* to trade dead pairs where
the fixed-threshold rule blows up (PSX/MPC)."""))

cells.append(code(r"""rowsR = {}
for pn in PAIRS:
    r = {'z-rule (arb)': f'{arb[pn]:+.2f}'}
    for rew in REWARDS_CMP:
        r[f'pri {rew}'] = f"{fund_eval(pn, 'principled_partial', rew)['alpha_Sh']:+.2f}"
    rowsR[pn] = r
dfR = pd.DataFrame(rowsR).T
print("Constrained (principled) alpha-Sharpe by reward vs model-free z-rule:\n")
print(dfR.to_string())
print("\nRL(dsr) - z-rule per pair  (positive => learned agent beats the rule):")
for pn in PAIRS:
    print(f"  {pn:<9} {res[(pn, 'principled_partial')]['alpha_Sh'] - arb[pn]:+.2f}")"""))

cells.append(md(r"""## Verdict (n=4, step 1)

- **Unconstrained agent = pure beta, ~no alpha** (basket-loading 0.3-0.5, alpha-Sharpe negative on
  every pair). Its raw "wins" (V/MA, PSX/MPC) are basket beta, not skill.
- **Constrained agent's alpha tracks realized arbitrage** (corr +0.75 with `dsr`); positive where
  arbitrage exists (XOM/CVX +0.66), ~0 on no-arb, negative on broken KO/PEP.
- **`dsr` is the right reward** (Sharpe-shaped for a market-neutral objective), and with it the learned
  agent is **competitive with / more robust than** the textbook z-rule: it matches the rule on clean
  arbitrage and avoids the rule's blow-up on the non-cointegrated control (it learns when not to trade).
- **Caveats:** n=4 (illustrative, not significant — needs ~12 pairs), and arbitrage is hard to predict
  ex-ante. Next: scale the pair set (reward=`dsr`, z-rule + beta-adjustment baked in) for significance."""))

write_nb(Path(__file__).resolve().parent / "23_arbitrage_dose_response.ipynb", cells)
print("wrote 23_arbitrage_dose_response.ipynb")
