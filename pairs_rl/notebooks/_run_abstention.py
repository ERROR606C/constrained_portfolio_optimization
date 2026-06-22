"""Abstention experiment: retrain the PRINCIPLED (hedged_partial) net_log+TC agent on a DGP augmented
with NO-ARBITRAGE regimes, so it must learn to sit in cash when the spread stops reverting.

The change is CONFIG-ONLY (cal-dict overrides) and lives entirely in this script -- no edits to
synthetic_pair.py / env_factory.py / any notebook, so everything else is unaffected. Toggle with
ABSTENTION=False to train the plain DGP (a control; but the real control is the existing nb27 agent
in models/27_tc_log).

DGP override (only when ABSTENTION): the existing 2-state Markov vol regime becomes a true no-edge regime
  cal['revert_damp'] = 1.0                 # turbulent stretch = pure random walk (phi->1), no reversion
  cal['p_exit']  = 1 / (DEAD_MEANLEN_MULT * half_life)   # mean dead-stretch length ~ k half-lives
  cal['p_enter'] = DEAD_FRAC/(1-DEAD_FRAC) * p_exit       # fraction of time dead
The dead regime keeps the turbulent VOL bump, so it is observable via `spread_vol` (in the agent's obs)
=> the agent can learn "high spread_vol => no reversion => go to cash".

Agents land in models/30_abstention with stem ...__principled_partial__net_log__tc10__abst__s{seed}, so
they don't collide with nb27. Resumable (skip-if-exists). ~9 pairs x 4 seeds = 36 trainings @ 250k.

Run:  python pairs_rl/notebooks/_run_abstention.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
while ROOT.name and not (ROOT / 'pairs_rl').is_dir():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CACHE = ROOT / '.cache' / 'pairs_rl'

from pairs_rl.data import calibrate_pair_dgp, YFinanceCointegratedPair
from pairs_rl.env_factory import make_pair_env_factory
from pairs_rl.agent import make_agent

PAIRS = {'V/MA': ('V', 'MA'), 'XOM/CVX': ('XOM', 'CVX'), 'KO/PEP': ('KO', 'PEP'), 'PSX/MPC': ('PSX', 'MPC'),
         'COP/EOG': ('COP', 'EOG'), 'GS/MS': ('GS', 'MS'), 'HD/LOW': ('HD', 'LOW'), 'JPM/BAC': ('JPM', 'BAC'),
         'LMT/NOC': ('LMT', 'NOC'), 'MCD/YUM': ('MCD', 'YUM'), 'PG/CL': ('PG', 'CL')}
CONSTRAINTS = {'principled_partial': 'hedged_partial'}   # the experiment agent (edit to add general if wanted)
REWARD = 'net_log'
CAL_START, CAL_END = '2016-01-01', '2019-12-31'
EP_CAP = 756; BETA_HALFLIFE, BETA_HAT, OLS_WINDOW = 250.0, 'rolling_ols', 126
TC_BPS, RF = 10.0, 0.05
N_ENVS, BUDGET = 8, 250_000
SEEDS = [0, 1, 2, 3]
BETA_MAX = 10.0

# ---- abstention DGP knobs -------------------------------------------------
ABSTENTION = True            # toggle the no-arbitrage-regime DGP override
DEAD_MEANLEN_MULT = 1.5      # mean no-edge stretch ~ this many half-lives
DEAD_FRAC = 0.30             # fraction of time the spread is non-reverting (dead)
ABST_TAG = '__abst'

MDIR = ROOT / 'models' / '30_abstention'; MDIR.mkdir(parents=True, exist_ok=True)


def setup_pair(tickers):
    cal = calibrate_pair_dgp(tickers=tickers, start=CAL_START, end=CAL_END,
                             zscore_window=252, cache_dir=CACHE, beta_mode='johansen')
    p = YFinanceCointegratedPair(tickers=tickers, start=CAL_START, end=CAL_END,
                                 zscore_window=252, cache_dir=CACHE); p.reset()
    la = np.asarray(p._features['log_a']); lb = np.asarray(p._features['log_b']); bw = min(504, la.size // 2)
    betas = [float(np.polyfit(lb[i:i + bw], la[i:i + bw], 1)[0]) for i in range(0, la.size - bw + 1, 21)]
    beta_drift = float(np.clip(round(np.std(betas) / abs(cal['beta']), 2), 0.05, 0.5))
    hl = float(cal['half_life']); zw = int(np.clip(round(4 * hl), 21, 252))
    ep = int(min(max(252, round(12 * hl)), EP_CAP)); warm = max(0, OLS_WINDOW - zw)
    return dict(tickers=tickers, cal=cal, beta=float(cal['beta']), hl=hl, zw=zw, ep=ep, warm=warm, beta_drift=beta_drift)


def abstention_cal(spec):
    """Copy of the pair's cal with the no-arbitrage-regime override applied (length tied to half-life)."""
    cal = dict(spec['cal'])
    if not ABSTENTION:
        return cal
    mean_len = max(5.0, DEAD_MEANLEN_MULT * spec['hl'])
    cal['p_exit'] = 1.0 / mean_len
    cal['p_enter'] = DEAD_FRAC / (1.0 - DEAD_FRAC) * cal['p_exit']
    cal['revert_damp'] = 1.0
    return cal


def train_factory(spec, translator, seed):
    cal = abstention_cal(spec)
    return make_pair_env_factory(
        source='synthetic', cal=cal, tickers=spec['tickers'], start=CAL_START, end=CAL_END,
        zscore_window=spec['zw'], episode_length=spec['ep'], transaction_cost_bps=TC_BPS, reward=REWARD,
        translator=translator, max_leverage=1.0, synthetic_seed=seed, beta_drift=spec['beta_drift'],
        beta_halflife=BETA_HALFLIFE, beta_hat=BETA_HAT, ols_window=OLS_WINDOW, warmup_steps=spec['warm'],
        risk_free_rate=RF, cache_dir=CACHE, t_df=float(spec['cal']['t_df']))


def make_ppo(fac, seed):
    return make_agent('ppo', env_fn=fac, n_envs=N_ENVS, normalize_obs=True, normalize_reward=True,
                      seed=seed, ppo_kwargs={'n_steps': max(256, 1024 // N_ENVS), 'batch_size': 64,
                                             'learning_rate': 3e-4, 'gamma': 0.99, 'gae_lambda': 0.95,
                                             'clip_range': 0.2, 'ent_coef': 0.0, 'verbose': 0})


def stem(pn, cname, seed):
    a, b = PAIRS[pn]; return MDIR / f"{a}_{b}__{cname}__{REWARD}__tc{int(TC_BPS)}{ABST_TAG if ABSTENTION else ''}__s{seed}"


def main():
    specs = {pn: setup_pair(tk) for pn, tk in PAIRS.items()}
    PAIRS_USED = [pn for pn in PAIRS if 0.05 < specs[pn]['beta'] <= BETA_MAX and 10 <= specs[pn]['hl'] <= 150]
    print(f"ABSTENTION={ABSTENTION}  kept {len(PAIRS_USED)} pairs; dead-regime ~{DEAD_MEANLEN_MULT}x HL, frac {DEAD_FRAC:.0%}")
    if ABSTENTION:
        for pn in PAIRS_USED:
            c = abstention_cal(specs[pn])
            print(f"  {pn:<9} HL {specs[pn]['hl']:.0f}d -> dead mean-len {1 / c['p_exit']:.0f}d, "
                  f"p_enter {c['p_enter']:.4f}, p_exit {c['p_exit']:.4f}, frac {c['p_enter'] / (c['p_enter'] + c['p_exit']):.0%}")
    t0 = time.time(); n = 0; tr = 0; N = len(PAIRS_USED) * len(CONSTRAINTS) * len(SEEDS)
    for pn in PAIRS_USED:
        for cname, translator in CONSTRAINTS.items():
            for seed in SEEDS:
                n += 1; st = stem(pn, cname, seed)
                if st.with_suffix('.zip').exists():
                    continue
                ag = make_ppo(train_factory(specs[pn], translator, seed), seed)
                ag.learn(total_timesteps=BUDGET); ag.save(str(st)); ag.close(); tr += 1
                print(f"[{n}/{N}] {st.name:<52} ({(time.time() - t0) / 60:.1f} min, {tr} trained)", flush=True)
    print(f"DONE: {tr} trained this run, {N - tr} cached  (models/30_abstention)")


if __name__ == '__main__':
    main()
