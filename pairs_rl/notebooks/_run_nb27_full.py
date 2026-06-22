"""Full nb27 training run: all formation-screened pairs x 2 constraints x 4 seeds, reward='net_log'
(exact net-of-cost log growth, cost inside the log) + TC=10bps. Resumable (skip-if-exists). Agents land
in models/27_tc_log with the stems nb27 expects, so the notebook's eval cells load them directly.

Run:  python pairs_rl/notebooks/_run_nb27_full.py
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
CONSTRAINTS = {'general_partial': 'polar_partial', 'principled_partial': 'hedged_partial'}
REWARD = 'net_log'
CAL_START, CAL_END = '2016-01-01', '2019-12-31'
EP_CAP = 756
BETA_HALFLIFE, BETA_HAT, OLS_WINDOW = 250.0, 'rolling_ols', 126
TC_BPS, RF = 10.0, 0.05
N_ENVS, BUDGET = 8, 250_000
SEEDS = [0, 1, 2, 3]
MDIR = ROOT / 'models' / '27_tc_log'; MDIR.mkdir(parents=True, exist_ok=True)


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


def train_factory(spec, translator, seed):
    return make_pair_env_factory(
        source='synthetic', cal=spec['cal'], tickers=spec['tickers'], start=CAL_START, end=CAL_END,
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
    a, b = PAIRS[pn]; return MDIR / f"{a}_{b}__{cname}__{REWARD}__tc{int(TC_BPS)}__s{seed}"


def main():
    specs = {pn: setup_pair(tk) for pn, tk in PAIRS.items()}
    PAIRS_USED = [pn for pn in PAIRS if specs[pn]['beta'] > 0.05 and 10 <= specs[pn]['hl'] <= 150]
    print(f"kept {len(PAIRS_USED)}/{len(PAIRS)}: {PAIRS_USED}", flush=True)
    t0 = time.time(); n = 0; tr = 0; N = len(PAIRS_USED) * len(CONSTRAINTS) * len(SEEDS)
    for pn in PAIRS_USED:
        for cname, translator in CONSTRAINTS.items():
            for seed in SEEDS:
                n += 1; st = stem(pn, cname, seed)
                if st.with_suffix('.zip').exists():
                    continue
                ag = make_ppo(train_factory(specs[pn], translator, seed), seed)
                ag.learn(total_timesteps=BUDGET); ag.save(str(st)); ag.close(); tr += 1
                print(f"[{n}/{N}] {st.name:<46} ({(time.time() - t0) / 60:.1f} min, {tr} trained)", flush=True)
    print(f"DONE: {tr} trained this run, {N - tr} cached", flush=True)


if __name__ == '__main__':
    main()
