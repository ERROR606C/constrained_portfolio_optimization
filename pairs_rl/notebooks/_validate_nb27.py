"""Validation slice for nb27: train principled log+TC agents on V/MA + MCD/YUM (4 seeds) and compare
net-of-cost turnover / Sharpe against the no-TC (nb25, dsr) and dsr+TC (nb26) agents for those pairs.

Confirms (cheaply, ~8 trainings) that a return-scale reward makes the transaction-cost penalty actually
reduce turnover before committing to the full ~72-training nb27 run. Agents land in models/27_tc_log with
the same naming nb27 uses, so the full run reuses them.

Run:  python -m pairs_rl.notebooks._validate_nb27   (or python pairs_rl/notebooks/_validate_nb27.py)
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
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PAIRS = {'V/MA': ('V', 'MA'), 'MCD/YUM': ('MCD', 'YUM')}
CAL_START, CAL_END = '2016-01-01', '2019-12-31'
EP_CAP = 756
BETA_HALFLIFE, BETA_HAT, OLS_WINDOW = 250.0, 'rolling_ols', 126
TC_BPS, RF = 10.0, 0.05
N_ENVS, BUDGET = 8, 250_000
SEEDS = [0, 1, 2, 3]
EVAL_STARTS = [s.strftime('%Y-%m-%d') for s in pd.date_range('2020-01-01', '2023-07-01', freq='6MS')]
RATE = TC_BPS / 1e4
rf_step = np.log1p(RF) / 252.0
MDIR = ROOT / 'models' / '27_tc_log'; MDIR.mkdir(parents=True, exist_ok=True)
NB25_DIR = ROOT / 'models' / '25_oos_doseresponse'
NB26_DIR = ROOT / 'models' / '26_tc_doseresponse'
TR = 'hedged_partial'                                   # principled constraint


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
    lead = pd.Timedelta(days=int(round((zw + warm) * 365 / 252)) + 14)
    return dict(tickers=tickers, cal=cal, beta=float(cal['beta']), zw=zw, ep=ep, warm=warm,
                lead=lead, beta_drift=beta_drift)


def win(spec, start):
    ws = pd.Timestamp(start); we = ws + pd.DateOffset(months=6)
    return (ws - spec['lead']).strftime('%Y-%m-%d'), we.strftime('%Y-%m-%d')


def train_factory(spec, reward, seed):
    return make_pair_env_factory(
        source='synthetic', cal=spec['cal'], tickers=spec['tickers'], start=CAL_START, end=CAL_END,
        zscore_window=spec['zw'], episode_length=spec['ep'], transaction_cost_bps=TC_BPS, reward=reward,
        translator=TR, max_leverage=1.0, synthetic_seed=seed, beta_drift=spec['beta_drift'],
        beta_halflife=BETA_HALFLIFE, beta_hat=BETA_HAT, ols_window=OLS_WINDOW, warmup_steps=spec['warm'],
        risk_free_rate=RF, cache_dir=CACHE, t_df=float(spec['cal']['t_df']))


def eval_factory(spec, fs, fe):
    return make_pair_env_factory(
        source='yahoo', tickers=spec['tickers'], start=fs, end=fe, zscore_window=spec['zw'],
        beta=spec['beta'], random_start=False, episode_length=None, transaction_cost_bps=TC_BPS,
        reward='log', translator=TR, max_leverage=1.0, risk_free_rate=RF, cache_dir=CACHE)


def make_ppo(fac, seed):
    return make_agent('ppo', env_fn=fac, n_envs=N_ENVS, normalize_obs=True, normalize_reward=True,
                      seed=seed, ppo_kwargs={'n_steps': max(256, 1024 // N_ENVS), 'batch_size': 64,
                                             'learning_rate': 3e-4, 'gamma': 0.99, 'gae_lambda': 0.95,
                                             'clip_range': 0.2, 'ent_coef': 0.0, 'verbose': 0})


def stem(pn, reward, tc, seed, mdir):
    a, b = PAIRS[pn]; tag = f"__tc{int(TC_BPS)}" if tc else ""
    return mdir / f"{a}_{b}__principled_partial__{reward}{tag}__s{seed}"


class _Loaded:
    def __init__(self, st, fac):
        self.model = PPO.load(str(st.with_suffix('.zip')), device='cpu')
        self.vn = VecNormalize.load(str(st.with_suffix('.vecnorm.pkl')), DummyVecEnv([fac])); self.vn.training = False
    def predict(self, obs):
        return self.model.predict(self.vn.normalize_obs(np.asarray(obs, np.float32)), deterministic=True)


def _roll(ag, fac, max_steps=400):
    env = fac(); obs, _ = env.reset(seed=0); W = []; AR = []
    for _ in range(max_steps):
        a, _ = ag.predict(obs); obs, r, term, trunc, info = env.step(a)
        W.append(np.asarray(info['final_position'], float)); AR.append(np.asarray(info['asset_returns'], float))
        if term or trunc:
            break
    return np.array(W), np.array(AR)


def _net_pnl(W, AR):
    out = []; prev = np.zeros(W.shape[1])
    for k in range(len(W)):
        g = float(np.sum(np.abs(W[k]))); turn = float(np.sum(np.abs(W[k] - prev)))
        out.append(float(np.dot(W[k], AR[k]) + (1.0 - g) * rf_step - RATE * turn)); prev = W[k]
    return np.asarray(out)


def _turnover(W):
    prev = np.zeros(W.shape[1]); t = []
    for k in range(len(W)):
        t.append(float(np.sum(np.abs(W[k] - prev)))); prev = W[k]
    return float(np.mean(t)) if t else np.nan


def _sh(p):
    p = np.asarray(p, float); sd = p.std(ddof=1)
    return float((p.mean() - rf_step) / sd * np.sqrt(252.0)) if (len(p) > 2 and sd > 1e-12 and np.isfinite(p).all()) else np.nan


def family(pn, spec, mdir, reward, tc, seeds):
    facs = {st[:7]: eval_factory(spec, *win(spec, st)) for st in EVAL_STARTS}
    rs = []; rt = []
    for seed in seeds:
        st = stem(pn, reward, tc, seed, mdir)
        if not st.with_suffix('.zip').exists():
            continue
        ag = _Loaded(st, facs[EVAL_STARTS[0][:7]]); wrs = []; wrt = []
        for k, fac in facs.items():
            W, AR = _roll(ag, fac)
            if len(W) < 15:
                continue
            wrs.append(_sh(_net_pnl(W, AR))); wrt.append(_turnover(W))
        if wrs:
            rs.append(np.nanmean(wrs)); rt.append(np.nanmean(wrt))
    return (np.nanmean(rs) if rs else np.nan, np.nanmean(rt) if rt else np.nan, len(rs))


def main():
    specs = {pn: setup_pair(tk) for pn, tk in PAIRS.items()}
    t0 = time.time(); n = 0; N = len(PAIRS) * len(SEEDS)
    for pn in PAIRS:
        for seed in SEEDS:
            n += 1; st = stem(pn, 'log', True, seed, MDIR)
            if st.with_suffix('.zip').exists():
                print(f"[{n}/{N}] cached {st.name}", flush=True); continue
            ag = make_ppo(train_factory(specs[pn], 'log', seed), seed)
            ag.learn(total_timesteps=BUDGET); ag.save(str(st)); ag.close()
            print(f"[{n}/{N}] trained {st.name} ({(time.time() - t0) / 60:.1f} min)", flush=True)

    print("\n==== PRINCIPLED net-of-cost: log+TC (nb27) vs dsr+TC (nb26) vs no-TC dsr (nb25) ====")
    print(f"{'pair':<9}{'family':<14}{'netSharpe':>11}{'turnover':>11}{'seeds':>7}")
    for pn in PAIRS:
        spec = specs[pn]
        for name, mdir, rwd, tc, seeds in [('log+TC', MDIR, 'log', True, SEEDS),
                                           ('dsr+TC', NB26_DIR, 'dsr', True, SEEDS),
                                           ('no-TC dsr', NB25_DIR, 'dsr', False, [0, 1, 2])]:
            sh, tn, k = family(pn, spec, mdir, rwd, tc, seeds)
            print(f"{pn:<9}{name:<14}{sh:>+11.2f}{tn:>11.3f}{k:>7}", flush=True)
    print("\nVALIDATION VERDICT: log+TC turnover should be markedly BELOW dsr+TC / no-TC if the fix works.")


if __name__ == '__main__':
    main()
