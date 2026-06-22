"""Generator for 20_budget_sweep.ipynb -- learning curves vs training budget.

Design (per the spec):
  * pairs      : V/MA and GS/MS
  * costs      : with and without transaction costs (0 bps -> reward 'log'; 10 bps -> reward 'net_log')
  * modes      : constrained (hedged_partial) and free (polar_partial)
  * seeds      : 4
  * checkpoints: 50k, 100k, ... 500k  -- train ONCE to 500k per config, evaluate at each checkpoint
                 (no separate run per budget).

At every checkpoint we record performance on (i) SYNTHETIC data (50 fresh episodes, pooled, net of the
config's cost) and (ii) the real OUT-OF-SAMPLE windows (rolling 6m, 2020-2023, net of cost). Everything
is aggregated across the 4 training seeds (mean +/- std band). Results are persisted to
models/20_budget_sweep/curves.pkl (resumable: a finished config is skipped on re-run), and the figures
are saved as PDFs in pairs_rl/notebooks/figs/.

Run:  python _gen_nb20.py   (from pairs_rl/notebooks/)
"""
from __future__ import annotations

from pathlib import Path

from _nb_common import md, code, write_nb

INTRO = r"""# 20 - Training-budget sweep: learning curves on synthetic vs validation data

For **V/MA** and **GS/MS**, **with and without transaction costs** (10 bps), in **constrained** and
**free** allocation mode, **4 seeds** each, we map how performance evolves with the training budget so we
can pick a look-ahead-free training budget.

**The budget is a hyperparameter, so it must be chosen on a validation split disjoint from the final
test set.** Our final experiments (nb28/29) report on **2020-2023**, so selecting the budget on that
period would leak the test set. Here we instead calibrate the DGP on **2015-2018** and validate on
held-out **2019** -- the 2020-2023 test period is **never touched** during budget selection.

Each agent is trained **once to 500k** and evaluated at checkpoints
**{50, 100, 150, 200, 250, 300, 350, 400, 450, 500}k**. At every checkpoint we record, aggregated across
the 4 seeds (mean ± std):

* **synthetic** -- 50 fresh synthetic episodes (the training distribution), pooled, net of the cost;
* **validation (2019)** -- mean over rolling 6-month real windows in 2019, net of the cost.

We report **two metrics**: **annualized Sharpe** (risk-adjusted) and **annualized return**. Since the
reward is the log-return, the agent is (up to a monotone transform) maximising expected log-growth, so
the **annualized-return** curve is the one most directly aligned with the training objective; Sharpe adds
the risk view. The overfitting signature is **synthetic rising while validation peaks then declines** --
the validation peak is the budget to lock. Reward is **log-return** throughout (`log` with no cost,
`net_log` = log of the net return under cost).

Metrics persist to `models/20_budget_sweep/curves.pkl` and **every checkpoint's trained agent** to
`models/20_budget_sweep/agents/` (**resumable** -- finished configs are skipped; the saved policies allow
any budget to be re-evaluated later without retraining). Figures save to `pairs_rl/notebooks/figs/`."""

CONFIG = r"""%load_ext autoreload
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

PAIRS = {'V/MA': ('V', 'MA'), 'GS/MS': ('GS', 'MS')}
COSTS = [0.0, 10.0]                                  # bps; 0 -> reward 'log', >0 -> reward 'net_log'
MODES = {'constrained': 'hedged_partial', 'free': 'polar_partial'}
SEEDS = [0, 1, 2, 3]
CHECKPOINTS = [50_000, 100_000, 150_000, 200_000, 250_000, 300_000, 350_000, 400_000, 450_000, 500_000]
N_ENVS = 8                                           # drop to 4 if the machine has < 8 cores
N_SYNTH_EP = 50                                      # fresh synthetic episodes per checkpoint eval

# Budget is a HYPERPARAMETER -> select it on a VALIDATION split, never on the 2020-2023 test set that the
# final experiments (nb28/29) report on. Calibrate the DGP on 2015-2018, validate on held-out 2019.
CAL_START, CAL_END = '2015-01-01', '2018-12-31'
BETA_HAT, BETA_HALFLIFE, OLS_WINDOW = 'rolling_ols', 250.0, 126
RF = 0.05; EP_CAP = 756
VAL_STARTS = [s.strftime('%Y-%m-%d') for s in pd.date_range('2019-01-01', '2019-06-01', freq='MS')]  # 6m windows ending within 2019
SYNTH_EVAL_SEED0 = 700_000                           # base seed for the fresh eval episodes

COSTLABEL = {0.0: 'no transaction costs', 10.0: '10 bps transaction costs'}
CCOL = {'constrained': '#2ca02c', 'free': '#1f77b4'}
rf_step = np.log1p(RF) / 252.0


def REWARD_OF(tc):
    return 'net_log' if tc > 0 else 'log'


RES_DIR = ROOT / 'models' / '20_budget_sweep'; RES_DIR.mkdir(parents=True, exist_ok=True)
CURVES_PKL = RES_DIR / 'curves.pkl'
MODEL_DIR = RES_DIR / 'agents'; MODEL_DIR.mkdir(parents=True, exist_ok=True)   # saved policies (per checkpoint)
FIGDIR = ROOT / 'pairs_rl' / 'notebooks' / 'figs'; FIGDIR.mkdir(parents=True, exist_ok=True)
print(f"{len(PAIRS)} pairs x {len(COSTS)} costs x {len(MODES)} modes x {len(SEEDS)} seeds "
      f"= {len(PAIRS) * len(COSTS) * len(MODES) * len(SEEDS)} runs to {CHECKPOINTS[-1] // 1000}k")"""

SETUP = r"""def setup_pair(tickers):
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
    return dict(tickers=tickers, cal=cal, beta=float(cal['beta']), hl=hl, zw=zw, ep=ep,
                warm=warm, lead=lead, beta_drift=beta_drift)


specs = {pn: setup_pair(tk) for pn, tk in PAIRS.items()}
for pn, sp in specs.items():
    print(f"{pn:<7} HL={sp['hl']:.1f}d  beta={sp['beta']:.2f}  beta_drift={sp['beta_drift']}  "
          f"ZW={sp['zw']}  EP={sp['ep']}  t_df={sp['cal']['t_df']:.2f}")
print(f"Validation = {len(VAL_STARTS)} rolling 6m windows within 2019 ({VAL_STARTS[0]} .. {VAL_STARTS[-1]}); "
      f"test 2020-2023 untouched")"""

BUILDERS = r"""def train_factory(spec, tr, seed, tc):                # synthetic; cost charged in the reward (net_log)
    return make_pair_env_factory(
        source='synthetic', cal=spec['cal'], tickers=spec['tickers'], start=CAL_START, end=CAL_END,
        zscore_window=spec['zw'], episode_length=spec['ep'], transaction_cost_bps=tc, reward=REWARD_OF(tc),
        translator=tr, max_leverage=1.0, synthetic_seed=seed, beta_drift=spec['beta_drift'],
        beta_halflife=BETA_HALFLIFE, beta_hat=BETA_HAT, ols_window=OLS_WINDOW, warmup_steps=spec['warm'],
        risk_free_rate=RF, cache_dir=CACHE, t_df=float(spec['cal']['t_df']))


def synth_factory(spec, tr, seed, tc):                # synthetic eval env (cost applied by us in rollout)
    return make_pair_env_factory(
        source='synthetic', cal=spec['cal'], tickers=spec['tickers'], start=CAL_START, end=CAL_END,
        zscore_window=spec['zw'], episode_length=spec['ep'], transaction_cost_bps=0.0, reward=REWARD_OF(tc),
        translator=tr, max_leverage=1.0, synthetic_seed=seed, beta_drift=spec['beta_drift'],
        beta_halflife=BETA_HALFLIFE, beta_hat=BETA_HAT, ols_window=OLS_WINDOW, warmup_steps=spec['warm'],
        risk_free_rate=RF, cache_dir=CACHE, t_df=float(spec['cal']['t_df']))


def window_factory(spec, tr, fs, fe, tc):             # real validation window (cost applied by us in rollout)
    return make_pair_env_factory(
        source='yahoo', tickers=spec['tickers'], start=fs, end=fe, zscore_window=spec['zw'],
        beta=spec['beta'], random_start=False, episode_length=None, transaction_cost_bps=0.0,
        reward=REWARD_OF(tc), translator=tr, max_leverage=1.0, risk_free_rate=RF, cache_dir=CACHE)


def make_ppo(fac, seed):
    return make_agent('ppo', env_fn=fac, n_envs=N_ENVS, normalize_obs=True, normalize_reward=True,
                      seed=seed, ppo_kwargs={'n_steps': max(256, 1024 // N_ENVS), 'batch_size': 64,
                                             'learning_rate': 3e-4, 'gamma': 0.99, 'gae_lambda': 0.95,
                                             'clip_range': 0.2, 'ent_coef': 0.0, 'verbose': 0})


def _sharpe(r):
    r = np.asarray(r, float)
    if r.size < 3:
        return np.nan
    sd = r.std(ddof=1)
    return float((r.mean() - rf_step) / sd * np.sqrt(252.0)) if sd > 1e-12 else np.nan


def _episode_returns(agent, env, obs, rate, max_steps):   # one episode -> per-step NET log returns
    out = []; prev = np.zeros(2)
    for _ in range(max_steps):
        a, _ = agent.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        gross = float(info['risky_pnl']) + float(info.get('cash_pnl', 0.0))
        pos = np.asarray(info.get('final_position', [0.0, 0.0]), float)
        net = gross - rate * float(np.sum(np.abs(pos - prev))); prev = pos
        out.append(float(np.log(max(1.0 + net, 1e-12))))
        if term or trunc:
            break
    return out


def synth_perf(agent, spec, tr, tc):                  # 50 fresh episodes, pooled -> (Sharpe, ann.return)
    rate = tc / 1e4; env = synth_factory(spec, tr, SYNTH_EVAL_SEED0, tc)(); allr = []
    for k in range(N_SYNTH_EP):
        obs, _ = env.reset(seed=SYNTH_EVAL_SEED0 + k)
        allr.extend(_episode_returns(agent, env, obs, rate, spec['ep'] + 5))
    allr = np.asarray(allr)
    return _sharpe(allr), (float(np.expm1(allr.mean() * 252.0)) if allr.size else np.nan)


def val_perf(agent, spec, tr, tc):                    # mean over rolling 6m validation windows (2019) -> (Sharpe, ret)
    rate = tc / 1e4; shs = []; rts = []
    for st in VAL_STARTS:
        ws = pd.Timestamp(st); we = ws + pd.DateOffset(months=6)
        fac = window_factory(spec, tr, (ws - spec['lead']).strftime('%Y-%m-%d'), we.strftime('%Y-%m-%d'), tc)
        env = fac(); obs, _ = env.reset(seed=0); r = np.asarray(_episode_returns(agent, env, obs, rate, 400))
        shs.append(_sharpe(r)); rts.append(float(np.expm1(np.mean(r) * 252.0)) if r.size > 1 else np.nan)
    return float(np.nanmean(shs)), float(np.nanmean(rts))


def eval_checkpoint(agent, spec, tr, tc):
    ssh, sret = synth_perf(agent, spec, tr, tc); vsh, vret = val_perf(agent, spec, tr, tc)
    return dict(synth=ssh, synth_ret=sret, val=vsh, val_ret=vret)

print('builders ready')"""

TRAIN = r"""# Resumable: a config is skipped only when BOTH its curve (curves.pkl) and its final-checkpoint agent
# exist. Every checkpoint's policy is saved (.zip + .vecnorm.pkl) so any budget can be re-evaluated
# later WITHOUT retraining (load-only, per the persist-agents protocol).
def agent_stem(pn, tc, mn, seed, ck):
    return MODEL_DIR / f"{pn.replace('/', '_')}__{mn}__tc{int(tc)}__s{seed}__{ck // 1000}k"


curves = pickle.loads(CURVES_PKL.read_bytes()) if CURVES_PKL.exists() else {}
T0 = time.time(); n = 0; N = len(PAIRS) * len(COSTS) * len(MODES) * len(SEEDS)
for pn in PAIRS:
    spec = specs[pn]
    for tc in COSTS:
        for mn, tr in MODES.items():
            for seed in SEEDS:
                n += 1; key = (pn, tc, mn, seed)
                done_curve = key in curves and len(curves[key]) == len(CHECKPOINTS)
                if done_curve and agent_stem(pn, tc, mn, seed, CHECKPOINTS[-1]).with_suffix('.zip').exists():
                    continue
                agent = make_ppo(train_factory(spec, tr, seed, tc), seed); pts = []; done = 0
                for ck in CHECKPOINTS:
                    agent.learn(total_timesteps=ck - done); done = ck
                    e = eval_checkpoint(agent, spec, tr, tc); e['steps'] = ck; pts.append(e)
                    agent.save(str(agent_stem(pn, tc, mn, seed, ck)))      # persist this checkpoint's policy
                agent.close(); curves[key] = pts; CURVES_PKL.write_bytes(pickle.dumps(curves))
                print(f"[{n}/{N}] {pn:<6} {COSTLABEL[tc]:<26} {mn:<11} seed{seed}  "
                      f"final synth {pts[-1]['synth']:+.2f} / val {pts[-1]['val']:+.2f}  "
                      f"({(time.time() - T0) / 60:.1f} min)", flush=True)
print(f"DONE -> curves {CURVES_PKL}  |  agents {MODEL_DIR} ({len(CHECKPOINTS)} checkpoints x {N} configs)")"""

PLOT = r"""curves = pickle.loads(CURVES_PKL.read_bytes())
CKS = [c // 1000 for c in CHECKPOINTS]


def agg(pn, tc, mn, metric):                          # mean +/- std over seeds, per checkpoint
    M = [[p[metric] for p in curves[(pn, tc, mn, seed)]] for seed in SEEDS if (pn, tc, mn, seed) in curves]
    if not M:
        return np.full(len(CKS), np.nan), np.full(len(CKS), np.nan)
    M = np.array(M, float)
    sd = np.nanstd(M, 0, ddof=1) if M.shape[0] > 1 else np.zeros(M.shape[1])
    return np.nanmean(M, 0), sd


# (title, y-axis label, synthetic key, validation key, filename tag, scale)
PANELS = [('Annualized Sharpe', 'Annualized Sharpe', 'synth', 'val', 'sharpe', 1.0),
          ('Annualized return', 'Annualized return (%)', 'synth_ret', 'val_ret', 'annret', 100.0)]
for pn in PAIRS:
    for title, ylab, skey, vkey, tag, sc in PANELS:
        fig, ax = plt.subplots(len(COSTS), 2, figsize=(13, 4.6 * len(COSTS)), squeeze=False)
        for i, tc in enumerate(COSTS):
            for j, (key, lab) in enumerate([(skey, 'Synthetic'), (vkey, 'Validation (2019)')]):
                a = ax[i][j]
                for mn in MODES:
                    mu, sd = agg(pn, tc, mn, key)
                    a.plot(CKS, sc * mu, '-o', color=CCOL[mn], lw=2, label=mn.capitalize())
                    a.fill_between(CKS, sc * (mu - sd), sc * (mu + sd), color=CCOL[mn], alpha=0.15)
                a.axhline(0, color='grey', lw=0.6); a.set_xlabel('Training steps (k)')
                a.set_ylabel(ylab); a.set_title(f'{COSTLABEL[tc]} -- {lab}'); a.legend(fontsize=8)
        fig.suptitle(f'{title} vs budget -- {pn} ({len(SEEDS)} seeds, mean ± std)', fontsize=13)
        fig.tight_layout(); fig.savefig(FIGDIR / f"nb20_{tag}_{pn.replace('/', '_')}.pdf", bbox_inches='tight'); plt.show()

rows = []
for pn in PAIRS:
    for tc in COSTS:
        for mn in MODES:
            for metric in ['synth', 'val', 'synth_ret', 'val_ret']:
                mu, sd = agg(pn, tc, mn, metric)
                for ci, ck in enumerate(CHECKPOINTS):
                    rows.append(dict(pair=pn, cost_bps=tc, mode=mn, metric=metric, steps=ck,
                                     mean=mu[ci], std=sd[ci]))
SWEEP = pd.DataFrame(rows); SWEEP.to_csv(RES_DIR / 'curves_summary.csv', index=False)
print(f"figures -> {FIGDIR} (nb20_sharpe_*.pdf, nb20_annret_*.pdf)   |   summary -> {RES_DIR / 'curves_summary.csv'}")"""

PEAK = r"""# Look-ahead-free early-stop budget = checkpoint maximising the seed-mean VALIDATION metric (2019).
for metric, lab, sc, suf in [('val', 'Sharpe', 1.0, ''), ('val_ret', 'ann.return', 100.0, '%')]:
    print(f"\n== peak validation {lab} ==")
    for pn in PAIRS:
        for tc in COSTS:
            for mn in MODES:
                mu, _ = agg(pn, tc, mn, metric)
                bi = int(np.nanargmax(mu)) if np.isfinite(mu).any() else -1
                txt = f"{CHECKPOINTS[bi] // 1000}k ({sc * mu[bi]:+.2f}{suf})" if bi >= 0 else 'n/a'
                print(f"  {pn:<6} {COSTLABEL[tc]:<26} {mn:<11} @ {txt}")"""

VERDICT = r"""## How to read it

Two metrics, two figures per pair: **annualized Sharpe** and **annualized return**. In each, the **left
column is synthetic** (training distribution) and the **right column is validation (2019)**; rows are
**without / with** transaction costs; the two lines are **constrained** (green) and **free** (blue) with
the ±std seed band.

The budget to lock is the **validation peak** (printed above) -- read it off the *annualized-return*
curve first (it tracks the log-return objective the agent actually optimises) and cross-check against
Sharpe. The overfitting signature is synthetic climbing while validation rolls over. Because the budget
is chosen on 2019 and **not** on 2020-2023, applying it in the final experiments is leakage-free.

*Caveat:* validation is a single year (2019, 6 windows), so the signal is noisier than the 8-window
test -- prefer a budget on a **plateau** of the validation curve rather than a sharp argmax. Compare the
two cost rows (do costs move the peak earlier?) and the two modes (does the lower-capacity constrained
agent peak earlier/flatter than the free agent -- the regularization story?)."""


def build():
    return [
        md(INTRO),
        code(CONFIG),
        md("## Per-pair calibration (DGP fit on 2015-2018; validation = 2019; episode length ~ 12 half-lives)"),
        code(SETUP),
        md("## Builders + checkpoint evaluation (synthetic = 50 fresh episodes; validation = rolling 6m in 2019, net of cost)"),
        code(BUILDERS),
        md("## Train once to 500k per config, evaluating + saving the agent at every checkpoint (resumable)"),
        code(TRAIN),
        md("## Learning curves: synthetic vs validation, per pair -- Sharpe and annualized return (saved to figs/)"),
        code(PLOT),
        md("## Look-ahead-free early-stop budget (peak validation metric)"), code(PEAK),
        md(VERDICT),
    ]


if __name__ == '__main__':
    out = Path(__file__).resolve().parent / '20_budget_sweep.ipynb'
    write_nb(out, build())
    print(f"wrote {out.name}")
