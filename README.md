# RL for Pairs Trading — constrained vs. free portfolio optimisation

*CSE3000 Research Project.*

We cast **pairs trading** as a continuous **portfolio-sizing** problem and train PPO agents to
allocate capital between two cointegrated stocks and a risk-free asset. We compare a
**constrained** agent — forced into the market-neutral hedged structure $w_t = h_t[1,-\beta]$ —
against a **free** agent that weights the two legs independently, train both on a market simulator
calibrated to each real pair, and evaluate them **out of sample** on real data, **with and without
transaction costs**, against the classical $z$-score rule.

## What's in here

```
pairs_rl/                  # the framework (infrastructure)
  data/                    # yfinance loader + calibrated regime-switching synthetic DGP
  action/                  # action translators: hedged (constrained) and polar (free)
  state/  reward/  env/    # state builder, reward functions (log, net_log, dsr, …), gym env
  agent/                   # PPO agent wrapper (Stable-Baselines3)
  env_factory.py           # picklable env factory (for SubprocVecEnv parallel training)
  train_eval.py            # single train+evaluate entry point
  walk_forward_eval.py     # rolling walk-forward evaluation
  verify.py                # quick wiring sanity check
  notebooks/               # experiments + their generators (_gen_*.py)
models/                    # saved agents (.zip/.pkl, gitignored) + result CSVs
.cache/                    # market data, auto-downloaded and cached (gitignored)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r pairs_rl/requirements.txt
```

## Data

Price data is pulled from Yahoo Finance the first time a `(tickers, window)` is requested and cached
under `.cache/pairs_rl/` (gitignored, regenerable). No manual download is needed — just an internet
connection on first use.

## Key notebooks (`pairs_rl/notebooks/`)

| Notebook | What it does |
|---|---|
| `20_budget_sweep.ipynb` | Training-budget selection — validation learning curves (calibrate 2015–2018, validate 2019). |
| `28_results_presentation.ipynb` | Main out-of-sample results (2020–2023), **no** transaction costs. |
| `29_results_tc.ipynb` | Same, **net of 10 bps**. |
| `30_sim_vs_real_2019.ipynb` | Synthetic-vs-real sanity check (simulated vs. real V/MA 2019). |

Several notebooks are generated from a single source of truth — run the matching generator from inside
`pairs_rl/notebooks/` to (re)build them, e.g.:

```bash
cd pairs_rl/notebooks
python _gen_results.py     # -> 28_results_presentation.ipynb, 29_results_tc.ipynb
python _gen_nb20.py        # -> 20_budget_sweep.ipynb
python _gen_nb30.py        # -> 30_sim_vs_real_2019.ipynb
```

Figures are written to `pairs_rl/notebooks/figs/`.

## Reproduce

1. **Sanity check:** `python -m pairs_rl.verify`
2. **Train** (the slow part): run the notebooks / training scripts. PPO is trained on the synthetic DGP;
   trained agents are saved under `models/…` (`.zip` policy + `.vecnorm.pkl` normaliser) so they can be
   re-evaluated load-only without retraining.
3. **Evaluate:** re-run the results notebooks; they load the saved agents and roll them out on the real
   out-of-sample windows.

## Trained models

The trained agents are large binaries and are **not** committed (see `.gitignore`). Retrain via the
notebooks, or download the released weights and drop them into `models/` (link to be added in the
GitHub Release).

## AI Usage disclosure

Claude Opus 4.8 was used in support of development of the notebooks and code boilerplate.
