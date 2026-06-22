"""Generates constraint-study notebooks: 05 (levered) and 06 (partial).

Both mirror notebook 03's structure (PPO on PSX/MPC, transaction costs, the
z-score / 5%-compounding / long-both-0.5 benchmarks) but swap the sizing
constraint via the env factory's ``translator`` argument, and add:

  * an in-sample (training-window) performance chart after training,
  * the long-both-equal-weight benchmark on both splits,
  * proper artifact storage (model + per-step rollouts + manifest) via
    ``_experiment_store`` so every config can be compared later in one go.

Run as a module so the package-relative import resolves:
    python -m pairs_rl.notebooks._gen_nb_constraints
"""

from __future__ import annotations

from ._nb_common import ROOT, PROJ_ROOT_SETUP, md, code, write_nb


# --- reusable code blocks (string bodies shared across both notebooks) -----

IMPORTS = (
    "import numpy as np\n"
    "import pandas as pd\n"
    "import matplotlib.pyplot as plt\n"
    "\n"
    "from pairs_rl.agent import make_agent\n"
    "from pairs_rl.data import YFinanceCointegratedPair\n"
    "from pairs_rl.env_factory import make_pair_env_factory\n"
    "from pairs_rl.notebooks._experiment_store import (\n"
    "    model_path, save_rollout, register_run,\n"
    ")\n"
    "\n"
    "%matplotlib inline\n"
    "plt.rcParams['figure.figsize'] = (12, 4)\n"
    "plt.rcParams['axes.grid'] = True\n"
    "plt.rcParams['grid.alpha'] = 0.3\n"
)

# Helper functions live in the notebook so the train/test sections stay short.
HELPERS = (
    "def rollout(agent, env_fn, pair, max_steps=10_000):\n"
    "    \"\"\"Deterministic rollout -> (per-step DataFrame, n_steps).\"\"\"\n"
    "    env = env_fn()\n"
    "    obs, _ = env.reset(seed=0)\n"
    "    recs = []\n"
    "    for _ in range(max_steps):\n"
    "        action, _ = agent.predict(obs, deterministic=True)\n"
    "        obs, r, term, trunc, info = env.step(action)\n"
    "        recs.append({\n"
    "            'w': info['weights'].copy(),\n"
    "            'log_return': r,\n"
    "            'z_score': info['market_features']['z_score'],\n"
    "        })\n"
    "        if term or trunc:\n"
    "            break\n"
    "    n = len(recs)\n"
    "    W = np.stack([x['w'] for x in recs])\n"
    "    lr = np.array([x['log_return'] for x in recs])\n"
    "    z = np.array([x['z_score'] for x in recs])\n"
    "    idx = pd.Index(pair._dates[pair._burn_in: pair._burn_in + n], name='date')\n"
    "    df = pd.DataFrame({\n"
    "        f'w_{TICKERS[0]}': W[:, 0],\n"
    "        f'w_{TICKERS[1]}': W[:, 1],\n"
    "        'gross_exposure': np.abs(W).sum(axis=1),\n"
    "        'log_return': lr,\n"
    "        'cum_log_return': np.cumsum(lr),\n"
    "        'z_score': z,\n"
    "    }, index=idx)\n"
    "    return df, n\n"
    "\n"
    "def asset_returns(pair, n):\n"
    "    px = pair._prices[pair._burn_in: pair._burn_in + n + 1]\n"
    "    return np.diff(px, axis=0) / px[:-1]\n"
    "\n"
    "def benchmarks(df, rets):\n"
    "    \"\"\"Per-step log returns for the three reference strategies.\"\"\"\n"
    "    zs = df['z_score'].values\n"
    "    bw = np.empty((len(zs), 2))\n"
    "    for i, z in enumerate(zs):\n"
    "        if z < -1.0:   raw = np.array([1.0, -1.0])\n"
    "        elif z > 1.0:  raw = np.array([-1.0, 1.0])\n"
    "        else:          raw = np.array([0.5, -0.5])\n"
    "        bw[i] = raw / np.abs(raw).sum()\n"
    "    zlr = np.log1p((bw * rets).sum(axis=1))\n"
    "    lb = np.full((len(zs), 2), 0.5)              # long both, 0.5/0.5\n"
    "    lblr = np.log1p((lb * rets).sum(axis=1))\n"
    "    rf = np.full(len(zs), np.log(1.05) / 252)    # 5% annualised compounding\n"
    "    return {'z-score': zlr, 'long-both 0.5/0.5': lblr, '5% compounding': rf}\n"
    "\n"
    "def metrics(lr):\n"
    "    a = np.asarray(lr)\n"
    "    pv = np.exp(np.cumsum(a))\n"
    "    return {\n"
    "        'steps': int(len(a)),\n"
    "        'cum_return': float(np.exp(a.sum()) - 1.0),\n"
    "        'ann_sharpe': float(a.mean() / (a.std() + 1e-12) * np.sqrt(252)),\n"
    "        'max_drawdown': float((pv / np.maximum.accumulate(pv) - 1.0).min()),\n"
    "        'hit_rate': float((a > 0).mean()),\n"
    "    }\n"
    "\n"
    "_BCOLOR = {'z-score': 'C1', 'long-both 0.5/0.5': 'C3', '5% compounding': 'C2'}\n"
    "\n"
    "def plot_cum(df, bdict, title):\n"
    "    fig, ax = plt.subplots(figsize=(13, 4))\n"
    "    df['cum_log_return'].plot(ax=ax, label='PPO agent', color='C0', linewidth=1.8)\n"
    "    for k, v in bdict.items():\n"
    "        pd.Series(np.cumsum(v), index=df.index).plot(\n"
    "            ax=ax, label=k, color=_BCOLOR[k], linewidth=1.4,\n"
    "            linestyle='--' if k == '5% compounding' else '-')\n"
    "    ax.axhline(0, color='black', alpha=0.4)\n"
    "    ax.set_title(title); ax.legend(); ax.set_xlabel('')\n"
    "    plt.tight_layout(); plt.show()\n"
    "\n"
    "def metrics_table(df, bdict):\n"
    "    cols = {'PPO agent': metrics(df['log_return'].values)}\n"
    "    for k, v in bdict.items():\n"
    "        cols[k] = metrics(v)\n"
    "    return pd.DataFrame(cols).T\n"
    "\n"
    "def plot_weights(df, cap, cap_label):\n"
    "    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)\n"
    "    df[[f'w_{TICKERS[0]}', f'w_{TICKERS[1]}']].plot(ax=axes[0])\n"
    "    axes[0].axhline(0, color='black', alpha=0.4)\n"
    "    axes[0].set_title('portfolio weights')\n"
    "    df['gross_exposure'].plot(ax=axes[1], color='C3')\n"
    "    axes[1].axhline(cap, color='black', linestyle='--', alpha=0.5)\n"
    "    axes[1].set_title(f'gross exposure  (constraint: {cap_label})')\n"
    "    axes[1].set_xlabel('')\n"
    "    plt.tight_layout(); plt.show()\n"
)


def _config_cell(translator: str, cost_bps: float, tag: str) -> str:
    return (
        "# ---- experiment configuration (edit me) --------------------------------\n"
        f"TRANSLATOR          = {translator!r}   # 'partial' (||w||_1<=1) or 'levered' (||w||_1<=L_max)\n"
        f"TRANSACTION_COST_BPS = {cost_bps!r}   # set to 0.0 for the no-cost (nb-02-style) variant\n"
        "MAX_LEVERAGE        = 10.0   # only used when TRANSLATOR == 'levered'\n"
        "\n"
        "TICKERS = ('PSX', 'MPC')\n"
        "TRAIN_START, TRAIN_END = '2014-01-01', '2022-12-31'\n"
        "TEST_START,  TEST_END  = '2023-01-01', '2024-12-31'\n"
        "ZWINDOW = 50\n"
        "\n"
        "TRAIN_STEPS       = 1_000_000   # 100k is fast; 1M generalises noticeably better\n"
        "N_ENVS            = 4           # parallel SubprocVecEnv workers\n"
        "RANDOM_START_TRAIN = False      # False = full single-pass training (current 1M setup);\n"
        "                                # True  = random fixed-length windows (uniform coverage)\n"
        "EPISODE_LENGTH    = 252         # window length when RANDOM_START_TRAIN is True\n"
        "\n"
        "CACHE = ROOT / '.cache' / 'pairs_rl'\n"
        "# Unique, dot-free artifact tag. cost is encoded so 0bps/10bps don't collide.\n"
        f"TAG = f'ppo_{{TRANSLATOR}}_cost{{int(round(TRANSACTION_COST_BPS))}}'\n"
        "print('experiment tag:', TAG)\n"
    )


SPLIT_CELL = (
    "train_pair = YFinanceCointegratedPair(\n"
    "    tickers=TICKERS, start=TRAIN_START, end=TRAIN_END,\n"
    "    zscore_window=ZWINDOW, cache_dir=CACHE,\n"
    ")\n"
    "train_pair.reset()\n"
    "beta = train_pair.beta\n"
    "print(f'beta (train-fit Johansen) = {beta:.4f}')\n"
    "\n"
    "test_pair = YFinanceCointegratedPair(\n"
    "    tickers=TICKERS, start=TEST_START, end=TEST_END,\n"
    "    zscore_window=ZWINDOW, cache_dir=CACHE, beta=beta,\n"
    ")\n"
    "test_pair.reset()\n"
    "print(f'train days={len(train_pair._dates)}  test days={len(test_pair._dates)}')\n"
)


FACTORY_CELL = (
    "# All three factories share the SAME translator/cost/beta so train and test\n"
    "# are directly comparable; only the data window and reset policy differ.\n"
    "_common = dict(\n"
    "    tickers=TICKERS, beta=beta, zscore_window=ZWINDOW,\n"
    "    translator=TRANSLATOR, max_leverage=MAX_LEVERAGE,\n"
    "    transaction_cost_bps=TRANSACTION_COST_BPS, cache_dir=CACHE,\n"
    ")\n"
    "\n"
    "# LEARNING env over the train window.\n"
    "if RANDOM_START_TRAIN:\n"
    "    train_env_fn = make_pair_env_factory(\n"
    "        start=TRAIN_START, end=TRAIN_END,\n"
    "        random_start=True, min_episode_steps=EPISODE_LENGTH,\n"
    "        episode_length=EPISODE_LENGTH, random_start_seed=0, **_common)\n"
    "else:\n"
    "    train_env_fn = make_pair_env_factory(\n"
    "        start=TRAIN_START, end=TRAIN_END,\n"
    "        random_start=False, episode_length=None, **_common)\n"
    "\n"
    "# Full deterministic single-pass eval envs (in-sample + OOS).\n"
    "train_eval_env_fn = make_pair_env_factory(\n"
    "    start=TRAIN_START, end=TRAIN_END,\n"
    "    random_start=False, episode_length=None, **_common)\n"
    "test_env_fn = make_pair_env_factory(\n"
    "    start=TEST_START, end=TEST_END,\n"
    "    random_start=False, episode_length=None, **_common)\n"
)


TRAIN_CELL = (
    "N_STEPS = max(256, 1024 // N_ENVS)   # keep n_steps * N_ENVS ~= 1024 per update\n"
    "\n"
    "agent = make_agent(\n"
    "    'ppo', env_fn=train_env_fn, n_envs=N_ENVS,\n"
    "    normalize_obs=True, normalize_reward=True, seed=0,\n"
    "    ppo_kwargs={\n"
    "        'n_steps': N_STEPS, 'batch_size': 64, 'n_epochs': 10,\n"
    "        'learning_rate': 3e-4, 'gamma': 0.99, 'gae_lambda': 0.95,\n"
    "        'clip_range': 0.2, 'ent_coef': 0.0, 'verbose': 0,\n"
    "    },\n"
    ")\n"
    "agent.learn(total_timesteps=TRAIN_STEPS)\n"
    "\n"
    "# Save the model immediately so a long train is never lost to a later cell error.\n"
    "MP = model_path(TAG)\n"
    "agent.save(str(MP))\n"
    "print('saved model ->', str(MP) + '.zip')\n"
)


INSAMPLE_CELL = (
    "# Performance on the TRAINING window after training (in-sample sanity check).\n"
    "train_df, n_tr = rollout(agent, train_eval_env_fn, train_pair)\n"
    "tr_rets = asset_returns(train_pair, n_tr)\n"
    "tr_bench = benchmarks(train_df, tr_rets)\n"
    "plot_cum(train_df, tr_bench, 'in-sample cumulative log return (train window)')\n"
    "metrics_train = metrics(train_df['log_return'].values)\n"
    "metrics_table(train_df, tr_bench)\n"
)


OOS_CELL = (
    "# Performance on the held-out TEST window (out-of-sample).\n"
    "test_df, n_te = rollout(agent, test_env_fn, test_pair)\n"
    "te_rets = asset_returns(test_pair, n_te)\n"
    "te_bench = benchmarks(test_df, te_rets)\n"
    "plot_cum(test_df, te_bench, 'out-of-sample cumulative log return (test window)')\n"
    "metrics_test = metrics(test_df['log_return'].values)\n"
    "metrics_table(test_df, te_bench)\n"
)


WEIGHTS_CELL = (
    "# Gross-exposure check — the cap depends on the active constraint.\n"
    "if TRANSLATOR == 'levered':\n"
    "    cap, cap_label = MAX_LEVERAGE, f'||w||_1 <= {MAX_LEVERAGE:g} (leverage)'\n"
    "elif TRANSLATOR == 'partial':\n"
    "    cap, cap_label = 1.0, '||w||_1 <= 1 (partial deployment)'\n"
    "else:\n"
    "    cap, cap_label = 1.0, '||w||_1 == 1 (fully deployed)'\n"
    "plot_weights(test_df, cap, cap_label)\n"
)


STORE_CELL = (
    "# Persist rollouts + register this configuration in the shared manifest so the\n"
    "# compare-everything notebook can load every run (ppo/a2c x constraint x cost).\n"
    "train_csv = save_rollout(TAG, 'train', train_df)\n"
    "test_csv  = save_rollout(TAG, 'test',  test_df)\n"
    "register_run({\n"
    "    'tag': TAG,\n"
    "    'algo': 'ppo',\n"
    "    'translator': TRANSLATOR,\n"
    "    'cost_bps': TRANSACTION_COST_BPS,\n"
    "    'max_leverage': MAX_LEVERAGE if TRANSLATOR == 'levered' else None,\n"
    "    'tickers': list(TICKERS),\n"
    "    'train_window': [TRAIN_START, TRAIN_END],\n"
    "    'test_window': [TEST_START, TEST_END],\n"
    "    'beta': float(beta),\n"
    "    'zscore_window': ZWINDOW,\n"
    "    'train_steps': TRAIN_STEPS,\n"
    "    'n_envs': N_ENVS,\n"
    "    'random_start_train': RANDOM_START_TRAIN,\n"
    "    'episode_length': EPISODE_LENGTH if RANDOM_START_TRAIN else None,\n"
    "    'model_zip': str(MP) + '.zip',\n"
    "    'vecnorm': str(MP) + '.vecnorm.pkl',\n"
    "    'train_csv': train_csv,\n"
    "    'test_csv': test_csv,\n"
    "    'metrics_train': metrics_train,\n"
    "    'metrics_test': metrics_test,\n"
    "})\n"
    "agent.close()   # release SubprocVecEnv workers\n"
    "print('registered run', TAG, 'in experiment_results/manifest.json')\n"
)


def make_cells(translator: str, cost_bps: float, nb_title: str, tag: str) -> list:
    constraint_blurb = {
        "levered": (
            "The **levered** sizing constraint allows `||w||_1 <= L_max` (default 10x): "
            "the agent may scale gross exposure up to `MAX_LEVERAGE`, go flat, or anything "
            "between. A ruin termination ends the episode on a near-total wipeout."
        ),
        "partial": (
            "The **partial-deployment** sizing constraint allows `||w||_1 <= 1`: the agent "
            "can deploy up to 1x gross or sit (partially) flat — unlike the baseline "
            "`||w||_1 == 1` which forces full deployment every step."
        ),
    }[translator]
    return [
        md(
            f"# {nb_title}\n"
            "\n"
            f"{constraint_blurb}\n"
            "\n"
            "Pipeline: train PPO on PSX/MPC, then evaluate on **both** the training window "
            "(in-sample) and the held-out test window (out-of-sample), against three "
            "benchmarks — z-score mean reversion, 5% compounding, and **long-both 0.5/0.5**. "
            "The trained model and per-step rollouts are stored under `models/` and "
            "`experiment_results/` (keyed by `TAG`) for later cross-config comparison.\n"
            "\n"
            "Requires `pip install -r pairs_rl/requirements.txt`."
        ),
        code(PROJ_ROOT_SETUP),
        code(IMPORTS),
        md("## 1. Configuration"),
        code(_config_cell(translator, cost_bps, tag)),
        md("## 2. Train / test split with shared beta"),
        code(SPLIT_CELL),
        md("## 3. Environment factories (constraint via `translator`)"),
        code(FACTORY_CELL),
        md("## 4. Helper functions (rollout, benchmarks, metrics, plots)"),
        code(HELPERS),
        md(
            "## 5. Train PPO\n"
            "\n"
            "`TRAIN_STEPS = 1_000_000` is the real-run setting. 100k is much faster but, "
            "per our walk-forward observation, can underperform the 1M run substantially — "
            "a compute-vs-performance trade-off worth flagging as a limitation."
        ),
        code(TRAIN_CELL),
        md(
            "## 6. In-sample performance (training window)\n"
            "\n"
            "How the trained policy does back on the data it learned from — a ceiling/"
            "diagnostic, not a generalisation claim."
        ),
        code(INSAMPLE_CELL),
        md("## 7. Out-of-sample performance (test window)"),
        code(OOS_CELL),
        md("## 8. Weights & gross-exposure check"),
        code(WEIGHTS_CELL),
        md(
            "## 9. Store artifacts & register the run\n"
            "\n"
            "Writes the model (`models/<tag>.zip` + `.vecnorm.pkl`), the per-step train/"
            "test rollouts (`experiment_results/<tag>__{train,test}.csv`), and a manifest "
            "entry. The compare-everything notebook reads `manifest.json` to plot all "
            "configurations together."
        ),
        code(STORE_CELL),
    ]


if __name__ == "__main__":
    specs = [
        ("levered", 10.0, "05_agent_behavior_levered.ipynb",
         "Levered constraint (||w||_1 <= L_max)"),
        ("partial", 10.0, "06_agent_behavior_partial.ipynb",
         "Partial-deployment constraint (||w||_1 <= 1)"),
    ]
    for translator, cost_bps, fname, title in specs:
        tag = f"ppo_{translator}_cost{int(round(cost_bps))}"
        cells = make_cells(translator, cost_bps, title, tag)
        out = ROOT / fname
        write_nb(out, cells)
        print("wrote", out)
