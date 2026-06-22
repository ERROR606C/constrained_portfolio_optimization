"""Generates 01_data_and_beta.ipynb."""
from __future__ import annotations

from ._nb_common import ROOT, PROJ_ROOT_SETUP, md, code, write_nb


cells = [
    md(
        "# Pairs data & cointegration\n"
        "\n"
        "Explore the PSX / MPC pair: raw prices, the Johansen-fit hedge ratio beta, "
        "the resulting spread, and the rolling features used as RL state "
        "(`z_score`, `dz`, `spread_vol`).\n"
        "\n"
        "Run `pip install -r pairs_rl/requirements.txt` first. The notebook will reuse "
        "anything cached under `.cache/pairs_rl/` so it can run offline."
    ),
    code(PROJ_ROOT_SETUP),
    code(
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "\n"
        "from pairs_rl.data import YFinanceCointegratedPair, fit_johansen_beta\n"
        "\n"
        "%matplotlib inline\n"
        "plt.rcParams['figure.figsize'] = (12, 4)\n"
        "plt.rcParams['axes.grid'] = True\n"
        "plt.rcParams['grid.alpha'] = 0.3\n"
    ),
    md("## 1. Load PSX / MPC daily closes"),
    code(
        "TICKERS = ('PSX', 'MPC')\n"
        "START, END = '2018-01-01', '2024-01-01'\n"
        "CACHE_DIR = ROOT / '.cache' / 'pairs_rl'\n"
        "\n"
        "pair = YFinanceCointegratedPair(\n"
        "    tickers=TICKERS, start=START, end=END,\n"
        "    zscore_window=50, cache_dir=CACHE_DIR,\n"
        ")\n"
        "pair.reset()   # triggers download/cache load + Johansen fit\n"
        "prices = pd.DataFrame(pair._prices, index=pair._dates, columns=list(TICKERS))\n"
        "print(f'loaded {len(prices)} trading days,  beta(Johansen) = {pair.beta:.4f}')\n"
        "prices.head()\n"
    ),
    md("### Raw close prices"),
    code(
        "fig, axes = plt.subplots(1, 2, figsize=(14, 4))\n"
        "prices[TICKERS[0]].plot(ax=axes[0], color='C0', title=f'{TICKERS[0]} close')\n"
        "prices[TICKERS[1]].plot(ax=axes[1], color='C1', title=f'{TICKERS[1]} close')\n"
        "for ax in axes: ax.set_xlabel('')\n"
        "plt.tight_layout(); plt.show()\n"
    ),
    md("### Rebased to 1.0 - visual co-movement"),
    code(
        "norm = prices / prices.iloc[0]\n"
        "ax = norm.plot(figsize=(12, 4), title=f'{TICKERS[0]} vs {TICKERS[1]} (rebased to 1.0)')\n"
        "ax.axhline(1.0, color='black', alpha=0.3)\n"
        "ax.set_xlabel('')\n"
        "plt.tight_layout(); plt.show()\n"
    ),
    md(
        "## 2. Johansen cointegration\n"
        "\n"
        "We normalise the strongest cointegration eigenvector so the leading "
        "coefficient is 1:\n"
        "\n"
        "`spread_t = log(P_A_t) - beta * log(P_B_t)`"
    ),
    code(
        "log_prices = np.log(prices.values)\n"
        "beta = fit_johansen_beta(log_prices[:, 0], log_prices[:, 1])\n"
        "spread = log_prices[:, 0] - beta * log_prices[:, 1]\n"
        "spread_s = pd.Series(spread, index=prices.index, name='spread')\n"
        "print(f'beta = {beta:.4f}')\n"
        "print(f'spread:  mean={spread.mean():+.4f}   std={spread.std():.4f}')\n"
    ),
    code(
        "fig, ax = plt.subplots(figsize=(13, 4))\n"
        "spread_s.plot(ax=ax, color='C2', label='spread')\n"
        "mu, sd = spread.mean(), spread.std()\n"
        "ax.axhline(mu, color='black', linestyle='--', alpha=0.5, label='mean')\n"
        "ax.fill_between(spread_s.index, mu - sd, mu + sd, alpha=0.12, color='C2', label='+/-1sigma')\n"
        "ax.fill_between(spread_s.index, mu - 2*sd, mu + 2*sd, alpha=0.06, color='C2', label='+/-2sigma')\n"
        "ax.set_title(f'spread = log({TICKERS[0]}) - {beta:.3f} * log({TICKERS[1]})')\n"
        "ax.set_xlabel(''); ax.legend(loc='best')\n"
        "plt.tight_layout(); plt.show()\n"
    ),
    md("## 3. Rolling state features (`z_score`, `dz`, `spread_vol`)"),
    code(
        "feat = pd.DataFrame({\n"
        "    'z_score': pair._features['z_score'],\n"
        "    'dz': pair._features['dz'],\n"
        "    'spread_vol': pair._features['spread_vol'],\n"
        "}, index=prices.index).iloc[pair.zscore_window:]\n"
        "feat.tail()\n"
    ),
    code(
        "fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)\n"
        "\n"
        "feat['z_score'].plot(ax=axes[0], color='C0')\n"
        "for lvl, c in [(0, 'black'), (2, 'red'), (-2, 'red'), (1, 'orange'), (-1, 'orange')]:\n"
        "    axes[0].axhline(lvl, color=c, alpha=0.4 if abs(lvl)==0 else 0.3,\n"
        "                    linestyle='--' if abs(lvl) else '-')\n"
        "axes[0].set_title('rolling z-score (50d)')\n"
        "\n"
        "feat['dz'].plot(ax=axes[1], color='C1')\n"
        "axes[1].axhline(0, color='black', alpha=0.4)\n"
        "axes[1].set_title('dz  (z-score velocity)')\n"
        "\n"
        "feat['spread_vol'].plot(ax=axes[2], color='C2')\n"
        "axes[2].set_title('rolling spread volatility (50d std)')\n"
        "axes[2].set_xlabel('')\n"
        "plt.tight_layout(); plt.show()\n"
    ),
    md(
        "## 4. Stationarity check on the spread (ADF)\n"
        "\n"
        "An ADF p-value below ~0.05 is consistent with the spread being stationary, "
        "which is what you want from a cointegrated pair."
    ),
    code(
        "from statsmodels.tsa.stattools import adfuller\n"
        "\n"
        "adf_stat, p_value, _, n_obs, crit, _ = adfuller(spread, regression='c')\n"
        "print(f'ADF statistic : {adf_stat:+.4f}')\n"
        "print(f'p-value       : {p_value:.4f}')\n"
        "print(f'n observations: {n_obs}')\n"
        "print('critical values:')\n"
        "for level, cv in crit.items():\n"
        "    print(f'    {level:>5s}: {cv:+.4f}')\n"
    ),
    md(
        "## 5. What feeds the agent\n"
        "\n"
        "The framework's `StateBuilder` will hand the RL policy the concatenation of "
        "`(z_score, dz, spread_vol, position_signal, position_gross)` at each step. "
        "That's all the agent sees, plus its current position. The next notebook trains "
        "PPO against exactly this observation and visualises the resulting allocation."
    ),
]

write_nb(ROOT / "01_data_and_beta.ipynb", cells)
