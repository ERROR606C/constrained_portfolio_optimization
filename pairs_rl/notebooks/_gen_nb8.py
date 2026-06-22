"""Generator for 08_validation_summary.ipynb.

A reading/presentation notebook for the *tier-3* walk-forward validation
(train-once on the synthetic DGP -> evaluate a frozen agent across every real
OOS fold, beta re-fit per fold). It:

  * auto-discovers result folders (both `wf_*` and `walk_forward_*`),
  * prints the precomputed summaries (summary.csv / by_fold.csv / paired.csv),
  * recomputes tidy tables + comparison figures from per_run.csv.

The primary axis is the **constraint config** (one folder per translator, e.g.
wf_constrained / wf_partial / wf_levered); transaction cost is the secondary
(hue) axis.

Run:  python pairs_rl/notebooks/_gen_nb8.py
"""
from __future__ import annotations

from _nb_common import ROOT, PROJ_ROOT_SETUP, md, code, write_nb


SETUP = '''%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except Exception:
    sns.set_theme(style="whitegrid")
mpl.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 11, "legend.fontsize": 9,
})
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)

# Consistent colour per transaction-cost condition.
COST_PALETTE = {0.0: "#4C72B0", 10.0: "#C44E52"}

def _clean_label(name):
    for prefix in ("wf_", "walk_forward_"):
        if name.startswith(prefix):
            return name[len(prefix):] or "baseline"
    return name or "baseline"

# Auto-discover every result folder (wf_* or walk_forward_*) with a per_run.csv.
# Edit RESULT_DIRS to rename labels or restrict which configs are shown.
_patterns = ("wf_*", "walk_forward_*")
_discovered = sorted({
    d for pat in _patterns for d in ROOT.glob(pat)
    if (d / "per_run.csv").exists() and "smoke" not in d.name.lower()
}, key=lambda p: p.name)
RESULT_DIRS = {d: _clean_label(d.name) for d in _discovered}

SAVE_FIGS = False                 # set True to write PNGs to figures/
FIG_DIR = ROOT / "figures"

def maybe_save(fig, name):
    if SAVE_FIGS:
        FIG_DIR.mkdir(exist_ok=True)
        fig.savefig(FIG_DIR / f"{name}.png")
        print("saved", FIG_DIR / f"{name}.png")

print("Result sets found:")
for d, lbl in RESULT_DIRS.items():
    print(f"  [{lbl}]  <-  {d.name}")
if not RESULT_DIRS:
    print("  (none) -- run e.g. "
          "`python -m pairs_rl.walk_forward_eval --translator constrained "
          "--out wf_constrained` first.")
'''


RAW = '''# Read the summaries exactly as walk_forward_eval wrote them. This is the
# fastest way to eyeball a single config without any recomputation.
for d, label in RESULT_DIRS.items():
    print(f"\\n========== {label}   ({d.name}) ==========")
    for name in ("summary.csv", "by_fold.csv", "paired.csv"):
        f = d / name
        if f.exists():
            print(f"\\n--- {name} ---")
            display(pd.read_csv(f))
        else:
            print(f"\\n--- {name}  (missing) ---")
'''


LOAD = '''METRICS = {
    "cum_return":    "Cumulative return",
    "net_logret":    "Net log-return",
    "gross_logret":  "Gross log-return",
    "ann_sharpe":    "Annualised Sharpe",
    "max_drawdown":  "Max drawdown",
    "mean_turnover": "Mean turnover",
    "cost_paid":     "Transaction cost paid",
    "hit_rate":      "Hit rate",
}

def load_runs(result_dirs):
    frames = []
    for d, label in result_dirs.items():
        f = d / "per_run.csv"
        if not f.exists():
            continue
        x = pd.read_csv(f)
        x["config"] = label
        if "algo" not in x.columns:
            x["algo"] = "ppo"
        frames.append(x)
    if not frames:
        raise FileNotFoundError(
            "No per_run.csv found. Run `python -m pairs_rl.walk_forward_eval "
            "--translator <constrained|partial|levered> --out wf_<name>` first."
        )
    df = pd.concat(frames, ignore_index=True)
    df["cost_bps"] = df["cost_bps"].astype(float)
    return df

df = load_runs(RESULT_DIRS)
print(f"{len(df)} eval rows loaded")
print(f"  configs : {sorted(df['config'].unique())}")
print(f"  costs   : {sorted(df['cost_bps'].unique())} bps")
print(f"  folds   : {df['fold_id'].nunique()}   seeds: {df['seed'].nunique()}")
df.head()
'''


SUMMARY = '''def summary_table(df, metrics=METRICS, by=("config", "cost_bps")):
    """Mean +/- std for every metric, one row per (config, cost)."""
    g = df.groupby(list(by))
    n = g.size()
    cols, mean = {}, None
    for key, label in metrics.items():
        if key not in df.columns:
            continue
        mean, std = g[key].mean(), g[key].std()
        cols[label] = [f"{m:+.3f} \\u00b1 {s:.3f}" for m, s in zip(mean, std)]
    tbl = pd.DataFrame(cols, index=mean.index)
    tbl.insert(0, "n", n.values)
    return tbl

summary_table(df)
'''


BARS = '''def grouped_bar(ax, df, metric, group="config", hue="cost_bps"):
    groups = sorted(df[group].unique())
    hues = sorted(df[hue].unique())
    width = 0.8 / max(1, len(hues))
    x = np.arange(len(groups))
    for i, h in enumerate(hues):
        means, errs = [], []
        for grp in groups:
            s = df[(df[group] == grp) & (df[hue] == h)][metric].dropna()
            means.append(s.mean() if len(s) else np.nan)
            errs.append(s.std() / np.sqrt(len(s)) if len(s) > 1 else 0.0)
        offset = (i - (len(hues) - 1) / 2) * width
        color = COST_PALETTE.get(h) if hue == "cost_bps" else None
        ax.bar(x + offset, means, width, yerr=errs, capsize=3,
               label=(f"{h:.0f} bps" if hue == "cost_bps" else str(h)),
               color=color, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(METRICS.get(metric, metric))
    ax.set_xlabel(group)
    ax.legend(title=("cost" if hue == "cost_bps" else hue), frameon=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
grouped_bar(axes[0], df, "cum_return")
grouped_bar(axes[1], df, "ann_sharpe")
axes[0].set_ylabel("mean \\u00b1 s.e.m.")
fig.suptitle("Out-of-sample performance by constraint config", y=1.02)
fig.tight_layout()
maybe_save(fig, "perf_by_config")
plt.show()
'''


BEHAVIOR = '''# Behaviour panel (RQ2): if the cost penalty changes *decisions* rather than
# just subtracting a fee, the GROSS return / turnover should differ across cost
# conditions. If gross & turnover are flat across cost, the penalty is pure drag.
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
grouped_bar(axes[0], df, "gross_logret")
grouped_bar(axes[1], df, "mean_turnover")
axes[0].set_ylabel("mean \\u00b1 s.e.m.")
fig.suptitle("Does the cost penalty change behaviour? (gross return & turnover)",
             y=1.02)
fig.tight_layout()
maybe_save(fig, "behavior_by_config")
plt.show()
'''


DIST = '''fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, metric in zip(axes, ["ann_sharpe", "cum_return"]):
    sns.boxplot(data=df, x="config", y=metric, hue="cost_bps",
                palette=COST_PALETTE, ax=ax, fliersize=0)
    sns.stripplot(data=df, x="config", y=metric, hue="cost_bps",
                  palette=COST_PALETTE, ax=ax, dodge=True, size=3,
                  alpha=0.5, legend=False)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(METRICS[metric] + " - spread across runs")
    ax.legend(title="cost", loc="best")
fig.suptitle("Distribution of outcomes (each point = one fold x seed)", y=1.02)
fig.tight_layout()
maybe_save(fig, "distribution")
plt.show()
'''


PERFOLD = '''def per_fold_plot(df, metric="cum_return"):
    configs = sorted(df["config"].unique())
    fig, axes = plt.subplots(1, len(configs), figsize=(6.5 * len(configs), 4.2),
                             squeeze=False, sharey=True)
    for ax, cfg in zip(axes[0], configs):
        sub = df[df["config"] == cfg]
        folds = sorted(sub["fold_id"].unique())
        hues = sorted(sub["cost_bps"].unique())
        width = 0.8 / max(1, len(hues))
        x = np.arange(len(folds))
        for i, h in enumerate(hues):
            means = [sub[(sub.fold_id == f) & (sub.cost_bps == h)][metric].mean()
                     for f in folds]
            ax.bar(x + (i - (len(hues) - 1) / 2) * width, means, width,
                   label=f"{h:.0f} bps", color=COST_PALETTE.get(h),
                   edgecolor="black", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(folds)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{cfg}: {METRICS[metric]} per fold")
        ax.set_xlabel("fold_id")
        ax.legend(title="cost")
    fig.tight_layout()
    return fig

fig = per_fold_plot(df, "cum_return")
maybe_save(fig, "per_fold_cum_return")
plt.show()
'''


PAIRED = '''def paired_diff(df, metrics=METRICS):
    """For matched (config, fold, seed): metric(max cost) - metric(min cost)."""
    costs = sorted(df["cost_bps"].unique())
    if len(costs) < 2:
        print("Only one cost condition present - paired effect not applicable.")
        return None
    lo, hi = costs[0], costs[-1]
    keys = ["config", "fold_id", "seed"]
    use = [m for m in metrics if m in df.columns]
    a = df[df.cost_bps == hi].set_index(keys)
    b = df[df.cost_bps == lo].set_index(keys)
    common = a.index.intersection(b.index)
    diff = (a.loc[common, use] - b.loc[common, use]).reset_index()
    diff.attrs.update(lo=lo, hi=hi)
    return diff

pdiff = paired_diff(df)
if pdiff is not None:
    lo, hi = pdiff.attrs["lo"], pdiff.attrs["hi"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric in zip(axes, ["cum_return", "mean_turnover"]):
        sns.boxplot(data=pdiff, x="config", y=metric, ax=ax,
                    color="#8172B3", fliersize=0)
        sns.stripplot(data=pdiff, x="config", y=metric, ax=ax,
                      color="black", size=3, alpha=0.5)
        ax.axhline(0, color="red", lw=1, ls="--")
        ax.set_title(f"delta {METRICS[metric]}  ({hi:.0f} - {lo:.0f} bps)")
        ax.set_ylabel("with-cost minus without-cost")
    fig.suptitle("Paired transaction-cost effect (same config, fold & seed)",
                 y=1.02)
    fig.tight_layout()
    maybe_save(fig, "paired_cost_effect")
    plt.show()

    print("Mean paired difference (with - without cost):")
    cols = [c for c in ["cum_return", "gross_logret", "cost_paid", "mean_turnover",
                        "ann_sharpe"] if c in pdiff.columns]
    print(pdiff.groupby("config")[cols].mean().round(4).to_string())
'''


BETA = '''# beta is re-fit on each fold's real train window (look-ahead-safe). A ratio
# that swings across folds means the pair's cointegration drifts over time.
beta_by_fold = (df.drop_duplicates(["config", "fold_id"])
                  .groupby("fold_id")["beta"].mean().sort_index())

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(beta_by_fold.index, beta_by_fold.values, "o-", color="#55A868", lw=2)
for fid, b in beta_by_fold.items():
    ax.annotate(f"{b:.2f}", (fid, b), textcoords="offset points",
                xytext=(0, 9), ha="center", fontsize=9)
ax.set_xticks(beta_by_fold.index)
ax.set_xlabel("fold_id")
ax.set_ylabel("Johansen beta (fit per fold)")
ax.set_title("Cointegration hedge-ratio stability across folds")
ax.margins(y=0.2)
fig.tight_layout()
maybe_save(fig, "beta_stability")
plt.show()
'''


cells = [
    md("# Tier-3 validation - results summary\n"
       "\n"
       "Reads the walk-forward outputs from `pairs_rl.walk_forward_eval` "
       "(`--source synthetic`). Each agent is **trained once** on the synthetic "
       "regime DGP (calibrated on the real train window) and then **evaluated, "
       "frozen, across every real out-of-sample fold**, with the Johansen "
       "hedge-ratio re-fit per fold. One row per `(config, fold, seed, cost)`.\n"
       "\n"
       "**How to use**\n"
       "1. Produce one result folder per constraint, e.g.\n"
       "   `python -m pairs_rl.walk_forward_eval --translator constrained --out wf_constrained`\n"
       "   (then `--translator partial --out wf_partial`, `--translator levered --out wf_levered`).\n"
       "2. The setup cell auto-discovers every `wf_*` / `walk_forward_*` folder "
       "with a `per_run.csv`; edit `RESULT_DIRS` to rename or drop sets.\n"
       "3. Run all cells top-to-bottom.\n"
       "\n"
       "Primary axis = **constraint config** (the translator); secondary axis = "
       "transaction cost. All metrics are out-of-sample; error bars are the "
       "standard error of the mean across runs."),
    code(PROJ_ROOT_SETUP),
    code(SETUP),
    md("## 1. Raw summaries (as written to disk)\n"
       "Displays `summary.csv`, `by_fold.csv` and `paired.csv` for each config "
       "verbatim - no recomputation. Quickest read for a single run."),
    code(RAW),
    md("## 2. Load per-run table\n"
       "Combines every `per_run.csv` into one tidy frame for the figures below. "
       "A `config` column tags each result folder."),
    code(LOAD),
    md("## 3. Summary table\n"
       "Mean +/- standard deviation of each metric, per config and cost "
       "condition (`n` = runs aggregated)."),
    code(SUMMARY),
    md("## 4. Performance by config\n"
       "Mean cumulative return and annualised Sharpe with standard-error bars. "
       "**Caveat:** with ~75 tradeable days per fold the Sharpe estimates are "
       "very noisy - read the return bars first."),
    code(BARS),
    md("## 5. Does the cost penalty change behaviour? (RQ2)\n"
       "If the penalty only subtracts a fee, **gross** return and **turnover** "
       "are flat across cost conditions (pure drag). If the agent adapts, they "
       "diverge. This is the core behavioural test for the cost constraint."),
    code(BEHAVIOR),
    md("## 6. Distribution of outcomes\n"
       "Box = inter-quartile range; points = individual runs. Shows whether a "
       "result is a consistent tendency or driven by a few extreme folds/seeds."),
    code(DIST),
    md("## 7. Per-fold breakdown\n"
       "The aggregate hides strong time-variation. Each fold is a different real "
       "OOS period, so this reveals which market regimes the agent survives."),
    code(PERFOLD),
    md("## 8. Paired transaction-cost effect\n"
       "For each matched `(config, fold, seed)`, the metric *with* cost minus "
       "*without* cost. The only thing that changes is the cost penalty, so this "
       "isolates its causal impact (dashed red = no effect)."),
    code(PAIRED),
    md("## 9. Cointegration stability\n"
       "The Johansen hedge ratio re-fit on each fold's training window. A ratio "
       "that swings across folds indicates the pair's relationship drifts over "
       "time - an independent driver of out-of-sample losses."),
    code(BETA),
]


if __name__ == "__main__":
    out = ROOT / "08_validation_summary.ipynb"
    write_nb(out, cells)
    print("wrote", out)
