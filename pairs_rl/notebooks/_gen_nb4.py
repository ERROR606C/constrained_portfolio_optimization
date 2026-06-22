"""Generator for 04_results_visualization.ipynb.

Builds a presentation notebook that loads the walk-forward CSV outputs and
renders summary tables + figures. Run:  python pairs_rl/notebooks/_gen_nb4.py
"""
from __future__ import annotations

from _nb_common import ROOT, PROJ_ROOT_SETUP, md, code, write_nb


SETUP = '''%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except Exception:
    sns.set_theme(style="whitegrid")
mpl.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 11, "legend.fontsize": 9,
})

# Consistent colour per transaction-cost condition.
COST_PALETTE = {0.0: "#4C72B0", 10.0: "#C44E52"}

# Auto-discover every walk_forward_* output folder with a per_run.csv.
# Edit RESULT_DIRS to rename labels or restrict which result sets are shown.
_discovered = sorted(
    d for d in ROOT.glob("walk_forward*")
    if (d / "per_run.csv").exists() and "smoke" not in d.name.lower()
)
RESULT_DIRS = {d: (d.name.replace("walk_forward_", "") or "baseline")
               for d in _discovered}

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
'''


LOAD = '''METRICS = {
    "cum_return":    "Cumulative return",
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
        x["source"] = label
        if "algo" not in x.columns:
            x["algo"] = "ppo"   # runs created before the --algo column existed
        frames.append(x)
    if not frames:
        raise FileNotFoundError(
            "No per_run.csv found under walk_forward* dirs. "
            "Run `python -m pairs_rl.walk_forward_eval ...` first."
        )
    df = pd.concat(frames, ignore_index=True)
    df["cost_bps"] = df["cost_bps"].astype(float)
    return df

df = load_runs(RESULT_DIRS)
print(f"{len(df)} runs loaded")
print(f"  sources : {sorted(df['source'].unique())}")
print(f"  algos   : {sorted(df['algo'].unique())}")
print(f"  costs   : {sorted(df['cost_bps'].unique())} bps")
print(f"  folds   : {df['fold_id'].nunique()}   seeds: {df['seed'].nunique()}")
df.head()
'''


SUMMARY = '''def summary_table(df, metrics=METRICS, by=("source", "cost_bps")):
    """Mean +/- std for every metric, one row per (source, cost)."""
    g = df.groupby(list(by))
    n = g.size()
    cols, mean = {}, None
    for key, label in metrics.items():
        mean, std = g[key].mean(), g[key].std()
        cols[label] = [f"{m:+.3f} \\u00b1 {s:.3f}" for m, s in zip(mean, std)]
    tbl = pd.DataFrame(cols, index=mean.index)
    tbl.insert(0, "n", n.values)
    return tbl

summary_table(df)
'''


BARS = '''def grouped_bar(ax, df, metric, group="source", hue="cost_bps"):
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
fig.suptitle("Out-of-sample performance by condition", y=1.02)
fig.tight_layout()
maybe_save(fig, "perf_by_condition")
plt.show()
'''


DIST = '''fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, metric in zip(axes, ["ann_sharpe", "cum_return"]):
    sns.boxplot(data=df, x="source", y=metric, hue="cost_bps",
                palette=COST_PALETTE, ax=ax, fliersize=0)
    sns.stripplot(data=df, x="source", y=metric, hue="cost_bps",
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
    sources = sorted(df["source"].unique())
    fig, axes = plt.subplots(1, len(sources), figsize=(6.5 * len(sources), 4.2),
                             squeeze=False, sharey=True)
    for ax, src in zip(axes[0], sources):
        sub = df[df["source"] == src]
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
        ax.set_title(f"{src}: {METRICS[metric]} per fold")
        ax.set_xlabel("fold_id")
        ax.legend(title="cost")
    fig.tight_layout()
    return fig

fig = per_fold_plot(df, "cum_return")
maybe_save(fig, "per_fold_cum_return")
plt.show()
'''


PAIRED = '''def paired_diff(df, metrics=METRICS):
    """For matched (source, fold, seed): metric(max cost) - metric(min cost)."""
    costs = sorted(df["cost_bps"].unique())
    if len(costs) < 2:
        print("Only one cost condition present - paired effect not applicable.")
        return None
    lo, hi = costs[0], costs[-1]
    keys = ["source", "fold_id", "seed"]
    a = df[df.cost_bps == hi].set_index(keys)
    b = df[df.cost_bps == lo].set_index(keys)
    common = a.index.intersection(b.index)
    diff = (a.loc[common, list(metrics)] - b.loc[common, list(metrics)]).reset_index()
    diff.attrs.update(lo=lo, hi=hi)
    return diff

pdiff = paired_diff(df)
if pdiff is not None:
    lo, hi = pdiff.attrs["lo"], pdiff.attrs["hi"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric in zip(axes, ["cum_return", "ann_sharpe"]):
        sns.boxplot(data=pdiff, x="source", y=metric, ax=ax,
                    color="#8172B3", fliersize=0)
        sns.stripplot(data=pdiff, x="source", y=metric, ax=ax,
                      color="black", size=3, alpha=0.5)
        ax.axhline(0, color="red", lw=1, ls="--")
        ax.set_title(f"delta {METRICS[metric]}  ({hi:.0f} - {lo:.0f} bps)")
        ax.set_ylabel("with-cost minus without-cost")
    fig.suptitle("Paired transaction-cost effect (same fold & seed)", y=1.02)
    fig.tight_layout()
    maybe_save(fig, "paired_cost_effect")
    plt.show()

    print("Mean paired difference (with - without cost):")
    cols = ["cum_return", "ann_sharpe", "cost_paid", "mean_turnover"]
    print(pdiff.groupby("source")[cols].mean().round(4).to_string())
'''


BETA = '''beta_by_fold = (df.drop_duplicates(["source", "fold_id"])
                  .groupby("fold_id")["beta"].mean().sort_index())

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(beta_by_fold.index, beta_by_fold.values, "o-", color="#55A868", lw=2)
for fid, b in beta_by_fold.items():
    ax.annotate(f"{b:.2f}", (fid, b), textcoords="offset points",
                xytext=(0, 9), ha="center", fontsize=9)
ax.set_xticks(beta_by_fold.index)
ax.set_xlabel("fold_id")
ax.set_ylabel("Johansen beta (fit on train window)")
ax.set_title("Cointegration hedge-ratio stability across folds")
ax.margins(y=0.2)
fig.tight_layout()
maybe_save(fig, "beta_stability")
plt.show()
'''


cells = [
    md("# Walk-forward validation - results\n"
       "\n"
       "Visual summary of the constrained pairs-trading experiments produced by "
       "`pairs_rl.walk_forward_eval`. Each **run** is one (fold x seed x cost) "
       "cell: an agent trained on a rolling train window and evaluated on the "
       "held-out test window under a gross-exposure constraint.\n"
       "\n"
       "**How to use**\n"
       "1. Produce result folders, e.g. "
       "`python -m pairs_rl.walk_forward_eval --algo ppo --out walk_forward_ppo`.\n"
       "2. The next cell auto-discovers every `walk_forward_*` folder containing a "
       "`per_run.csv`; edit `RESULT_DIRS` to rename labels or drop sets.\n"
       "3. Run all cells top-to-bottom.\n"
       "\n"
       "All metrics are **out-of-sample** (test windows only); error bars are the "
       "standard error of the mean across runs."),
    code(PROJ_ROOT_SETUP),
    code(SETUP),
    md("## Load runs\n"
       "Combines the per-run CSVs into one tidy table. A `source` column tags "
       "each result folder; an `algo` column is back-filled to `ppo` for runs "
       "created before the `--algo` flag existed."),
    code(LOAD),
    md("## Summary table\n"
       "Mean ± standard deviation of each metric, per result set and "
       "transaction-cost condition (`n` = number of runs aggregated)."),
    code(SUMMARY),
    md("## Performance by condition\n"
       "Mean cumulative return and annualised Sharpe, with standard-error bars. "
       "A flat-at-zero or negative bar means the constrained agent does not "
       "profit out-of-sample under that condition."),
    code(BARS),
    md("## Distribution of outcomes\n"
       "Box = inter-quartile range; points = individual runs. Shows whether a "
       "result is a consistent tendency or driven by a few extreme folds/seeds."),
    code(DIST),
    md("## Per-fold breakdown\n"
       "The aggregate hides strong time-variation. Each fold is a different "
       "train/test period, so this reveals which market regimes the agent "
       "survives and which it does not."),
    code(PERFOLD),
    md("## Paired transaction-cost effect\n"
       "For each matched `(fold, seed)`, the metric *with* cost minus the metric "
       "*without* cost. Because the only thing that changes is the cost penalty, "
       "this isolates its causal impact (dashed red line = no effect)."),
    code(PAIRED),
    md("## Cointegration stability\n"
       "The Johansen hedge ratio is re-fit on each fold's training window. A "
       "ratio that swings across folds indicates the pair's relationship drifts "
       "over time - an independent driver of out-of-sample losses."),
    code(BETA),
]


if __name__ == "__main__":
    out = ROOT / "04_results_visualization.ipynb"
    write_nb(out, cells)
    print("wrote", out)
