"""Lightweight on-disk store for trained-agent experiments.

Every notebook run persists, under the repo root:

    models/<tag>.zip              the sb3 model (PPOAgent/A2CAgent .save)
    models/<tag>.vecnorm.pkl      the VecNormalize statistics
    experiment_results/<tag>__train.csv   per-step in-sample rollout
    experiment_results/<tag>__test.csv    per-step out-of-sample rollout
    experiment_results/manifest.json      one entry per <tag> (config + metrics + paths)

The companion "compare everything" notebook just reads ``manifest.json`` plus
the per-step CSVs to overlay every configuration (ppo/a2c x constraint x cost)
in one place — no need to reload models or re-run rollouts.

CSV + JSON are used on purpose: they load from any kernel without the optional
``pyarrow`` dependency that parquet needs.

Pick a unique, dot-free ``tag`` per configuration, e.g.
``ppo_levered_cost10`` or ``ppo_partial_cost0``. Dots break the model-path
suffix handling in ``*Agent.save``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _find_root() -> Path:
    """Walk up from CWD until we find the folder containing ``pairs_rl``."""
    p = Path.cwd()
    while p != p.parent:
        if (p / "pairs_rl").is_dir():
            return p
        p = p.parent
    return Path.cwd()


ROOT = _find_root()
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "experiment_results"
MANIFEST = RESULTS_DIR / "manifest.json"


def model_path(tag: str) -> Path:
    """Return ``models/<tag>`` (no extension); pass to ``agent.save(str(...))``.

    ``agent.save`` writes ``<tag>.zip`` (model) and ``<tag>.vecnorm.pkl``
    (normalisation stats). The tag must be dot-free.
    """
    if "." in tag:
        raise ValueError(f"tag must be dot-free (got {tag!r}) — dots break .save()")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return MODELS_DIR / tag


def save_rollout(tag: str, split: str, df: pd.DataFrame) -> str:
    """Persist a per-step rollout frame. ``split`` is 'train' or 'test'."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{tag}__{split}.csv"
    df.to_csv(out)
    return str(out)


def _load_manifest() -> list[dict]:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return []


def register_run(meta: dict[str, Any]) -> None:
    """Insert/replace the manifest entry for ``meta['tag']`` (idempotent)."""
    if "tag" not in meta:
        raise ValueError("meta must contain a 'tag' key")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    entries = [e for e in _load_manifest() if e.get("tag") != meta["tag"]]
    entries.append(meta)
    MANIFEST.write_text(json.dumps(entries, indent=2, default=str))


# ----- read-side helpers (for the compare-everything notebook) -------------

def load_manifest_df() -> pd.DataFrame:
    """All registered runs as a DataFrame (one row per tag)."""
    return pd.DataFrame(_load_manifest())


def load_rollout(tag: str, split: str) -> pd.DataFrame:
    """Re-load a per-step rollout frame saved by ``save_rollout``."""
    path = RESULTS_DIR / f"{tag}__{split}.csv"
    return pd.read_csv(path, index_col=0, parse_dates=True)
