"""Shared helpers for the notebook generators."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text,
    }


def write_nb(path: Path, cells: list) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(nb, indent=1))


PROJ_ROOT_SETUP = '''import sys, os
from pathlib import Path

def _project_root():
    p = Path.cwd()
    while p != p.parent:
        if (p / "pairs_rl").is_dir():
            return p
        p = p.parent
    return Path.cwd()

ROOT = _project_root()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
print("project root:", ROOT)
'''
