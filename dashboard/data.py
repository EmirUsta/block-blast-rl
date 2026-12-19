"""Dashboard data loaders — TB scalars + eval JSONs.

Tüm I/O burada; Streamlit page tarafına temiz DataFrame döner.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=64)
def _read_tb_event_dir(run_dir_str: str) -> pd.DataFrame:
    """tbparse ile tek bir TB run'ından scalars dataframe."""
    from tbparse import SummaryReader

    run_dir = Path(run_dir_str)
    if not run_dir.exists():
        return pd.DataFrame(columns=["step", "tag", "value", "run_name"])
    sr = SummaryReader(str(run_dir), pivot=False, extra_columns={"dir_name"})
    df = sr.scalars
    if df is None or df.empty:
        return pd.DataFrame(columns=["step", "tag", "value", "run_name"])
    df = df.copy()
    df["run_name"] = run_dir.name
    return df[["step", "tag", "value", "run_name"]]


def load_tb_scalars(runs_dir: str | Path, run_filter: list[str] | None = None) -> pd.DataFrame:
    """Tüm TB run'larını scan et, scalars dataframe'i birleştir.

    Args:
        runs_dir: TB log root (örn. logs/tensorboard/)
        run_filter: None ise tüm run'lar; yoksa sadece bu adlardaki dirler.
    """
    runs_dir = Path(runs_dir)
    if not runs_dir.exists():
        return pd.DataFrame(columns=["step", "tag", "value", "run_name"])
    frames = []
    for child in sorted(runs_dir.iterdir()):
        if not child.is_dir():
            continue
        if run_filter and child.name not in run_filter:
            # Suffix _1, _2 toleransı: prefix match
            if not any(child.name.startswith(rf) for rf in run_filter):
                continue
        try:
            df = _read_tb_event_dir(str(child))
            if not df.empty:
                frames.append(df)
        except Exception:
            continue
    if not frames:
        return pd.DataFrame(columns=["step", "tag", "value", "run_name"])
    return pd.concat(frames, ignore_index=True)


def load_eval_jsons(eval_dir: str | Path) -> pd.DataFrame:
    """eval_results/*.json → satır = eval kaydı."""
    eval_dir = Path(eval_dir)
    if not eval_dir.exists():
        return pd.DataFrame()
    rows = []
    for jp in sorted(eval_dir.glob("*.json")):
        try:
            with open(jp, "r", encoding="utf-8") as f:
                rec = json.load(f)
            rec["_file"] = jp.name
            rows.append(rec)
        except Exception:
            continue
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def latest_step_for_run(runs_dir: str | Path, run_name: str) -> int | None:
    """Live monitor için: bir run'ın en son TB step'i."""
    df = _read_tb_event_dir(str(Path(runs_dir) / run_name))
    if df.empty:
        return None
    return int(df["step"].max())
