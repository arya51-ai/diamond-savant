#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from features import (
    HITS_PROP_FEATURE_COLUMNS,
    HR_PROP_FEATURE_COLUMNS,
    K_PROP_FEATURE_COLUMNS,
    NRFI_PROP_FEATURE_COLUMNS,
    RBI_PROP_FEATURE_COLUMNS,
    coerce_feature_row,
)
from paths import DB_PATH, MODEL_DATASET_DIR


OUT_DIR = MODEL_DATASET_DIR


def safe_float(value: Any, default: float | None = None) -> float | None:
    if value is None or isinstance(value, bool):
        return default
    try:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "null", "n/a", "na", "--", "-"}:
            return default
        return float(text)
    except (TypeError, ValueError):
        return default


def settled_result_to_int(value: Any) -> int | None:
    text = str(value or "").strip().lower()
    if text in {"win", "won", "cash"}:
        return 1
    if text in {"loss", "lost"}:
        return 0
    return None


def json_dict(value: Any) -> dict[str, Any]:
    try:
        payload = json.loads(value or "{}")
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def dataset_frame(rows: list[dict[str, Any]], feature_names: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        columns = ["date", "target", *feature_names]
        return pd.DataFrame(columns=columns)
    for feature_name in feature_names:
        if feature_name not in frame.columns:
            frame[feature_name] = 0.0
    ordered = frame[["date", "target", *feature_names]].copy()
    ordered[feature_names] = ordered[feature_names].fillna(0.0)
    return ordered


def parse_hr_row(row: sqlite3.Row) -> dict[str, Any] | None:
    detail = json_dict(row["detail"])
    feature_row = coerce_feature_row(detail.get("model_features") or {}, HR_PROP_FEATURE_COLUMNS)
    target = settled_result_to_int(row["result"])
    if target is None:
        return None
    return {"date": row["date"], "target": target, **feature_row}


def parse_hits_rbi_row(row: sqlite3.Row, feature_names: list[str]) -> dict[str, Any] | None:
    detail = json_dict(row["detail"])
    feature_row = coerce_feature_row(detail.get("model_features") or {}, feature_names)
    target = safe_float(row["correct"])
    if target is None:
        return None
    return {"date": row["date"], "target": int(target), **feature_row}


def parse_surface_row(row: sqlite3.Row, feature_names: list[str]) -> dict[str, Any] | None:
    detail = json_dict(row["detail"])
    feature_row = coerce_feature_row(detail.get("model_features") or {}, feature_names)
    target = safe_float(row["correct"])
    if target is None:
        return None
    return {"date": row["date"], "target": int(target), **feature_row}


def load_hr_dataset(con: sqlite3.Connection) -> pd.DataFrame:
    rows = con.execute(
        """
        SELECT date, result, detail
        FROM hr_bets
        WHERE selected = 1 AND settled = 1
        ORDER BY date
        """
    ).fetchall()
    parsed = [row for row in (parse_hr_row(item) for item in rows) if row]
    return dataset_frame(parsed, HR_PROP_FEATURE_COLUMNS)


def load_prediction_results_dataset(con: sqlite3.Connection, prop_type: str, feature_names: list[str]) -> pd.DataFrame:
    rows = con.execute(
        """
        SELECT p.date, r.correct, p.detail
        FROM predictions p
        JOIN results r ON r.prediction_id = p.id
        WHERE p.type = ? AND r.correct IN (0, 1)
        ORDER BY p.date
        """,
        (prop_type,),
    ).fetchall()
    parsed = [row for row in (parse_hits_rbi_row(item, feature_names) for item in rows) if row]
    return dataset_frame(parsed, feature_names)


def load_surface_dataset(con: sqlite3.Connection, prop_type: str, feature_names: list[str]) -> pd.DataFrame:
    rows = con.execute(
        """
        SELECT p.date, r.correct, p.detail
        FROM predictions p
        JOIN results r ON r.prediction_id = p.id
        WHERE p.type = ? AND r.correct IN (0, 1)
        ORDER BY p.date
        """,
        (prop_type,),
    ).fetchall()
    parsed = [row for row in (parse_surface_row(item, feature_names) for item in rows) if row]
    return dataset_frame(parsed, feature_names)


def build_prop_datasets(db_path: Path = DB_PATH) -> dict[str, pd.DataFrame]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        def safe_loader(loader, *args):
            try:
                return loader(con, *args)
            except sqlite3.Error:
                return pd.DataFrame()
        return {
            "hr": safe_loader(load_hr_dataset),
            "hits": safe_loader(load_prediction_results_dataset, "HITS", HITS_PROP_FEATURE_COLUMNS),
            "rbi": safe_loader(load_prediction_results_dataset, "RBI", RBI_PROP_FEATURE_COLUMNS),
            "k": safe_loader(load_surface_dataset, "K", K_PROP_FEATURE_COLUMNS),
            "nrfi": safe_loader(load_surface_dataset, "NRFI", NRFI_PROP_FEATURE_COLUMNS),
        }
    finally:
        con.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Diamond Savant prop-model datasets from SQLite history")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--prop", choices=["all", "hr", "hits", "rbi", "k", "nrfi"], default="all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    datasets = build_prop_datasets(args.db)
    selected = datasets.items() if args.prop == "all" else [(args.prop, datasets[args.prop])]
    for name, frame in selected:
        path = args.out_dir / f"{name}_dataset.csv"
        frame.to_csv(path, index=False)
        print(f"{name}: rows={len(frame)} -> {path}")


if __name__ == "__main__":
    main()
