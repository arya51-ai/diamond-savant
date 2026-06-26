"""
bootstrap_prop_data.py
----------------------
Cold-start: generate prop model training datasets from existing DB data so
train_prop_models.py has something to train on.

Run once before the first retrain:
    python bootstrap_prop_data.py

Outputs (CSV, appended if already exist):
    storage/datasets/hr_dataset.csv
    storage/datasets/hits_dataset.csv
    storage/datasets/k_dataset.csv
    storage/datasets/rbi_dataset.csv
    storage/datasets/nrfi_dataset.csv
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "storage/db/ds_predictions.db"
DATASET_DIR = BASE_DIR / "storage/datasets"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _write(df: pd.DataFrame, name: str) -> None:
    path = DATASET_DIR / f"{name}_dataset.csv"
    if path.exists():
        existing = pd.read_csv(path)
        df = pd.concat([existing, df], ignore_index=True).drop_duplicates()
    df.to_csv(path, index=False)
    logger.info("Wrote %d rows → %s", len(df), path)


# ---------------------------------------------------------------------------
# HR dataset  (source: players Statcast table)
# ---------------------------------------------------------------------------

def bootstrap_hr() -> None:
    """Extract HR predictions + detail JSON from predictions table as HR features."""
    import json as _json
    rows = []
    with _conn() as conn:
        cursor = conn.execute(
            "SELECT date, title, subtitle, score, prob, detail FROM predictions WHERE type='HR'"
        )
        for row in cursor:
            rec: dict = {
                "game_date": row[0],
                "title": row[1],
                "subtitle": row[2],
                "score": row[3],
                "prob": row[4],
            }
            detail = row[5]
            if detail:
                try:
                    d = _json.loads(detail) if isinstance(detail, str) else detail
                    rec.update({k: v for k, v in d.items() if isinstance(v, (int, float, str))})
                except Exception:
                    pass
            rows.append(rec)

    if not rows:
        logger.warning("No HR rows in predictions table")
        return

    df = pd.DataFrame(rows)
    # Target: score >= 60 means a strong HR signal (proxy label until real outcomes)
    if "score" in df.columns:
        df["hit_hr"] = (df["score"] >= 60).astype(int)
    else:
        df["hit_hr"] = (df["prob"] >= 0.5).astype(int)
    _write(df, "hr")


# ---------------------------------------------------------------------------
# K / Hits / RBI  (source: predictions table detail JSON)
# ---------------------------------------------------------------------------

_PROP_TYPE_MAP = {
    "k":    "K",
    "hits": "HITS",
    "rbi":  "RBI",
}

# Detail JSON key that holds projected value for each prop type
_PROJ_KEY_MAP = {
    "k":    ("projected_strikeouts", "proj_ks"),
    "hits": ("projected_hits", "proj_hits"),
    "rbi":  ("projected_rbi", "proj_rbi"),
}


def _parse_predictions_for_prop(prop: str) -> pd.DataFrame:
    db_type = _PROP_TYPE_MAP[prop]
    proj_keys = _PROJ_KEY_MAP[prop]
    rows = []
    with _conn() as conn:
        cursor = conn.execute(
            "SELECT date, title, score, prob, detail FROM predictions WHERE type=?",
            (db_type,),
        )
        for row in cursor:
            rec: dict = {
                "prediction_date": row[0],
                "title": row[1],
                "score": row[2],
                "prob": row[3],
            }
            detail = row[4]
            if detail:
                try:
                    d = json.loads(detail) if isinstance(detail, str) else detail
                    for k, v in d.items():
                        if isinstance(v, (int, float, str)):
                            rec[k] = v
                    # Normalise projected value column name
                    for pk in proj_keys:
                        if pk in d:
                            rec[f"proj_{prop}"] = d[pk]
                            break
                except Exception:
                    pass
            rows.append(rec)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Proxy label: score >= 60 = positive class
    if "score" in df.columns:
        df[prop] = (df["score"] >= 60).astype(int)
    else:
        df[prop] = (df["prob"] >= 0.5).astype(int)

    return df


def bootstrap_k() -> None:
    df = _parse_predictions_for_prop("k")
    if df.empty:
        logger.warning("No K prop records found in predictions table")
        return
    _write(df, "k")


def bootstrap_hits() -> None:
    df = _parse_predictions_for_prop("hits")
    if df.empty:
        logger.warning("No Hits prop records found in predictions table")
        return
    _write(df, "hits")


def bootstrap_rbi() -> None:
    df = _parse_predictions_for_prop("rbi")
    if df.empty:
        logger.warning("No RBI prop records found in predictions table")
        return
    _write(df, "rbi")


# ---------------------------------------------------------------------------
# NRFI  (source: historical_games)
# ---------------------------------------------------------------------------

def bootstrap_nrfi() -> None:
    # Try pulling from historical_games (no_hr column = proxy for NRFI)
    with _conn() as conn:
        try:
            df = pd.read_sql_query(
                """
                SELECT
                    date            AS game_date,
                    home_team,
                    away_team,
                    no_hr           AS nrfi
                FROM historical_games
                WHERE date IS NOT NULL
                  AND no_hr IS NOT NULL
                ORDER BY date
                """,
                conn,
            )
        except Exception as exc:
            logger.warning("NRFI bootstrap from historical_games failed: %s", exc)
            df = pd.DataFrame()

    if df.empty:
        # Fallback: derive from predictions table
        import json as _json
        rows = []
        with _conn() as conn:
            cursor = conn.execute(
                "SELECT date, score, prob, detail FROM predictions WHERE type='NRFI'"
            )
            for row in cursor:
                rec: dict = {"prediction_date": row[0], "score": row[1], "prob": row[2]}
                if row[3]:
                    try:
                        d = _json.loads(row[3]) if isinstance(row[3], str) else row[3]
                        for k, v in d.items():
                            if isinstance(v, (int, float)):
                                rec[k] = v
                    except Exception:
                        pass
                rows.append(rec)
        df = pd.DataFrame(rows)
        if df.empty:
            logger.warning("No NRFI data available for bootstrap")
            return
        df["nrfi"] = (df["score"] >= 60).astype(int)
    else:
        df["nrfi"] = df["nrfi"].astype(int)

    _write(df, "nrfi")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("=== Diamond Savant prop data bootstrap ===")
    bootstrap_hr()
    bootstrap_k()
    bootstrap_hits()
    bootstrap_rbi()
    bootstrap_nrfi()
    logger.info("Bootstrap complete. Check storage/datasets/ for output CSVs.")
    logger.info("Now run: python retrain_models_v2.py --all")
