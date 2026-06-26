#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sqlite3
import sys
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    matplotlib = None
    plt = None

try:
    import xgboost as xgb
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    xgb = None
    XGBClassifier = None

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from build_prop_dataset import build_prop_datasets
from features import (
    ML_FEATURE_COLUMNS,
    ML_NEUTRAL_DEFAULTS,
    NO_HR_FEATURE_COLUMNS,
    NO_HR_NEUTRAL_DEFAULTS,
    normalize_training_dataframe,
)
from train_prop_models import PROP_MODEL_CONFIG, train_prop_model_candidate
from paths import DB_PATH, MODEL_ARTIFACT_DIR, MODEL_REPORT_PATH, NO_HR_CALIBRATION_PLOT_PATH, RETRAIN_LOG_PATH


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = MODEL_ARTIFACT_DIR
LOG_PATH = RETRAIN_LOG_PATH
LOG_DIR = LOG_PATH.parent
LOCK_PATH = Path("/tmp/ds_retrain.lock")
REPORT_PATH = MODEL_REPORT_PATH
PROP_CALIBRATION_PATH = BASE_DIR / "ds_prop_calibration.json"

ACTIVE_ARTIFACTS = {
    "ml": BASE_DIR / "ds_trained_model.pkl",
    "no_hr": BASE_DIR / "no_hr_model.pkl",
    "hr": BASE_DIR / "hr_prop_model.pkl",
    "hits": BASE_DIR / "hits_prop_model.pkl",
    "rbi": BASE_DIR / "rbi_prop_model.pkl",
    "k": BASE_DIR / "k_prop_model.pkl",
    "nrfi": BASE_DIR / "nrfi_prop_model.pkl",
    "hr_calibration": BASE_DIR / "hr_calibration.json",
    "k_calibration": BASE_DIR / "k_calibration.json",
    "nrfi_calibration": BASE_DIR / "nrfi_calibration.json",
    "prop_calibration": PROP_CALIBRATION_PATH,
}

VERSIONED_ARTIFACTS = {
    "ml": ("ml_model", ".pkl"),
    "no_hr": ("no_hr_model", ".pkl"),
    "hr": ("hr_prop_model", ".pkl"),
    "hits": ("hits_prop_model", ".pkl"),
    "rbi": ("rbi_prop_model", ".pkl"),
    "k": ("k_prop_model", ".pkl"),
    "nrfi": ("nrfi_prop_model", ".pkl"),
    "hr_calibration": ("hr_calibration", ".json"),
    "k_calibration": ("k_calibration", ".json"),
    "nrfi_calibration": ("nrfi_calibration", ".json"),
    "prop_calibration": ("prop_calibration", ".json"),
}

MIN_ROWS = {
    "ml": 50,
    "no_hr": 20,
    "hr": 20,
    "hits": 20,
    "rbi": 20,
    "k": 20,
    "nrfi": 20,
    "hr_calibration": 20,
    "k_calibration": 20,
    "nrfi_calibration": 20,
    "prop_calibration": 20,
}

MIN_NEW_ROWS = {
    "ml": 5,
    "no_hr": 5,
    "hr": 5,
    "hits": 5,
    "rbi": 5,
    "k": 5,
    "nrfi": 5,
    "hr_calibration": 5,
    "k_calibration": 5,
    "nrfi_calibration": 5,
    "prop_calibration": 5,
}

TEST_MIN_ROWS = {
    "ml": 20,
    "no_hr": 20,
    "hr": 10,
    "hits": 10,
    "rbi": 10,
    "k": 10,
    "nrfi": 10,
    "hr_calibration": 10,
    "k_calibration": 10,
    "nrfi_calibration": 10,
    "prop_calibration": 10,
}

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("diamond_savant.retrain")
    logger.setLevel(getattr(logging, os.getenv("DS_LOG_LEVEL", "INFO").upper(), logging.INFO))
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [retrain] %(levelname)s %(message)s")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    file_handler = RotatingFileHandler(LOG_PATH, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


log = setup_logging()


@dataclass
class RunOptions:
    dry_run: bool
    test_mode: bool
    force: bool
    model_name: str | None
    ablation: bool = False


@dataclass
class GateResult:
    allowed: bool
    total_rows: int
    new_rows: int
    reason: str


def add_columns_if_missing(con: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    existing = {row[1] for row in con.execute(f"PRAGMA table_info({table})")}
    for name, sql_type in columns.items():
        if name not in existing:
            try:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")
                existing.add(name)
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc).lower():
                    raise
    con.commit()


def open_db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def ensure_schema(con: sqlite3.Connection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS model_metadata (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT NOT NULL,
            version INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            training_rows INTEGER,
            accuracy REAL,
            auc REAL,
            log_loss REAL,
            validation_metric TEXT,
            feature_importance TEXT,
            metrics_json TEXT,
            file_path TEXT,
            is_active INTEGER DEFAULT 0,
            notes TEXT
        )
        """
    )
    add_columns_if_missing(
        con,
        "model_metadata",
        {
            "training_rows": "INTEGER",
            "accuracy": "REAL",
            "auc": "REAL",
            "log_loss": "REAL",
            "validation_metric": "TEXT",
            "feature_importance": "TEXT",
            "metrics_json": "TEXT",
            "file_path": "TEXT",
            "is_active": "INTEGER DEFAULT 0",
            "notes": "TEXT",
        },
    )
    add_columns_if_missing(
        con,
        "historical_games",
        {
            "result_home_win": "INTEGER",
            "hr_count": "INTEGER",
            "no_hr": "INTEGER",
            "away_pitcher_hr_per_pa": "REAL",
            "home_pitcher_hr_per_pa": "REAL",
            "away_pitcher_barrel_allowed": "REAL",
            "home_pitcher_barrel_allowed": "REAL",
            "away_pitcher_hard_hit_allowed": "REAL",
            "home_pitcher_hard_hit_allowed": "REAL",
            "away_pitcher_avg_ev_allowed": "REAL",
            "home_pitcher_avg_ev_allowed": "REAL",
            "away_pitcher_whiff_rate_allowed": "REAL",
            "home_pitcher_whiff_rate_allowed": "REAL",
            "away_lineup_power": "REAL",
            "home_lineup_power": "REAL",
            "away_pitch_type_avg": "REAL",
            "home_pitch_type_avg": "REAL",
            "away_pitch_type_xwoba": "REAL",
            "home_pitch_type_xwoba": "REAL",
            "away_pitch_matchup": "REAL",
            "home_pitch_matchup": "REAL",
            "away_pitcher_flyball_rate": "REAL",
            "home_pitcher_flyball_rate": "REAL",
            "away_pitcher_kpct": "REAL",
            "home_pitcher_kpct": "REAL",
            "away_team_kpct": "REAL",
            "home_team_kpct": "REAL",
            "away_team_hr_per_pa": "REAL",
            "home_team_hr_per_pa": "REAL",
            "away_team_hr_allowed_per_pa": "REAL",
            "home_team_hr_allowed_per_pa": "REAL",
            "away_pitcher_recent_hr9": "REAL",
            "home_pitcher_recent_hr9": "REAL",
            "away_team_lhb_count": "REAL",
            "home_team_lhb_count": "REAL",
            "away_team_rhb_count": "REAL",
            "home_team_rhb_count": "REAL",
            "away_batter_ops_vs_hand": "REAL",
            "home_batter_ops_vs_hand": "REAL",
            "away_batter_ops_vs_hand_pa": "REAL",
            "home_batter_ops_vs_hand_pa": "REAL",
            "away_pitcher_hr9_vs_hand": "REAL",
            "home_pitcher_hr9_vs_hand": "REAL",
            "away_pitcher_hr9_vs_hand_bf": "REAL",
            "home_pitcher_hr9_vs_hand_bf": "REAL",
            "away_starter_days_rest": "REAL",
            "home_starter_days_rest": "REAL",
            "away_starter_last_pitch_count": "REAL",
            "home_starter_last_pitch_count": "REAL",
            "away_starter_innings_last_30d": "REAL",
            "home_starter_innings_last_30d": "REAL",
            "away_bullpen_era": "REAL",
            "home_bullpen_era": "REAL",
            "away_bullpen_fip": "REAL",
            "home_bullpen_fip": "REAL",
            "away_bullpen_k9": "REAL",
            "home_bullpen_k9": "REAL",
            "away_bullpen_hr9": "REAL",
            "home_bullpen_hr9": "REAL",
            "away_bullpen_whip": "REAL",
            "home_bullpen_whip": "REAL",
            "away_bullpen_barrel_allowed": "REAL",
            "home_bullpen_barrel_allowed": "REAL",
            "away_missing_top_power_bat_1": "INTEGER",
            "home_missing_top_power_bat_1": "INTEGER",
            "away_missing_top_power_bat_count": "INTEGER",
            "home_missing_top_power_bat_count": "INTEGER",
            "away_missing_primary_starter_flag": "INTEGER",
            "home_missing_primary_starter_flag": "INTEGER",
            "away_lineup_power_rolling": "REAL",
            "home_lineup_power_rolling": "REAL",
            "umpire_hr_rate": "REAL",
            "catcher_hr_suppression": "REAL",
            "wind_speed_out": "REAL",
            "temperature_f": "REAL",
            "humidity": "REAL",
            "precipitation": "REAL",
            "game_temperature": "REAL",
            "park_factor_hand": "REAL",
            "weather_boost": "REAL",
            "bullpen_fatigue_away": "REAL",
            "bullpen_fatigue_home": "REAL",
            "total_runs_line": "REAL",
            "home_win_prob": "REAL",
            "is_night_game": "REAL",
            "is_dome": "REAL",
            "is_playoff": "REAL",
            "home_pitcher_contact_quality": "REAL",
            "away_pitcher_contact_quality": "REAL",
            "home_bullpen_fatigue": "REAL",
            "away_bullpen_fatigue": "REAL",
            "home_pitcher_barrel_allowed": "REAL",
            "away_pitcher_barrel_allowed": "REAL",
            "home_pitcher_hard_hit_allowed": "REAL",
            "away_pitcher_hard_hit_allowed": "REAL",
            "home_pitcher_avg_ev_allowed": "REAL",
            "away_pitcher_avg_ev_allowed": "REAL",
            "home_pitcher_hr_per_pa": "REAL",
            "away_pitcher_hr_per_pa": "REAL",
            "home_pitcher_whiff_rate_allowed": "REAL",
            "away_pitcher_whiff_rate_allowed": "REAL",
            "umpire_rating": "REAL",
            "catcher_abs_score": "REAL",
            "is_abs": "REAL",
            "created_at": "TEXT",
        },
    )
    con.execute("CREATE INDEX IF NOT EXISTS idx_model_metadata_name_active ON model_metadata(model_name, is_active)")
    con.commit()


def latest_metadata(con: sqlite3.Connection, model_name: str) -> sqlite3.Row | None:
    return con.execute(
        """
        SELECT *
        FROM model_metadata
        WHERE model_name = ?
        ORDER BY version DESC, created_at DESC
        LIMIT 1
        """,
        (model_name,),
    ).fetchone()


def next_version(con: sqlite3.Connection, model_name: str) -> int:
    row = con.execute(
        "SELECT COALESCE(MAX(version), 0) AS version FROM model_metadata WHERE model_name = ?",
        (model_name,),
    ).fetchone()
    return int((row["version"] if row else 0) or 0) + 1


def versioned_path(model_name: str, version: int) -> Path:
    stem, suffix = VERSIONED_ARTIFACTS[model_name]
    return ARTIFACT_DIR / f"{stem}_v{version}{suffix}"


def artifact_relpath(path: Path) -> str:
    try:
        return str(path.relative_to(BASE_DIR))
    except ValueError:
        return str(path)


def update_symlink(canonical: Path, target: Path, *, dry_run: bool) -> None:
    if dry_run:
        return
    canonical.parent.mkdir(parents=True, exist_ok=True)
    relative_target = os.path.relpath(target, start=canonical.parent)
    temp_link = canonical.with_name(f".{canonical.name}.tmp")
    if temp_link.exists() or temp_link.is_symlink():
        temp_link.unlink()
    temp_link.symlink_to(relative_target)
    os.replace(temp_link, canonical)


def set_active_version(con: sqlite3.Connection, model_name: str, version: int, *, dry_run: bool) -> None:
    if dry_run:
        return
    con.execute("UPDATE model_metadata SET is_active = 0 WHERE model_name = ?", (model_name,))
    con.execute(
        "UPDATE model_metadata SET is_active = 1 WHERE model_name = ? AND version = ?",
        (model_name, version),
    )
    con.commit()


def write_metadata(
    con: sqlite3.Connection,
    *,
    model_name: str,
    version: int,
    training_rows: int,
    accuracy: float | None,
    auc: float | None,
    log_loss_value: float | None,
    file_path: Path,
    metrics_json: str,
    validation_metric: str | None,
    feature_importance: str | None,
    notes: str,
    dry_run: bool,
) -> None:
    if dry_run:
        return
    con.execute(
        """
        INSERT INTO model_metadata (
            model_name, version, created_at, training_rows, accuracy, auc, log_loss,
            validation_metric, feature_importance, metrics_json, file_path, is_active, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
        """,
        (
            model_name,
            version,
            utc_now_iso(),
            training_rows,
            accuracy,
            auc,
            log_loss_value,
            validation_metric,
            feature_importance,
            metrics_json,
            artifact_relpath(file_path),
            notes,
        ),
    )
    con.commit()


@contextmanager
def retrain_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()}\n")
        yield
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def enough_new_data(
    con: sqlite3.Connection,
    model_name: str,
    source_query: str,
    *,
    min_rows: int,
    min_new_rows: int,
    timestamp_column: str = "created_at",
) -> GateResult:
    total_rows = int((con.execute(f"SELECT COUNT(*) FROM ({source_query}) source").fetchone()[0]) or 0)
    last = latest_metadata(con, model_name)
    if last is None:
        allowed = total_rows >= min_rows
        return GateResult(allowed, total_rows, total_rows, "initial train" if allowed else f"needs {min_rows} rows")

    last_created = str(last["created_at"] or "")
    new_rows = int(
        (
            con.execute(
                f"SELECT COUNT(*) FROM ({source_query}) source WHERE datetime(source.{timestamp_column}) > datetime(?)",
                (last_created,),
            ).fetchone()[0]
        )
        or 0
    )
    allowed = total_rows >= min_rows and new_rows >= min_new_rows
    reason = "enough fresh rows" if allowed else f"needs {min_new_rows} new rows"
    return GateResult(allowed, total_rows, new_rows, reason)


def should_run_model(target: str, options: RunOptions) -> bool:
    return options.model_name in {None, "", "all", target}


def tail_test_frame(df: pd.DataFrame, *, max_rows: int = 100) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df.copy()
    return df.sort_values(df.columns[0]).tail(max_rows).copy()


def split_by_date(df: pd.DataFrame, date_column: str, target_column: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values([date_column]).reset_index(drop=True)
    unique_dates = ordered[date_column].dropna().unique().tolist()
    if len(unique_dates) < 6:
        cut = max(1, int(len(ordered) * 0.8))
        return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()
    holdout = set(unique_dates[max(1, int(len(unique_dates) * 0.8)):])
    train_df = ordered[~ordered[date_column].isin(holdout)].copy()
    valid_df = ordered[ordered[date_column].isin(holdout)].copy()
    if train_df[target_column].nunique() < 2 or valid_df[target_column].nunique() < 2:
        cut = max(1, int(len(ordered) * 0.8))
        return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()
    return train_df, valid_df


def evaluate_probabilities(y_true: pd.Series, probs: list[float]) -> dict[str, float | None]:
    if len(y_true) == 0:
        return {"accuracy": None, "auc": None, "log_loss": None, "precision": None, "recall": None, "f1": None, "brier": None}
    clipped = [min(0.999, max(0.001, float(prob))) for prob in probs]
    preds = [1 if prob >= 0.5 else 0 for prob in clipped]
    metrics: dict[str, float | None] = {
        "accuracy": float(accuracy_score(y_true, preds)),
        "auc": None,
        "log_loss": None,
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "brier": float(brier_score_loss(y_true, clipped)),
    }
    try:
        if y_true.nunique() > 1:
            metrics["auc"] = float(roc_auc_score(y_true, clipped))
    except Exception:
        metrics["auc"] = None
    try:
        metrics["log_loss"] = float(log_loss(y_true, clipped, labels=[0, 1]))
    except Exception:
        metrics["log_loss"] = None
    return metrics


def calibration_curve_points(y_true: pd.Series, probs: list[float], bins: int = 5) -> list[dict[str, float]]:
    if len(y_true) == 0:
        return []
    frame = pd.DataFrame({"y": y_true.astype(float), "prob": probs})
    frame["bucket"] = pd.cut(frame["prob"], bins=bins, labels=False, include_lowest=True)
    curve = []
    for bucket, sample in frame.groupby("bucket"):
        if sample.empty:
            continue
        curve.append(
            {
                "bucket": int(bucket),
                "predicted": round(float(sample["prob"].mean()), 4),
                "actual": round(float(sample["y"].mean()), 4),
                "sample_size": int(len(sample)),
            }
        )
    return curve


def load_active_artifact(model_name: str) -> dict[str, Any] | None:
    path = ACTIVE_ARTIFACTS.get(model_name)
    if not path or not path.exists() or path.suffix != ".pkl":
        return None
    try:
        with path.open("rb") as handle:
            artifact = pickle.load(handle)
        if isinstance(artifact, dict) and artifact.get("model") is not None:
            return artifact
    except Exception:
        return None
    return None


def evaluate_candidate_artifact(
    artifact: dict[str, Any],
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> dict[str, float | None]:
    feature_names = artifact.get("feature_names") or list(X_valid.columns)
    frame = X_valid.copy()
    for feature_name in feature_names:
        if feature_name not in frame.columns:
            frame[feature_name] = 0.0
    probs = artifact["model"].predict_proba(frame[feature_names])[:, 1]
    calibrator = artifact.get("calibrator")
    if calibrator is not None:
        try:
            probs = calibrator.predict(probs)
        except Exception:
            pass
    return evaluate_probabilities(y_valid, list(probs))


def evaluate_existing_model(
    model_name: str,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> dict[str, float | None]:
    artifact = load_active_artifact(model_name)
    if artifact is None:
        return {"accuracy": None, "auc": None, "log_loss": None}
    feature_names = artifact.get("feature_names") or list(X_valid.columns)
    for feature_name in feature_names:
        if feature_name not in X_valid.columns:
            X_valid[feature_name] = 0.0
    try:
        return evaluate_candidate_artifact(artifact, X_valid[feature_names], y_valid)
    except Exception:
        return {"accuracy": None, "auc": None, "log_loss": None}


def model_underperforms(
    new_metrics: dict[str, float | None],
    previous_metrics: dict[str, float | None],
    *,
    auc_drop_threshold: float = 0.02,
    accuracy_drop_threshold: float = 0.05,
) -> bool:
    new_auc = new_metrics.get("auc")
    old_auc = previous_metrics.get("auc")
    if new_auc is not None and old_auc is not None and (float(old_auc) - float(new_auc)) > auc_drop_threshold:
        return True
    new_accuracy = new_metrics.get("accuracy")
    old_accuracy = previous_metrics.get("accuracy")
    if new_accuracy is not None and old_accuracy is not None and (float(old_accuracy) - float(new_accuracy)) > accuracy_drop_threshold:
        return True
    return False


def summarize_feature_importance(model: Any, feature_names: list[str], limit: int = 10) -> list[dict[str, Any]]:
    values = getattr(model, "feature_importances_", None)
    if values is None:
        return []
    pairs = sorted(zip(feature_names, values), key=lambda item: item[1], reverse=True)
    return [
        {"feature": name, "importance": round(float(score), 6)}
        for name, score in pairs[:limit]
    ]


def summarize_shap_contributions(
    model: Any,
    X_valid: pd.DataFrame,
    feature_names: list[str],
    limit: int = 10,
) -> list[dict[str, Any]]:
    if xgb is None or X_valid.empty:
        return []
    try:
        sample = X_valid[feature_names].head(min(8, len(X_valid)))
        contribs = model.get_booster().predict(xgb.DMatrix(sample), pred_contribs=True)
    except Exception:
        return []
    if contribs is None or len(contribs) == 0:
        return []
    mean_abs = {}
    for idx, feature_name in enumerate(feature_names):
        values = [abs(float(row[idx])) for row in contribs]
        mean_abs[feature_name] = sum(values) / max(len(values), 1)
    top = sorted(mean_abs.items(), key=lambda item: item[1], reverse=True)[:limit]
    return [{"feature": name, "mean_abs_shap": round(value, 6)} for name, value in top]


def write_model_report(lines: list[str], *, dry_run: bool) -> None:
    if dry_run:
        return
    REPORT_PATH.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def save_calibration_plot(
    curve: list[dict[str, float]],
    *,
    path: Path,
    title: str,
    dry_run: bool,
) -> None:
    if dry_run or plt is None or not curve:
        return
    predicted = [point["predicted"] for point in curve]
    actual = [point["actual"] for point in curve]
    sample_sizes = [max(24, int(point.get("sample_size", 1)) * 8) for point in curve]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#7f8ea3", linewidth=1.2, label="Perfect calibration")
    ax.scatter(predicted, actual, s=sample_sizes, color="#39d98a", alpha=0.85, label="Validation buckets")
    ax.plot(predicted, actual, color="#39d98a", linewidth=1.4, alpha=0.7)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Predicted no-HR probability")
    ax.set_ylabel("Observed no-HR rate")
    ax.set_title(title)
    ax.grid(alpha=0.18)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def send_completion_notification(success: bool, message: str) -> None:
    webhook = os.getenv("DISCORD_WEBHOOK_URL")
    if not webhook:
        return
    payload = json.dumps({"content": f"{'✅' if success else '❌'} Diamond Savant retrain: {message}"}).encode("utf-8")
    request = urllib.request.Request(webhook, data=payload, headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(request, timeout=10).read()
    except Exception:
        log.warning("Discord webhook notification failed")


def best_xgb_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    *,
    model_name: str | None = None,
) -> tuple[Any, dict[str, Any], dict[str, float | None]]:
    if XGBClassifier is None:
        raise RuntimeError("xgboost is not installed")

    positive_count = int(y_train.sum())
    negative_count = int(len(y_train) - positive_count)
    scale_pos_weight = max(1.0, (negative_count / max(positive_count, 1)))
    if model_name == "no_hr":
        candidates = [
            {"max_depth": 2, "learning_rate": 0.04, "n_estimators": 120, "subsample": 0.9, "colsample_bytree": 0.8, "min_child_weight": 2},
            {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 180, "subsample": 0.85, "colsample_bytree": 0.8, "min_child_weight": 2},
            {"max_depth": 3, "learning_rate": 0.03, "n_estimators": 240, "subsample": 0.8, "colsample_bytree": 0.75, "min_child_weight": 3},
        ]
    else:
        candidates = [
            {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 200, "subsample": 0.9, "colsample_bytree": 0.9},
            {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 260, "subsample": 0.9, "colsample_bytree": 0.85},
            {"max_depth": 5, "learning_rate": 0.03, "n_estimators": 320, "subsample": 0.85, "colsample_bytree": 0.85},
        ]

    best_model = None
    best_params = None
    best_metrics = None
    best_auc = -1.0
    for params in candidates:
        cv_score = -1.0
        splits = min(5, max(2, len(X_train) // 50)) if len(X_train) >= 100 else 0
        if splits >= 2 and y_train.nunique() > 1:
            fold_scores = []
            tscv = TimeSeriesSplit(n_splits=splits)
            for train_idx, test_idx in tscv.split(X_train):
                x_fold_train = X_train.iloc[train_idx]
                y_fold_train = y_train.iloc[train_idx]
                x_fold_test = X_train.iloc[test_idx]
                y_fold_test = y_train.iloc[test_idx]
                if y_fold_train.nunique() < 2 or y_fold_test.nunique() < 2:
                    continue
                fold_model = XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=1,
                    scale_pos_weight=scale_pos_weight,
                    **params,
                )
                fold_model.fit(x_fold_train, y_fold_train)
                fold_probs = fold_model.predict_proba(x_fold_test)[:, 1]
                try:
                    fold_scores.append(float(roc_auc_score(y_fold_test, fold_probs)))
                except Exception:
                    continue
            if fold_scores:
                cv_score = sum(fold_scores) / len(fold_scores)

        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
            scale_pos_weight=scale_pos_weight,
            **params,
        )
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_valid)[:, 1]
        metrics = evaluate_probabilities(y_valid, list(probs))
        auc = cv_score if cv_score >= 0 else (metrics.get("auc") if metrics.get("auc") is not None else -1.0)
        if auc > best_auc:
            best_model = model
            best_params = params
            best_metrics = metrics
            best_auc = auc
    if best_model is None or best_params is None or best_metrics is None:
        raise RuntimeError("unable to select XGBoost parameters")
    return best_model, best_params, best_metrics


def train_xgboost_artifact(
    df: pd.DataFrame,
    *,
    feature_columns: list[str],
    target_column: str,
    neutral_defaults: set[str],
    model_name: str | None = None,
) -> dict[str, Any]:
    train_df, valid_df = split_by_date(df, "date", target_column)
    if train_df.empty or valid_df.empty or train_df[target_column].nunique() < 2:
        raise RuntimeError("insufficient class diversity for training")

    train_df = normalize_training_dataframe(train_df, feature_columns, neutral_defaults)
    valid_df = normalize_training_dataframe(valid_df, feature_columns, neutral_defaults)
    full_df = normalize_training_dataframe(df, feature_columns, neutral_defaults)

    X_train = train_df[feature_columns]
    y_train = train_df[target_column].astype(int)
    X_valid = valid_df[feature_columns]
    y_valid = valid_df[target_column].astype(int)

    _, best_params, validation_metrics = best_xgb_model(X_train, y_train, X_valid, y_valid, model_name=model_name)
    positive_count = int(y_train.sum())
    negative_count = int(len(y_train) - positive_count)
    scale_pos_weight = max(1.0, (negative_count / max(positive_count, 1)))
    final_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
        scale_pos_weight=scale_pos_weight,
        **best_params,
    )
    final_model.fit(full_df[feature_columns], full_df[target_column].astype(int))
    valid_probs = final_model.predict_proba(X_valid)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip")
    try:
        calibrator.fit(valid_probs, y_valid.astype(int))
        calibrated_probs = calibrator.predict(valid_probs)
    except Exception:
        calibrator = None
        calibrated_probs = valid_probs
    validation_metrics = evaluate_probabilities(y_valid, list(calibrated_probs))
    return {
        "model": final_model,
        "calibrator": calibrator,
        "feature_names": feature_columns,
        "training_rows": len(full_df),
        "metrics": validation_metrics,
        "best_params": {**best_params, "scale_pos_weight": round(scale_pos_weight, 6)},
        "feature_importance": summarize_feature_importance(final_model, feature_columns),
        "shap_summary": summarize_shap_contributions(final_model, X_valid, feature_columns),
        "calibration_curve": calibration_curve_points(y_valid, list(calibrated_probs)),
        "validation_X": X_valid.copy(),
        "validation_y": y_valid.copy(),
        "created_at": utc_now_iso(),
    }


def default_calibration_payload(model_name: str) -> dict[str, Any]:
    return {
        "version": 0,
        "created_at": utc_now_iso(),
        "market": model_name,
        "fallback": True,
        "buckets": [
            {
                "min": low,
                "max": min(100, low + 4),
                "prob": round(((low + min(100, low + 4)) / 2.0) / 100.0, 4),
                "sample_size": 0,
            }
            for low in range(0, 100, 5)
        ],
    }


def load_ml_frame(con: sqlite3.Connection) -> pd.DataFrame:
    query = f"""
        SELECT date, created_at, result_home_win, {", ".join(ML_FEATURE_COLUMNS)}
        FROM historical_games
        WHERE result_home_win IS NOT NULL
        ORDER BY date
    """
    return pd.read_sql_query(query, con)


def load_no_hr_frame(con: sqlite3.Connection) -> pd.DataFrame:
    query = f"""
        SELECT date, created_at, no_hr, {", ".join(NO_HR_FEATURE_COLUMNS)}
        FROM historical_games
        WHERE no_hr IS NOT NULL
        ORDER BY date
    """
    return pd.read_sql_query(query, con)


def load_historical_games(con: sqlite3.Connection, model_name: str) -> pd.DataFrame:
    if model_name == "ml":
        return load_ml_frame(con)
    if model_name == "no_hr":
        return load_no_hr_frame(con)
    raise ValueError(f"unsupported historical model: {model_name}")


def evaluate_active_model_from_db(con: sqlite3.Connection, model_name: str) -> dict[str, Any]:
    if model_name == "ml":
        df = load_ml_frame(con)
        target_column = "result_home_win"
        feature_names = ML_FEATURE_COLUMNS
        neutral_defaults = ML_NEUTRAL_DEFAULTS
    elif model_name == "no_hr":
        df = load_no_hr_frame(con)
        target_column = "no_hr"
        feature_names = NO_HR_FEATURE_COLUMNS
        neutral_defaults = NO_HR_NEUTRAL_DEFAULTS
    else:
        raise ValueError(f"unsupported active model evaluation target: {model_name}")

    if df.empty or df[target_column].nunique() < 2:
        return {"rows": len(df), "metrics": {"accuracy": None, "auc": None, "log_loss": None}, "feature_names": feature_names}

    _, valid_df = split_by_date(df, "date", target_column)
    valid_df = normalize_training_dataframe(valid_df, feature_names, neutral_defaults)
    if valid_df.empty:
        return {"rows": len(df), "metrics": {"accuracy": None, "auc": None, "log_loss": None}, "feature_names": feature_names}

    artifact = load_active_artifact(model_name)
    if artifact is None:
        return {"rows": len(df), "metrics": {"accuracy": None, "auc": None, "log_loss": None}, "feature_names": feature_names}

    artifact_features = artifact.get("feature_names") or feature_names
    for feature_name in artifact_features:
        if feature_name not in valid_df.columns:
            valid_df[feature_name] = 0.0
    probs = artifact["model"].predict_proba(valid_df[artifact_features])[:, 1]
    metrics = evaluate_probabilities(valid_df[target_column].astype(int), list(probs))
    return {
        "rows": len(df),
        "validation_rows": len(valid_df),
        "metrics": metrics,
        "calibration_curve": calibration_curve_points(valid_df[target_column].astype(int), list(probs)),
        "feature_names": artifact_features,
    }


def settled_outcome(result: Any, pnl: Any = None, payout: Any = None) -> int | None:
    text = str(result or "").strip().lower()
    if text in {"win", "won", "cash"}:
        return 1
    if text in {"loss", "lost"}:
        return 0
    if payout is not None:
        return 1 if float(payout) > 0 else 0
    if pnl is not None:
        return 1 if float(pnl) > 0 else 0
    return None


def load_hr_calibration_frame(con: sqlite3.Connection) -> pd.DataFrame:
    rows = con.execute(
        """
        SELECT raw_prob, model_prob, payout, result, detail, created_at
        FROM hr_bets
        WHERE selected = 1 AND settled = 1
        """
    ).fetchall()
    parsed = []
    for row in rows:
        score = None
        try:
            detail = json.loads(row["detail"] or "{}")
            score = detail.get("hr_score") or detail.get("score")
        except Exception:
            score = None
        if score is None:
            raw_prob = row["raw_prob"] if row["raw_prob"] is not None else row["model_prob"]
            if raw_prob is not None:
                score = float(raw_prob) * 100.0 if float(raw_prob) <= 1.0 else float(raw_prob)
        outcome = settled_outcome(row["result"], payout=row["payout"])
        if score is None or outcome is None:
            continue
        parsed.append({"score": max(0.0, min(100.0, float(score))), "outcome": outcome, "created_at": row["created_at"]})
    return pd.DataFrame(parsed, columns=["score", "outcome", "created_at"])


def load_heuristic_calibration_frame(con: sqlite3.Connection, bet_type: str) -> pd.DataFrame:
    rows = con.execute(
        """
        SELECT
            COALESCE(p.score, json_extract(b.detail, '$.score'), b.model_prob * 100.0) AS score,
            b.result,
            b.pnl,
            COALESCE(b.created_at, b.placed_at) AS created_at
        FROM bets b
        LEFT JOIN predictions p ON p.id = b.prediction_id
        WHERE b.type = ? AND b.selected = 1 AND b.settled = 1
        """,
        (bet_type,),
    ).fetchall()
    parsed = []
    for row in rows:
        if row["score"] is None:
            continue
        outcome = settled_outcome(row["result"], pnl=row["pnl"])
        if outcome is None:
            continue
        parsed.append({"score": max(0.0, min(100.0, float(row["score"]))), "outcome": outcome, "created_at": row["created_at"]})
    return pd.DataFrame(parsed, columns=["score", "outcome", "created_at"])


def load_hits_rbi_calibration_rows(con: sqlite3.Connection) -> tuple[dict[str, list[dict[str, Any]]], dict[str, float | None]]:
    rows = con.execute(
        """
        SELECT p.type, p.prob, r.correct, COALESCE(r.graded_at, p.created_at) AS created_at
        FROM predictions p
        JOIN results r ON r.prediction_id = p.id
        WHERE p.type IN ('HITS', 'RBI') AND r.correct IN (0, 1)
        """
    ).fetchall()
    grouped = {"hits": [], "rbi": []}
    for row in rows:
        prop_type = str(row["type"] or "").lower()
        probability = float(row["prob"] or 0.0)
        grouped[prop_type].append(
            {
                "score": max(0.0, min(100.0, probability * 100.0)),
                "outcome": int(row["correct"]),
                "created_at": row["created_at"],
            }
        )
    metrics = {
        "hits_rows": len(grouped["hits"]),
        "rbi_rows": len(grouped["rbi"]),
    }
    return grouped, metrics


def build_bucket_payload(df: pd.DataFrame, *, bucket_size: int = 5) -> tuple[list[dict[str, Any]], dict[str, float | None]]:
    if df.empty or df["outcome"].nunique() < 2:
        return [], {"accuracy": None, "auc": None, "log_loss": None}
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(df["score"], df["outcome"])
    probs = iso.predict(df["score"])
    buckets = []
    upper = 100
    for low in range(0, upper, bucket_size):
        high = min(100, low + bucket_size - 1)
        sample = df[(df["score"] >= low) & (df["score"] <= high)]
        buckets.append(
            {
                "min": low,
                "max": high,
                "prob": round(float(iso.predict([(low + high) / 2.0])[0]), 4),
                "sample_size": int(len(sample)),
            }
        )
    metrics = evaluate_probabilities(df["outcome"].astype(int), list(probs))
    return buckets, metrics


def build_prop_bucket_payload(grouped_rows: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = {"generated_at": utc_now_iso(), "buckets": {}}
    metrics: dict[str, Any] = {}
    for prop_type, rows in grouped_rows.items():
        df = pd.DataFrame(rows, columns=["score", "outcome", "created_at"])
        if df.empty:
            continue
        for bucket in range(20):
            low = bucket * 5
            high = low + 5
            sample = df[(df["score"] >= low) & (df["score"] < high if bucket < 19 else df["score"] <= high)]
            if sample.empty:
                continue
            payload["buckets"][f"{prop_type}_{bucket}"] = {
                "actual_hit_rate": round(float(sample["outcome"].mean()), 4),
                "sample_size": int(len(sample)),
            }
        metrics[prop_type] = evaluate_probabilities(df["outcome"].astype(int), list(df["score"] / 100.0))
    return payload, metrics


def scoped_frame(df: pd.DataFrame, options: RunOptions) -> pd.DataFrame:
    if options.test_mode:
        return tail_test_frame(df, max_rows=100)
    return df


def maybe_write_pickle(path: Path, payload: dict[str, Any], *, dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def maybe_write_json(path: Path, payload: dict[str, Any], *, dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def train_ml(con: sqlite3.Connection, options: RunOptions, report_lines: list[str] | None = None) -> dict[str, Any]:
    report_lines = report_lines if report_lines is not None else []
    if not should_run_model("ml", options):
        return {"model": "ml", "status": "skipped", "reason": "not selected"}
    gate = enough_new_data(
        con,
        "ml",
        "SELECT created_at FROM historical_games WHERE result_home_win IS NOT NULL",
        min_rows=TEST_MIN_ROWS["ml"] if options.test_mode else MIN_ROWS["ml"],
        min_new_rows=MIN_NEW_ROWS["ml"],
    )
    if not gate.allowed and not options.force:
        log.warning("Skipping ML retrain: %s (%s total / %s new). Runtime will use the live fallback if no artifact exists.", gate.reason, gate.total_rows, gate.new_rows)
        report_lines.append(f"ML: skipped ({gate.reason}; total_rows={gate.total_rows}, new_rows={gate.new_rows})")
        return {"model": "ml", "status": "skipped", "reason": gate.reason}
    df = scoped_frame(load_historical_games(con, "ml"), options)
    if len(df) < (TEST_MIN_ROWS["ml"] if options.test_mode else MIN_ROWS["ml"]) and not options.force:
        log.warning("Skipping ML retrain: fewer than %s rows available. Runtime fallback remains active.", TEST_MIN_ROWS["ml"] if options.test_mode else MIN_ROWS["ml"])
        report_lines.append(f"ML: skipped (rows={len(df)})")
        return {"model": "ml", "status": "skipped", "reason": "insufficient rows"}
    try:
        artifact = train_xgboost_artifact(df, feature_columns=ML_FEATURE_COLUMNS, target_column="result_home_win", neutral_defaults=ML_NEUTRAL_DEFAULTS, model_name="ml")
    except Exception as exc:
        log.warning("Skipping ML retrain: %s. Runtime fallback remains active.", exc)
        report_lines.append(f"ML: training failed ({exc})")
        return {"model": "ml", "status": "failed", "reason": str(exc)}
    previous_metrics = evaluate_existing_model("ml", artifact["validation_X"].copy(), artifact["validation_y"])
    if model_underperforms(artifact["metrics"], previous_metrics):
        log.warning("Aborting ML promotion: candidate underperformed active model on validation holdout")
        report_lines.append(
            f"ML: retained previous model (new_auc={artifact['metrics'].get('auc')}, old_auc={previous_metrics.get('auc')}, "
            f"new_acc={artifact['metrics'].get('accuracy')}, old_acc={previous_metrics.get('accuracy')})"
        )
        return {"model": "ml", "status": "retained_previous", "new_metrics": artifact["metrics"], "old_metrics": previous_metrics}
    version = next_version(con, "ml")
    versioned = versioned_path("ml", version)
    artifact_to_store = {k: v for k, v in artifact.items() if k not in {"validation_X", "validation_y"}}
    maybe_write_pickle(versioned, artifact_to_store, dry_run=options.dry_run)
    write_metadata(
        con,
        model_name="ml",
        version=version,
        training_rows=artifact["training_rows"],
        accuracy=artifact["metrics"]["accuracy"],
        auc=artifact["metrics"]["auc"],
        log_loss_value=artifact["metrics"]["log_loss"],
        file_path=versioned,
        metrics_json=json.dumps(artifact["metrics"]),
        validation_metric=json.dumps(artifact["metrics"]),
        feature_importance=json.dumps(artifact["feature_importance"]),
        notes=json.dumps({
            "best_params": artifact["best_params"],
            "feature_importance": artifact["feature_importance"],
            "shap_summary": artifact.get("shap_summary"),
            "calibration_curve": artifact["calibration_curve"],
            "previous_metrics": previous_metrics,
            "dry_run": options.dry_run,
        }),
        dry_run=options.dry_run,
    )
    update_symlink(ACTIVE_ARTIFACTS["ml"], versioned, dry_run=options.dry_run)
    set_active_version(con, "ml", version, dry_run=options.dry_run)
    log.info("ML model %sready: version=%s rows=%s acc=%.3f auc=%s", "would be " if options.dry_run else "", version, artifact["training_rows"], artifact["metrics"]["accuracy"] or 0.0, artifact["metrics"]["auc"])
    report_lines.extend(
        [
            f"ML: version {version} {'would be activated' if options.dry_run else 'activated'}",
            f"  rows={artifact['training_rows']}",
            f"  metrics={artifact['metrics']}",
            f"  previous_metrics={previous_metrics}",
            f"  top_features={artifact['feature_importance']}",
            f"  shap_summary={artifact.get('shap_summary')}",
        ]
    )
    return {"model": "ml", "status": "trained", "version": version, "metrics": artifact["metrics"], "previous_metrics": previous_metrics}


def train_no_hr(con: sqlite3.Connection, options: RunOptions, report_lines: list[str] | None = None) -> dict[str, Any]:
    report_lines = report_lines if report_lines is not None else []
    if not should_run_model("no_hr", options):
        return {"model": "no_hr", "status": "skipped", "reason": "not selected"}
    gate = enough_new_data(
        con,
        "no_hr",
        "SELECT created_at FROM historical_games WHERE no_hr IS NOT NULL",
        min_rows=TEST_MIN_ROWS["no_hr"] if options.test_mode else MIN_ROWS["no_hr"],
        min_new_rows=MIN_NEW_ROWS["no_hr"],
    )
    if not gate.allowed and not options.force:
        log.warning("Skipping no-HR retrain: %s (%s total / %s new). Runtime will use the league-average fallback if no artifact exists.", gate.reason, gate.total_rows, gate.new_rows)
        report_lines.append(f"No-HR: skipped ({gate.reason}; total_rows={gate.total_rows}, new_rows={gate.new_rows})")
        return {"model": "no_hr", "status": "skipped", "reason": gate.reason}
    df = scoped_frame(load_historical_games(con, "no_hr"), options)
    if len(df) < (TEST_MIN_ROWS["no_hr"] if options.test_mode else MIN_ROWS["no_hr"]) and not options.force:
        log.warning("Skipping no-HR retrain: fewer than %s rows available. Runtime fallback remains active.", TEST_MIN_ROWS["no_hr"] if options.test_mode else MIN_ROWS["no_hr"])
        report_lines.append(f"No-HR: skipped (rows={len(df)})")
        return {"model": "no_hr", "status": "skipped", "reason": "insufficient rows"}
    try:
        artifact = train_xgboost_artifact(df, feature_columns=NO_HR_FEATURE_COLUMNS, target_column="no_hr", neutral_defaults=NO_HR_NEUTRAL_DEFAULTS, model_name="no_hr")
    except Exception as exc:
        log.warning("Skipping no-HR retrain: %s. Runtime fallback remains active.", exc)
        report_lines.append(f"No-HR: training failed ({exc})")
        return {"model": "no_hr", "status": "failed", "reason": str(exc)}
    previous_metrics = evaluate_existing_model("no_hr", artifact["validation_X"].copy(), artifact["validation_y"])
    if model_underperforms(artifact["metrics"], previous_metrics):
        log.warning("Aborting no-HR promotion: candidate underperformed active model on validation holdout")
        report_lines.append(
            f"No-HR: retained previous model (new_auc={artifact['metrics'].get('auc')}, old_auc={previous_metrics.get('auc')}, "
            f"new_acc={artifact['metrics'].get('accuracy')}, old_acc={previous_metrics.get('accuracy')})"
        )
        return {"model": "no_hr", "status": "retained_previous", "new_metrics": artifact["metrics"], "old_metrics": previous_metrics}
    version = next_version(con, "no_hr")
    versioned = versioned_path("no_hr", version)
    artifact_to_store = {k: v for k, v in artifact.items() if k not in {"validation_X", "validation_y"}}
    maybe_write_pickle(versioned, artifact_to_store, dry_run=options.dry_run)
    write_metadata(
        con,
        model_name="no_hr",
        version=version,
        training_rows=artifact["training_rows"],
        accuracy=artifact["metrics"]["accuracy"],
        auc=artifact["metrics"]["auc"],
        log_loss_value=artifact["metrics"]["log_loss"],
        file_path=versioned,
        metrics_json=json.dumps(artifact["metrics"]),
        validation_metric=json.dumps(artifact["metrics"]),
        feature_importance=json.dumps(artifact["feature_importance"]),
        notes=json.dumps({
            "best_params": artifact["best_params"],
            "feature_importance": artifact["feature_importance"],
            "shap_summary": artifact.get("shap_summary"),
            "calibration_curve": artifact["calibration_curve"],
            "previous_metrics": previous_metrics,
            "dry_run": options.dry_run,
        }),
        dry_run=options.dry_run,
    )
    update_symlink(ACTIVE_ARTIFACTS["no_hr"], versioned, dry_run=options.dry_run)
    set_active_version(con, "no_hr", version, dry_run=options.dry_run)
    save_calibration_plot(
        artifact["calibration_curve"],
        path=NO_HR_CALIBRATION_PLOT_PATH,
        title="Diamond Savant No-HR Calibration",
        dry_run=options.dry_run,
    )
    log.info("No-HR model %sready: version=%s rows=%s acc=%.3f auc=%s", "would be " if options.dry_run else "", version, artifact["training_rows"], artifact["metrics"]["accuracy"] or 0.0, artifact["metrics"]["auc"])
    report_lines.extend(
        [
            f"No-HR: version {version} {'would be activated' if options.dry_run else 'activated'}",
            f"  rows={artifact['training_rows']}",
            f"  metrics={artifact['metrics']}",
            f"  previous_metrics={previous_metrics}",
            f"  top_features={artifact['feature_importance']}",
            f"  shap_summary={artifact.get('shap_summary')}",
            f"  calibration_plot={NO_HR_CALIBRATION_PLOT_PATH.name}",
        ]
    )
    return {"model": "no_hr", "status": "trained", "version": version, "metrics": artifact["metrics"], "previous_metrics": previous_metrics}


def train_prop_model(
    con: sqlite3.Connection,
    options: RunOptions,
    prop_name: str,
    prop_datasets: dict[str, pd.DataFrame],
    report_lines: list[str] | None = None,
) -> dict[str, Any]:
    report_lines = report_lines if report_lines is not None else []
    if not should_run_model(prop_name, options):
        return {"model": prop_name, "status": "skipped", "reason": "not selected"}
    df = scoped_frame(prop_datasets.get(prop_name, pd.DataFrame()), options)
    latest = latest_metadata(con, prop_name)
    last_rows = int((latest["training_rows"] if latest and latest["training_rows"] is not None else 0) or 0)
    new_rows = max(0, len(df) - last_rows)
    min_rows = TEST_MIN_ROWS[prop_name] if options.test_mode else MIN_ROWS[prop_name]
    if len(df) < min_rows and not options.force:
        log.warning("Skipping %s prop model: needs %s rows (have %s). Heuristic fallback remains active.", prop_name, min_rows, len(df))
        report_lines.append(f"{prop_name}: skipped (rows={len(df)})")
        return {"model": prop_name, "status": "skipped", "reason": "insufficient rows"}
    if latest is not None and not options.force and not options.test_mode and new_rows < MIN_NEW_ROWS[prop_name]:
        log.info("Skipping %s prop model: needs %s new rows (have %s)", prop_name, MIN_NEW_ROWS[prop_name], new_rows)
        report_lines.append(f"{prop_name}: skipped (new_rows={new_rows})")
        return {"model": prop_name, "status": "skipped", "reason": "insufficient new rows"}

    candidate = train_prop_model_candidate(prop_name, df, test_mode=options.test_mode, force=options.force)
    if candidate.get("status") != "trained":
        report_lines.append(f"{prop_name}: {candidate.get('status')} ({candidate.get('reason')})")
        return candidate

    artifact = candidate["artifact"]
    previous_metrics = evaluate_existing_model(prop_name, artifact["validation_X"].copy(), artifact["validation_y"])
    if model_underperforms(artifact["metrics"], previous_metrics):
        log.warning("Aborting %s prop model promotion: candidate underperformed active model on validation holdout", prop_name)
        report_lines.append(
            f"{prop_name}: retained previous model (new_auc={artifact['metrics'].get('auc')}, old_auc={previous_metrics.get('auc')}, "
            f"new_acc={artifact['metrics'].get('accuracy')}, old_acc={previous_metrics.get('accuracy')})"
        )
        return {"model": prop_name, "status": "retained_previous", "new_metrics": artifact["metrics"], "old_metrics": previous_metrics}

    version = next_version(con, prop_name)
    versioned = versioned_path(prop_name, version)
    artifact_to_store = {k: v for k, v in artifact.items() if k not in {"validation_X", "validation_y"}}
    maybe_write_pickle(versioned, artifact_to_store, dry_run=options.dry_run)
    write_metadata(
        con,
        model_name=prop_name,
        version=version,
        training_rows=artifact["training_rows"],
        accuracy=artifact["metrics"]["accuracy"],
        auc=artifact["metrics"]["auc"],
        log_loss_value=artifact["metrics"]["log_loss"],
        file_path=versioned,
        metrics_json=json.dumps(artifact["metrics"]),
        validation_metric=json.dumps(artifact["metrics"]),
        feature_importance=json.dumps(artifact["feature_importance"]),
        notes=json.dumps({
            "best_params": artifact["best_params"],
            "feature_importance": artifact["feature_importance"],
            "calibration_curve": artifact["calibration_curve"],
            "previous_metrics": previous_metrics,
            "dry_run": options.dry_run,
        }),
        dry_run=options.dry_run,
    )
    update_symlink(ACTIVE_ARTIFACTS[prop_name], versioned, dry_run=options.dry_run)
    set_active_version(con, prop_name, version, dry_run=options.dry_run)
    log.info("%s prop model %sready: version=%s rows=%s acc=%.3f auc=%s", prop_name.upper(), "would be " if options.dry_run else "", version, artifact["training_rows"], artifact["metrics"]["accuracy"] or 0.0, artifact["metrics"]["auc"])
    report_lines.extend(
        [
            f"{prop_name}: version {version} {'would be activated' if options.dry_run else 'activated'}",
            f"  rows={artifact['training_rows']}",
            f"  metrics={artifact['metrics']}",
            f"  previous_metrics={previous_metrics}",
            f"  top_features={artifact['feature_importance']}",
        ]
    )
    return {"model": prop_name, "status": "trained", "version": version, "metrics": artifact["metrics"], "previous_metrics": previous_metrics}


def train_calibration(con: sqlite3.Connection, options: RunOptions, model_name: str, df: pd.DataFrame, report_lines: list[str] | None = None) -> dict[str, Any]:
    report_lines = report_lines if report_lines is not None else []
    if not should_run_model(model_name, options):
        return {"model": model_name, "status": "skipped", "reason": "not selected"}
    df = scoped_frame(df, options)
    min_rows = TEST_MIN_ROWS[model_name] if options.test_mode else MIN_ROWS[model_name]
    if len(df) < min_rows and not options.force:
        log.warning("Skipping %s: needs %s rows (have %s). Runtime will fall back to score/100.", model_name, min_rows, len(df))
        report_lines.append(f"{model_name}: skipped (rows={len(df)})")
        return {"model": model_name, "status": "skipped", "reason": "insufficient rows"}
    if df.empty or df["outcome"].nunique() < 2:
        log.warning("Skipping %s: insufficient settled outcome diversity. Runtime will fall back to score/100.", model_name)
        report_lines.append(f"{model_name}: skipped (insufficient outcome diversity)")
        return {"model": model_name, "status": "skipped", "reason": "insufficient diversity"}
    latest = latest_metadata(con, model_name)
    if latest is not None and not options.test_mode and not options.force:
        cutoff = pd.to_datetime(str(latest["created_at"] or ""), errors="coerce")
        created = pd.to_datetime(df["created_at"], errors="coerce")
        new_rows = int((created > cutoff).sum()) if pd.notna(cutoff) else len(df)
        if new_rows < MIN_NEW_ROWS[model_name]:
            log.info("Skipping %s: needs %s new rows (have %s)", model_name, MIN_NEW_ROWS[model_name], new_rows)
            report_lines.append(f"{model_name}: skipped (new_rows={new_rows})")
            return {"model": model_name, "status": "skipped", "reason": "insufficient new rows"}
    buckets, metrics = build_bucket_payload(df)
    if not buckets:
        log.warning("Skipping %s: no calibration buckets generated. Runtime will fall back to score/100.", model_name)
        report_lines.append(f"{model_name}: skipped (no buckets)")
        return {"model": model_name, "status": "skipped", "reason": "no buckets"}
    version = next_version(con, model_name)
    versioned = versioned_path(model_name, version)
    payload = {"version": version, "created_at": utc_now_iso(), "market": model_name, "buckets": buckets}
    maybe_write_json(versioned, payload, dry_run=options.dry_run)
    write_metadata(
        con,
        model_name=model_name,
        version=version,
        training_rows=len(df),
        accuracy=metrics["accuracy"],
        auc=metrics["auc"],
        log_loss_value=metrics["log_loss"],
        file_path=versioned,
        metrics_json=json.dumps(metrics),
        validation_metric=json.dumps(metrics),
        feature_importance=None,
        notes=json.dumps({"bucket_size": 5, "dry_run": options.dry_run}),
        dry_run=options.dry_run,
    )
    update_symlink(ACTIVE_ARTIFACTS[model_name], versioned, dry_run=options.dry_run)
    set_active_version(con, model_name, version, dry_run=options.dry_run)
    log.info("%s %sready: version=%s rows=%s auc=%s", model_name, "would be " if options.dry_run else "", version, len(df), metrics["auc"])
    report_lines.append(f"{model_name}: version {version} {'would be activated' if options.dry_run else 'activated'} rows={len(df)} metrics={metrics}")
    return {"model": model_name, "status": "trained", "version": version, "metrics": metrics}


def train_prop_calibration(con: sqlite3.Connection, options: RunOptions, report_lines: list[str] | None = None) -> dict[str, Any]:
    report_lines = report_lines if report_lines is not None else []
    model_name = "prop_calibration"
    if not should_run_model(model_name, options):
        return {"model": model_name, "status": "skipped", "reason": "not selected"}
    grouped_rows, row_counts = load_hits_rbi_calibration_rows(con)
    total_rows = int(row_counts.get("hits_rows", 0) or 0) + int(row_counts.get("rbi_rows", 0) or 0)
    min_rows = TEST_MIN_ROWS[model_name] if options.test_mode else MIN_ROWS[model_name]
    if total_rows < min_rows and not options.force:
        log.warning("Skipping prop_calibration: needs %s rows (have %s). Existing hits/RBI calibration remains active.", min_rows, total_rows)
        report_lines.append(f"prop_calibration: skipped (rows={total_rows})")
        return {"model": model_name, "status": "skipped", "reason": "insufficient rows"}
    payload, metrics = build_prop_bucket_payload(grouped_rows)
    if not payload["buckets"]:
        log.warning("Skipping prop_calibration: no bucket payload generated.")
        report_lines.append("prop_calibration: skipped (no buckets)")
        return {"model": model_name, "status": "skipped", "reason": "no buckets"}
    version = next_version(con, model_name)
    versioned = versioned_path(model_name, version)
    maybe_write_json(versioned, payload, dry_run=options.dry_run)
    write_metadata(
        con,
        model_name=model_name,
        version=version,
        training_rows=total_rows,
        accuracy=None,
        auc=None,
        log_loss_value=None,
        file_path=versioned,
        metrics_json=json.dumps(metrics),
        validation_metric=json.dumps(metrics),
        feature_importance=None,
        notes=json.dumps({"hits_rows": row_counts.get("hits_rows", 0), "rbi_rows": row_counts.get("rbi_rows", 0), "dry_run": options.dry_run}),
        dry_run=options.dry_run,
    )
    update_symlink(ACTIVE_ARTIFACTS[model_name], versioned, dry_run=options.dry_run)
    set_active_version(con, model_name, version, dry_run=options.dry_run)
    log.info("prop_calibration %sready: version=%s rows=%s", "would be " if options.dry_run else "", version, total_rows)
    report_lines.append(f"prop_calibration: version {version} {'would be activated' if options.dry_run else 'activated'} rows={total_rows} metrics={metrics}")
    return {"model": model_name, "status": "trained", "version": version, "metrics": metrics}


def generate_evaluation_report(*, write_file: bool = True) -> list[str]:
    con = open_db()
    try:
        ensure_schema(con)
        lines = [
            f"Diamond Savant Evaluation Report ({utc_now_iso()})",
            "",
        ]
        for model_name in ("ml", "no_hr"):
            summary = evaluate_active_model_from_db(con, model_name)
            lines.append(f"{model_name.upper()}: rows={summary.get('rows')} validation_rows={summary.get('validation_rows', 0)} metrics={summary.get('metrics')}")
            if summary.get("calibration_curve"):
                lines.append(f"  calibration_curve={summary['calibration_curve']}")
        for prop_name in ("hr", "hits", "rbi", "k", "nrfi"):
            meta = latest_metadata(con, prop_name)
            if meta is None:
                lines.append(f"{prop_name}_prop_model: no active metadata")
                continue
            lines.append(
                f"{prop_name}_prop_model: version={meta['version']} rows={meta['training_rows']} "
                f"auc={meta['auc']} accuracy={meta['accuracy']} log_loss={meta['log_loss']}"
            )
        for calibration_name in ("hr_calibration", "prop_calibration", "k_calibration", "nrfi_calibration"):
            meta = latest_metadata(con, calibration_name)
            if meta is None:
                lines.append(f"{calibration_name}: no active metadata")
                continue
            lines.append(
                f"{calibration_name}: version={meta['version']} rows={meta['training_rows']} "
                f"auc={meta['auc']} accuracy={meta['accuracy']} log_loss={meta['log_loss']}"
            )
        if write_file:
            REPORT_PATH.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        return lines
    finally:
        con.close()


NO_HR_ABLATION_FAMILIES = {
    "baseline_plus_phase1": {
        "away_team_lhb_count", "home_team_lhb_count", "away_team_rhb_count", "home_team_rhb_count",
        "away_batter_ops_vs_hand", "home_batter_ops_vs_hand", "away_batter_ops_vs_hand_pa", "home_batter_ops_vs_hand_pa",
        "away_pitcher_hr9_vs_hand", "home_pitcher_hr9_vs_hand", "away_pitcher_hr9_vs_hand_bf", "home_pitcher_hr9_vs_hand_bf",
        "away_starter_days_rest", "home_starter_days_rest", "away_starter_last_pitch_count", "home_starter_last_pitch_count",
        "away_starter_innings_last_30d", "home_starter_innings_last_30d",
        "away_bullpen_era", "home_bullpen_era", "away_bullpen_fip", "home_bullpen_fip", "away_bullpen_k9", "home_bullpen_k9",
        "away_bullpen_hr9", "home_bullpen_hr9", "away_bullpen_whip", "home_bullpen_whip",
        "away_bullpen_barrel_allowed", "home_bullpen_barrel_allowed",
        "away_missing_top_power_bat_1", "home_missing_top_power_bat_1", "away_missing_top_power_bat_count", "home_missing_top_power_bat_count",
        "away_missing_primary_starter_flag", "home_missing_primary_starter_flag",
    },
    "handedness_matchup": {
        "away_team_lhb_count", "home_team_lhb_count", "away_team_rhb_count", "home_team_rhb_count",
        "away_batter_ops_vs_hand", "home_batter_ops_vs_hand", "away_batter_ops_vs_hand_pa", "home_batter_ops_vs_hand_pa",
        "away_pitcher_hr9_vs_hand", "home_pitcher_hr9_vs_hand", "away_pitcher_hr9_vs_hand_bf", "home_pitcher_hr9_vs_hand_bf",
    },
    "starter_workload": {
        "away_starter_days_rest", "home_starter_days_rest", "away_starter_last_pitch_count", "home_starter_last_pitch_count",
        "away_starter_innings_last_30d", "home_starter_innings_last_30d",
    },
    "bullpen_quality": {
        "away_bullpen_era", "home_bullpen_era", "away_bullpen_fip", "home_bullpen_fip", "away_bullpen_k9", "home_bullpen_k9",
        "away_bullpen_hr9", "home_bullpen_hr9", "away_bullpen_whip", "home_bullpen_whip",
        "away_bullpen_barrel_allowed", "home_bullpen_barrel_allowed",
    },
    "injury_flags": {
        "away_missing_top_power_bat_1", "home_missing_top_power_bat_1", "away_missing_top_power_bat_count", "home_missing_top_power_bat_count",
        "away_missing_primary_starter_flag", "home_missing_primary_starter_flag",
    },
}


def run_ablation_test(con: sqlite3.Connection) -> list[str]:
    lines = ["", "No-HR ablation"]
    df = load_no_hr_frame(con)
    if len(df) < MIN_ROWS["no_hr"]:
        lines.append(f"  skipped: only {len(df)} rows available")
        return lines
    try:
        baseline = train_xgboost_artifact(
            df,
            feature_columns=NO_HR_FEATURE_COLUMNS,
            target_column="no_hr",
            neutral_defaults=NO_HR_NEUTRAL_DEFAULTS,
            model_name="no_hr",
        )
    except Exception as exc:
        lines.append(f"  skipped: baseline training failed ({exc})")
        return lines
    lines.append(f"  full_model metrics={baseline['metrics']}")
    for family_name, family_features in NO_HR_ABLATION_FAMILIES.items():
        reduced_columns = [name for name in NO_HR_FEATURE_COLUMNS if name not in family_features]
        try:
            reduced = train_xgboost_artifact(
                df,
                feature_columns=reduced_columns,
                target_column="no_hr",
                neutral_defaults=NO_HR_NEUTRAL_DEFAULTS,
                model_name="no_hr",
            )
            auc_delta = None
            if baseline["metrics"].get("auc") is not None and reduced["metrics"].get("auc") is not None:
                auc_delta = round(float(baseline["metrics"]["auc"]) - float(reduced["metrics"]["auc"]), 4)
            logloss_delta = None
            if baseline["metrics"].get("log_loss") is not None and reduced["metrics"].get("log_loss") is not None:
                logloss_delta = round(float(reduced["metrics"]["log_loss"]) - float(baseline["metrics"]["log_loss"]), 4)
            lines.append(
                f"  remove {family_name}: metrics={reduced['metrics']} auc_drop={auc_delta} log_loss_change={logloss_delta}"
            )
        except Exception as exc:
            lines.append(f"  remove {family_name}: failed ({exc})")
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diamond Savant automated retraining pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Train/evaluate without writing artifacts or updating symlinks")
    parser.add_argument("--test", action="store_true", help="Use a small subset of data and reduced row thresholds")
    parser.add_argument("--force", action="store_true", help="Retrain even when row-count gates are not met")
    parser.add_argument("--ablation", action="store_true", help="Run No-HR feature-family ablation testing")
    parser.add_argument(
        "--model",
        choices=["all", "ml", "no_hr", "hr", "hits", "rbi", "k", "nrfi", "hr_calibration", "prop_calibration", "k_calibration", "nrfi_calibration"],
        default="all",
        help="Retrain only a specific model/calibration target",
    )
    return parser.parse_args()


def update_metadata(
    con: sqlite3.Connection,
    model_name: str,
    version: int,
    rows: int,
    metrics: dict[str, Any],
    file_path: Path,
    *,
    notes: str,
    dry_run: bool,
) -> None:
    write_metadata(
        con,
        model_name=model_name,
        version=version,
        training_rows=rows,
        accuracy=metrics.get("accuracy"),
        auc=metrics.get("auc"),
        log_loss_value=metrics.get("log_loss"),
        file_path=file_path,
        metrics_json=json.dumps(metrics),
        validation_metric=json.dumps(metrics),
        feature_importance=None,
        notes=notes,
        dry_run=dry_run,
    )


def train_ml_model(con: sqlite3.Connection, options: RunOptions, report_lines: list[str] | None = None) -> dict[str, Any]:
    return train_ml(con, options, report_lines)


def train_no_hr_model(con: sqlite3.Connection, options: RunOptions, report_lines: list[str] | None = None) -> dict[str, Any]:
    return train_no_hr(con, options, report_lines)


def calibrate_prop(con: sqlite3.Connection, options: RunOptions, prop_type: str, report_lines: list[str] | None = None) -> dict[str, Any]:
    if prop_type == "prop_calibration":
        return train_prop_calibration(con, options, report_lines)
    if prop_type == "hr_calibration":
        frame = load_hr_calibration_frame(con)
    elif prop_type == "k_calibration":
        frame = load_heuristic_calibration_frame(con, "K")
    elif prop_type == "nrfi_calibration":
        frame = load_heuristic_calibration_frame(con, "NRFI")
    else:
        raise ValueError(f"unknown prop calibration type: {prop_type}")
    return train_calibration(con, options, prop_type, frame, report_lines)


def run_retrain(dry_run: bool = False, *, test_mode: bool = False, force: bool = False, model_name: str | None = None, ablation: bool = False) -> None:
    options = RunOptions(dry_run=dry_run, test_mode=test_mode, force=force, model_name=model_name, ablation=ablation)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    report_lines = [
        f"Diamond Savant Model Report ({utc_now_iso()})",
        f"dry_run={options.dry_run} test_mode={options.test_mode} force={options.force} model={options.model_name}",
        "",
    ]

    try:
        with retrain_lock(LOCK_PATH):
            con = open_db()
            try:
                ensure_schema(con)
                log.info(
                    "Starting retrain pipeline%s%s%s%s",
                    " [dry-run]" if options.dry_run else "",
                    " [test]" if options.test_mode else "",
                    " [force]" if options.force else "",
                    f" [model={options.model_name}]" if options.model_name not in {None, '', 'all'} else "",
                )
                prop_datasets = build_prop_datasets(DB_PATH)
                train_ml_model(con, options, report_lines)
                train_no_hr_model(con, options, report_lines)
                for prop_name in ("hr", "hits", "rbi", "k", "nrfi"):
                    train_prop_model(con, options, prop_name, prop_datasets, report_lines)
                calibrate_prop(con, options, "hr_calibration", report_lines)
                calibrate_prop(con, options, "prop_calibration", report_lines)
                calibrate_prop(con, options, "k_calibration", report_lines)
                calibrate_prop(con, options, "nrfi_calibration", report_lines)
                if options.ablation:
                    report_lines.extend(run_ablation_test(con))
                write_model_report(report_lines, dry_run=options.dry_run)
                log.info("Retrain pipeline finished")
                send_completion_notification(True, "pipeline completed successfully")
            finally:
                con.close()
    except FileExistsError:
        log.error("Another retrain process is already running: %s", LOCK_PATH)
        send_completion_notification(False, "lock file already present")
        sys.exit(1)
    except Exception:
        log.exception("Retrain pipeline failed")
        send_completion_notification(False, "pipeline failed")
        sys.exit(1)


def main() -> None:
    args = parse_args()
    run_retrain(
        dry_run=args.dry_run,
        test_mode=args.test,
        force=args.force,
        model_name=args.model,
        ablation=args.ablation,
    )


if __name__ == "__main__":
    main()
