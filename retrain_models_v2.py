"""
retrain_models_v2.py
--------------------
Replaces retrain_models.py with:
  • Optuna Bayesian HPO (100 trials, TPE sampler + Hyperband pruner)
  • Classical Simulated Annealing feature selection for No-HR (85 → 15-25 features)
  • XGBoost + LightGBM + CatBoost soft-voting ensemble
  • 80/20 time-based split (no TimeSeriesSplit) for small datasets
  • Isotonic regression calibration
  • Symlink-based atomic model versioning

Usage:
    python retrain_models_v2.py --all            # retrain every model
    python retrain_models_v2.py --model no_hr
    python retrain_models_v2.py --model ml
    python retrain_models_v2.py --model hr_prop
    python retrain_models_v2.py --model k_prop
    python retrain_models_v2.py --model hits_prop
    python retrain_models_v2.py --model rbi_prop
    python retrain_models_v2.py --model nrfi
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import random
import sqlite3
import time
import unicodedata
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Core ML
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

# Optional ensemble members
try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    from catboost import CatBoostClassifier
    HAS_CAT = True
except ImportError:
    HAS_CAT = False

# Optuna
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

# Model persistence
import joblib

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

BASE_DIR     = Path(__file__).parent
DB_PATH      = BASE_DIR / "storage/db/ds_predictions.db"
MODEL_DIR    = BASE_DIR / "storage/models"
DATASET_DIR  = BASE_DIR / "storage/datasets"
METADATA_DIR = BASE_DIR / "storage/model_metadata"

for _d in (MODEL_DIR, DATASET_DIR, METADATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

OPTUNA_N_TRIALS = 100
MIN_TRAIN_ROWS  = 30   # refuse to train if fewer rows
SA_ITERATIONS   = 2000


# ---------------------------------------------------------------------------
# Feature columns (import from features.py if available, else inline fallback)
# ---------------------------------------------------------------------------

try:
    from features import (
        NO_HR_FEATURE_COLUMNS,
        ML_FEATURE_COLUMNS,
        HR_PROP_FEATURE_COLUMNS,
        HITS_PROP_FEATURE_COLUMNS,
        K_PROP_FEATURE_COLUMNS,
        RBI_PROP_FEATURE_COLUMNS,
        NRFI_PROP_FEATURE_COLUMNS,
        NO_HR_NEUTRAL_DEFAULTS,
    )
except ImportError:
    NO_HR_FEATURE_COLUMNS     = []
    ML_FEATURE_COLUMNS        = []
    HR_PROP_FEATURE_COLUMNS   = []
    HITS_PROP_FEATURE_COLUMNS = []
    K_PROP_FEATURE_COLUMNS    = []
    RBI_PROP_FEATURE_COLUMNS  = []
    NRFI_PROP_FEATURE_COLUMNS = []
    NO_HR_NEUTRAL_DEFAULTS    = {}
    logger.warning("features.py not importable — feature lists will be inferred from data columns")


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.row_factory = sqlite3.Row
    return conn


# ---------------------------------------------------------------------------
# Statcast enrichment helpers
# ---------------------------------------------------------------------------

def _normalise_pitcher_name(name: str) -> str:
    """Convert 'Max Fried' or 'Fried, Max' → 'fried, max' for Statcast matching.

    Also strips accents so 'Jesús' == 'Jesus' on both sides.
    """
    # Strip accents (NFD decompose → drop combining chars → NFC recompose)
    name = unicodedata.normalize("NFD", name)
    name = "".join(c for c in name if unicodedata.category(c) != "Mn")
    name = unicodedata.normalize("NFC", name).strip()

    # Already in "Last, First" format (from Statcast DB)?
    if "," in name:
        return name.lower()

    # "First Last" → "last, first"
    parts = name.split()
    if len(parts) >= 2:
        return f"{parts[-1]}, {' '.join(parts[:-1])}".lower()
    return name.lower()


def _load_statcast_pitcher_lookup(conn: sqlite3.Connection) -> dict[str, dict]:
    """
    Returns {normalised_name: {barrel_pct, ev95_pct, season}} using the most
    recent season available per pitcher.
    """
    try:
        df = pd.read_sql_query(
            """SELECT player_name, season, barrel_pct, ev95_pct
               FROM statcast_pitcher_stats
               ORDER BY season DESC""",
            conn,
        )
    except Exception:
        return {}
    lookup: dict[str, dict] = {}
    for _, r in df.iterrows():
        raw = str(r["player_name"] or "")
        key = _normalise_pitcher_name(raw) if raw else ""
        if key and key not in lookup:   # keep most-recent season (first due to ORDER BY)
            lookup[key] = {
                "barrel_pct": float(r["barrel_pct"] or 8.0),
                "ev95_pct":   float(r["ev95_pct"] or 42.0),
            }
    return lookup


def _load_statcast_batter_lookup(conn: sqlite3.Connection) -> dict[str, dict]:
    """
    Returns {normalised_name: {barrel_pct, ev95_pct}} (most-recent season).
    """
    try:
        df = pd.read_sql_query(
            """SELECT player_name, season, barrel_pct, ev95_pct
               FROM statcast_batter_stats
               ORDER BY season DESC""",
            conn,
        )
    except Exception:
        return {}
    lookup: dict[str, dict] = {}
    for _, r in df.iterrows():
        key = str(r["player_name"] or "").lower()
        if key and key not in lookup:
            lookup[key] = {
                "barrel_pct": float(r["barrel_pct"] or 7.5),
                "ev95_pct":   float(r["ev95_pct"] or 38.0),
            }
    return lookup


def _load_statcast_team_lookup(conn: sqlite3.Connection) -> dict[str, dict]:
    """
    Returns {team_abbrev: {barrel_pct, ev95_pct}} aggregated across all starters
    for the most recent season in statcast_pitcher_stats.
    """
    try:
        df = pd.read_sql_query(
            """
            SELECT player_name, season, barrel_pct, ev95_pct
            FROM statcast_pitcher_stats
            ORDER BY season DESC
            """,
            conn,
        )
    except Exception:
        return {}
    if df.empty:
        return {}

    # Build a per-name lookup (latest season per pitcher)
    pitcher_lk = _load_statcast_pitcher_lookup(conn)

    # Also build a games-based lookup using the games table (home_sp / away_sp)
    try:
        games_df = pd.read_sql_query(
            "SELECT home, away, home_sp, away_sp FROM games WHERE home_sp IS NOT NULL OR away_sp IS NOT NULL",
            conn,
        )
    except Exception:
        games_df = pd.DataFrame()

    team_totals: dict[str, list[dict]] = {}
    if not games_df.empty:
        for _, row in games_df.iterrows():
            for team_col, sp_col in (("home", "home_sp"), ("away", "away_sp")):
                team = str(row.get(team_col) or "").strip()
                sp   = str(row.get(sp_col) or "").strip()
                if not team or not sp:
                    continue
                key = _normalise_pitcher_name(sp)
                stats = pitcher_lk.get(key)
                if stats:
                    team_totals.setdefault(team, []).append(stats)

    team_lookup: dict[str, dict] = {}
    for team, rows in team_totals.items():
        team_lookup[team.upper()] = {
            "barrel_pct": float(sum(r["barrel_pct"] for r in rows) / len(rows)),
            "ev95_pct":   float(sum(r["ev95_pct"]   for r in rows) / len(rows)),
        }

    return team_lookup


def enrich_with_statcast(df: pd.DataFrame, conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Join Statcast pitcher metrics into a historical_games DataFrame.

    Strategy (in order of preference):
    1. Match on pitcher name columns if present (home_starter, home_sp, etc.)
    2. Fall back to team-level aggregate Statcast from the games table

    Adds / fills:
        home_pitcher_sc_barrel_pct, away_pitcher_sc_barrel_pct
        home_pitcher_sc_ev95_pct,   away_pitcher_sc_ev95_pct
    Also back-fills pitcher_barrel_allowed where NULL.
    """
    pitcher_lk = _load_statcast_pitcher_lookup(conn)
    team_lk    = _load_statcast_team_lookup(conn)

    if not pitcher_lk and not team_lk:
        logger.warning("enrich_with_statcast: no Statcast data available — skipping")
        return df

    # Check for pitcher name columns
    home_sp_col = next((c for c in ("home_starter", "home_sp", "homeSP", "home_pitcher") if c in df.columns), None)
    away_sp_col = next((c for c in ("away_starter", "away_sp", "awaySP", "away_pitcher") if c in df.columns), None)

    def _pitcher_stat(name: str | None, stat: str, default: float) -> float:
        if name:
            key = _normalise_pitcher_name(str(name))
            val = pitcher_lk.get(key, {}).get(stat)
            if val is not None:
                return float(val)
        return default

    def _team_stat(team: str | None, stat: str, default: float) -> float:
        if team:
            val = team_lk.get(str(team).upper(), {}).get(stat)
            if val is not None:
                return float(val)
        return default

    df = df.copy()
    matched = 0

    for side, sp_col, team_col, barrel_col, ev_col in (
        ("home", home_sp_col, "home_team", "home_pitcher_sc_barrel_pct", "home_pitcher_sc_ev95_pct"),
        ("away", away_sp_col, "away_team", "away_pitcher_sc_barrel_pct", "away_pitcher_sc_ev95_pct"),
    ):
        barrel_vals, ev_vals = [], []
        for idx, row in df.iterrows():
            sp_name = df.at[idx, sp_col] if sp_col and sp_col in df.columns else None
            team    = df.at[idx, team_col] if team_col in df.columns else None

            barrel = _pitcher_stat(sp_name, "barrel_pct", None)   # type: ignore[arg-type]
            ev     = _pitcher_stat(sp_name, "ev95_pct",   None)   # type: ignore[arg-type]

            if barrel is None:
                barrel = _team_stat(team, "barrel_pct", 8.0)
            else:
                matched += 1
            if ev is None:
                ev = _team_stat(team, "ev95_pct", 42.0)

            barrel_vals.append(barrel)
            ev_vals.append(ev)

        df[barrel_col] = barrel_vals
        df[ev_col]     = ev_vals

    # Back-fill pitcher_barrel_allowed where NULL
    for sc_col, existing_col in (
        ("home_pitcher_sc_barrel_pct", "home_pitcher_barrel_allowed"),
        ("away_pitcher_sc_barrel_pct", "away_pitcher_barrel_allowed"),
    ):
        if existing_col in df.columns:
            mask = df[existing_col].isna()
            df.loc[mask, existing_col] = (df.loc[mask, sc_col] / 100.0).clip(0.0, 1.0)

    pct = matched / (len(df) * 2) * 100 if len(df) else 0
    logger.info("enrich_with_statcast: %.1f%% of rows matched by pitcher name (rest by team)", pct)
    return df


def enrich_k_dataset_with_statcast(df: pd.DataFrame, conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Add pitcher_sc_barrel_pct / pitcher_sc_ev95_pct to the k_dataset.
    Matches on pitcher name.  Adds zero-filled lineup signals as placeholders.
    """
    pitcher_lk = _load_statcast_pitcher_lookup(conn)
    df = df.copy()

    def _get(name: str, stat: str, default: float) -> float:
        key = _normalise_pitcher_name(str(name or ""))
        return pitcher_lk.get(key, {}).get(stat, default)

    if "pitcher" in df.columns:
        df["pitcher_sc_barrel_pct"] = df["pitcher"].apply(
            lambda n: round(_get(n, "barrel_pct", 8.0) / 30.0, 6))    # norm 0-1 (max ~30%)
        df["pitcher_sc_ev95_pct"] = df["pitcher"].apply(
            lambda n: round(_get(n, "ev95_pct", 42.0) / 65.0, 6))     # norm 0-1 (max ~65%)
    else:
        df["pitcher_sc_barrel_pct"] = 0.5
        df["pitcher_sc_ev95_pct"]   = 0.5

    # Lineup signals — will be NULL in historical k_dataset; default to neutral
    df["lineup_sc_barrel_pct"] = 0.5
    df["lineup_sc_ev95_pct"]   = 0.5
    return df


def _load_historical_games(enrich_statcast: bool = True) -> pd.DataFrame:
    with _conn() as conn:
        try:
            # LEFT JOIN games to bring in pitcher names where available.
            # historical_games.home_sp/away_sp (backfilled via grade_and_learn)
            # takes priority; games.home_sp/away_sp covers recent games.
            df = pd.read_sql_query(
                """
                SELECT h.*,
                       COALESCE(h.home_sp, g.home_sp) AS home_sp_resolved,
                       COALESCE(h.away_sp, g.away_sp) AS away_sp_resolved
                FROM historical_games h
                LEFT JOIN games g ON h.game_pk = g.game_pk
                ORDER BY h.date
                """,
                conn,
            )
            # Use the resolved names in the columns enrich_with_statcast looks for
            df["home_sp"] = df["home_sp_resolved"].where(df["home_sp_resolved"].notna(), df.get("home_sp"))
            df["away_sp"] = df["away_sp_resolved"].where(df["away_sp_resolved"].notna(), df.get("away_sp"))
            df = df.drop(columns=["home_sp_resolved", "away_sp_resolved"], errors="ignore")

            if "date" in df.columns and "game_date" not in df.columns:
                df = df.rename(columns={"date": "game_date"})
            if enrich_statcast:
                df = enrich_with_statcast(df, conn)
            return df
        except Exception as exc:
            logger.error("Could not load historical_games: %s", exc)
            return pd.DataFrame()


def _load_dataset(name: str) -> pd.DataFrame:
    path = DATASET_DIR / f"{name}_dataset.csv"
    if not path.exists():
        logger.warning("Dataset not found: %s", path)
        return pd.DataFrame()
    df = pd.read_csv(path)
    logger.info("Loaded %d rows from %s", len(df), path)
    return df


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

def time_split(df: pd.DataFrame, date_col: str = "game_date", test_frac: float = 0.2):
    """80/20 chronological split. Safe for small datasets."""
    df = df.sort_values(date_col).reset_index(drop=True)
    split = max(MIN_TRAIN_ROWS, int(len(df) * (1 - test_frac)))
    return df.iloc[:split].copy(), df.iloc[split:].copy()


# ---------------------------------------------------------------------------
# Optuna objective
# ---------------------------------------------------------------------------

def _xgb_objective(trial: "optuna.Trial", X_train, y_train, n_class: int = 2):
    params = {
        "n_estimators":     trial.suggest_int("n_estimators", 50, 400),
        "max_depth":        trial.suggest_int("max_depth", 2, 5),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 3, 20),
        "gamma":            trial.suggest_float("gamma", 0.0, 2.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 5.0),
        "reg_lambda":       trial.suggest_float("reg_lambda", 0.5, 10.0),
        "use_label_encoder": False,
        "eval_metric":      "logloss",
        "random_state":     42,
        "n_jobs":           -1,
    }
    if n_class > 2:
        params["objective"] = "multi:softprob"
        params["num_class"]  = n_class

    model = xgb.XGBClassifier(**params)
    scores = cross_val_score(model, X_train, y_train, cv=3, scoring="roc_auc", error_score=0.5)
    return float(np.mean(scores))


def tune_xgb_optuna(X_train, y_train, n_trials: int = OPTUNA_N_TRIALS) -> dict[str, Any]:
    """Run Optuna Bayesian HPO. Falls back to sensible defaults if Optuna unavailable."""
    if not HAS_OPTUNA:
        logger.warning("Optuna not installed — using regularised defaults")
        return {
            "n_estimators": 100, "max_depth": 3, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.7,
            "min_child_weight": 5, "gamma": 0.1,
            "reg_alpha": 0.5, "reg_lambda": 2.0,
            "use_label_encoder": False, "eval_metric": "logloss",
            "random_state": 42, "n_jobs": -1,
        }

    n_class = len(np.unique(y_train))
    sampler = optuna.samplers.TPESampler(seed=42)
    pruner  = optuna.pruners.HyperbandPruner()
    study   = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(
        lambda t: _xgb_objective(t, X_train, y_train, n_class),
        n_trials=n_trials,
        show_progress_bar=False,
    )
    best = study.best_params
    best.update({"use_label_encoder": False, "eval_metric": "logloss",
                 "random_state": 42, "n_jobs": -1})
    logger.info("Optuna best AUC=%.4f  params=%s", study.best_value, best)
    return best


# ---------------------------------------------------------------------------
# Simulated Annealing feature selection
# ---------------------------------------------------------------------------

class SAFeatureSelector:
    """
    Classical Simulated Annealing for subset selection.
    Maximises cross-validated AUC while penalising feature count.
    """

    def __init__(
        self,
        estimator,
        n_features_target: int = 20,
        n_iterations: int = SA_ITERATIONS,
        T_start: float = 1.0,
        T_end: float = 0.01,
        random_state: int = 42,
    ):
        self.estimator         = estimator
        self.n_features_target = n_features_target
        self.n_iterations      = n_iterations
        self.T_start           = T_start
        self.T_end             = T_end
        self.rng               = random.Random(random_state)
        self.selected_: list[int] = []

    def _score(self, X, y, mask: list[bool]) -> float:
        cols = [i for i, m in enumerate(mask) if m]
        if len(cols) < 2:
            return 0.0
        try:
            est = copy.deepcopy(self.estimator)
            s = cross_val_score(est, X[:, cols], y, cv=3, scoring="roc_auc", error_score=0.5)
            penalty = 0.001 * max(0, len(cols) - self.n_features_target)
            return float(np.mean(s)) - penalty
        except Exception:
            return 0.0

    def fit(self, X, y) -> "SAFeatureSelector":
        n = X.shape[1]
        # Start: all features on
        current = [True] * n
        current_score = self._score(X, y, current)
        best = current[:]
        best_score = current_score

        for i in range(self.n_iterations):
            frac = i / self.n_iterations
            T = self.T_start * (self.T_end / self.T_start) ** frac

            # Flip a random feature
            flip_idx = self.rng.randint(0, n - 1)
            neighbor = current[:]
            neighbor[flip_idx] = not neighbor[flip_idx]

            # Ensure at least 2 features remain
            if sum(neighbor) < 2:
                continue

            nscore = self._score(X, y, neighbor)
            delta = nscore - current_score

            if delta > 0 or self.rng.random() < math.exp(delta / T):
                current = neighbor
                current_score = nscore
                if current_score > best_score:
                    best = current[:]
                    best_score = current_score

        self.selected_ = [i for i, m in enumerate(best) if m]
        logger.info("SA selected %d / %d features  (AUC≈%.4f)", len(self.selected_), n, best_score)
        return self

    def transform(self, X):
        return X[:, self.selected_]


# ---------------------------------------------------------------------------
# Ensemble builder
# ---------------------------------------------------------------------------

def _build_ensemble(best_xgb_params: dict, X_train, y_train):
    """
    Soft-vote XGBoost + LightGBM + CatBoost.
    Falls back gracefully when optional libs are absent.
    """
    from sklearn.ensemble import VotingClassifier

    estimators = []

    xgb_model = xgb.XGBClassifier(**best_xgb_params)
    estimators.append(("xgb", xgb_model))

    if HAS_LGB:
        lgb_model = lgb.LGBMClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            num_leaves=20, min_child_samples=10,
            reg_alpha=0.3, reg_lambda=1.0,
            random_state=42, n_jobs=-1, verbose=-1,
        )
        estimators.append(("lgb", lgb_model))

    if HAS_CAT:
        cat_model = CatBoostClassifier(
            iterations=200, depth=4, learning_rate=0.05,
            l2_leaf_reg=3.0, random_seed=42, verbose=0,
        )
        estimators.append(("cat", cat_model))

    if len(estimators) == 1:
        return estimators[0][1]   # single model, no voting overhead

    return VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)


# ---------------------------------------------------------------------------
# Common train + save flow
# ---------------------------------------------------------------------------

_LEAKY_COLS = frozenset({
    "id", "game_pk", "result_home_win",
    "score", "prob", "calibrated_prob", "raw_model_prob",
    "prediction_score", "model_prob",
})

def _prepare_features(df: pd.DataFrame, feature_cols: list[str], target_col: str):
    """
    Intersect requested feature columns with what's actually in df.
    Returns (X_np, y_np, used_cols).
    """
    available = [c for c in feature_cols if c in df.columns] if feature_cols else []
    if not available:
        # Auto-infer: all numeric columns except the target and known leaky cols
        available = [
            c for c in df.columns
            if c != target_col
            and c not in _LEAKY_COLS
            and pd.api.types.is_numeric_dtype(df[c])
            and df[c].nunique() > 1
        ]
    # Always exclude leaky columns even if explicitly requested
    available = [c for c in available if c not in _LEAKY_COLS]
    if not available:
        raise ValueError("No usable feature columns found")

    sub = df[available + [target_col]].dropna(subset=[target_col])
    # Fill numeric NaNs with column medians
    sub = sub.copy()
    for col in available:
        if sub[col].isna().any():
            sub[col] = sub[col].fillna(sub[col].median())

    X = sub[available].values.astype(np.float32)
    y = sub[target_col].values.astype(int)
    return X, y, available


def _atomic_symlink(target: Path, link: Path) -> None:
    """Atomic temp → rename symlink update."""
    tmp = link.parent / (link.name + ".tmp")
    if tmp.is_symlink():
        tmp.unlink()
    tmp.symlink_to(target.name)
    tmp.replace(link)


def _save_model(model, name: str, metadata: dict) -> Path:
    ts   = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    file = MODEL_DIR / f"{name}_{ts}.pkl"
    link = MODEL_DIR / f"{name}_latest.pkl"
    # Save as a dict so all load functions get {"model": ..., "feature_names": ...}
    payload = {
        "model": model,
        "feature_names": metadata.get("feature_cols", []),
        "calibrator": None,
    }
    joblib.dump(payload, file)
    _atomic_symlink(file, link)

    meta_path = METADATA_DIR / f"{name}.json"
    metadata["trained_at"] = ts
    metadata["file"] = file.name
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Saved %s → %s  (AUC=%.4f)", name, file.name, metadata.get("test_auc", 0))
    _write_db_metadata(name, metadata)
    return link


def _write_db_metadata(name: str, metadata: dict) -> None:
    """Record honest out-of-sample metrics in the model_metadata DB table so the
    dashboard/API report real AUC instead of stale vanity numbers (the table used
    to show a fake AUC=1.0). Best-effort: the model is already saved by the time we
    get here, so a DB failure must never abort the retrain."""
    try:
        db_name = name[:-6] if name.endswith("_model") else name  # "ml_model" -> "ml"
        auc = float(metadata.get("test_auc") or 0.0)
        loss = metadata.get("test_loss")
        test_n = int(metadata.get("test_rows") or 0)
        rows = int(metadata.get("total_rows") or 0)
        if test_n == 0:
            note = "metrics skipped (test set too small / single-class)"
        elif test_n < 50:
            note = f"test_n={test_n} — TOO SMALL to trust; treat as unreliable"
        elif auc < 0.52:
            note = f"test_n={test_n} — at/near coin-flip"
        else:
            note = f"test_n={test_n} — honest out-of-sample holdout"
        metrics = json.dumps({"auc": auc, "log_loss": loss, "test_n": test_n,
                              "trained_at": metadata.get("trained_at")})
        now = datetime.utcnow().isoformat()
        conn = _conn()
        try:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(model_metadata)")}
            if "model_name" not in cols:
                return
            ver = conn.execute(
                "SELECT COALESCE(MAX(version),0)+1 FROM model_metadata WHERE model_name=?",
                (db_name,),
            ).fetchone()[0]
            conn.execute("UPDATE model_metadata SET is_active=0 WHERE model_name=?", (db_name,))
            conn.execute(
                """INSERT INTO model_metadata
                   (model_name, version, created_at, auc, log_loss, training_rows,
                    file_path, notes, is_active, metrics_json)
                   VALUES (?,?,?,?,?,?,?,?,1,?)""",
                (db_name, ver, now, auc, loss, rows,
                 f"storage/models/{name}_latest.pkl", note, metrics),
            )
            conn.commit()
            logger.info("  DB metadata: %s v%d  AUC=%.4f  n=%d", db_name, ver, auc, test_n)
        finally:
            conn.close()
    except Exception as exc:
        logger.warning("could not write DB metadata for %s: %s", name, exc)


def _train_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model_name: str,
    use_sa: bool = False,
    n_optuna_trials: int = OPTUNA_N_TRIALS,
) -> None:
    if len(df) < MIN_TRAIN_ROWS:
        logger.warning("%s: only %d rows — need ≥%d. Skipping.", model_name, len(df), MIN_TRAIN_ROWS)
        return

    date_col = next((c for c in ("game_date", "prediction_date") if c in df.columns), None)
    if date_col:
        train_df, test_df = time_split(df, date_col)
    else:
        split = int(len(df) * 0.8)
        train_df, test_df = df.iloc[:split], df.iloc[split:]

    X_train, y_train, used_cols = _prepare_features(train_df, feature_cols, target_col)
    X_test,  y_test,  _         = _prepare_features(test_df,  used_cols,    target_col)

    if len(np.unique(y_train)) < 2:
        logger.warning("%s: target has only one class in train split — skipping.", model_name)
        return

    # Optional SA feature selection
    sa_selector = None
    if use_sa and len(used_cols) > 25:
        base_xgb = xgb.XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05,
            min_child_weight=5, gamma=0.1, reg_alpha=0.5, reg_lambda=2.0,
            use_label_encoder=False, eval_metric="logloss", n_jobs=-1, random_state=42,
        )
        sa_selector = SAFeatureSelector(base_xgb, n_features_target=20, n_iterations=SA_ITERATIONS)
        sa_selector.fit(X_train, y_train)
        X_train = sa_selector.transform(X_train)
        X_test  = sa_selector.transform(X_test)
        used_cols = [used_cols[i] for i in sa_selector.selected_]

    # Optuna HPO
    best_params = tune_xgb_optuna(X_train, y_train, n_trials=n_optuna_trials)

    # Ensemble
    raw_model = _build_ensemble(best_params, X_train, y_train)
    raw_model.fit(X_train, y_train)

    # Calibration (isotonic via cross-val — works across all sklearn versions)
    if len(y_train) > 60 and len(np.unique(y_train)) > 1:
        try:
            model = CalibratedClassifierCV(raw_model, method="isotonic", cv=3)
            model.fit(X_train, y_train)
        except Exception as cal_exc:
            logger.warning("Calibration failed (%s) — using uncalibrated model", cal_exc)
            model = raw_model
    else:
        model = raw_model

    # Metrics
    metadata: dict[str, Any] = {"feature_cols": used_cols, "target_col": target_col}
    if len(y_test) > 0 and len(np.unique(y_test)) > 1:
        try:
            proba = model.predict_proba(X_test)[:, 1]
            metadata["test_auc"]  = round(float(roc_auc_score(y_test, proba)), 4)
            metadata["test_loss"] = round(float(log_loss(y_test, proba)), 4)
            metadata["test_rows"] = int(len(y_test))
            logger.info(
                "%s → AUC=%.4f  LogLoss=%.4f  (test_n=%d)",
                model_name, metadata["test_auc"], metadata["test_loss"], metadata["test_rows"],
            )
        except Exception as exc:
            logger.warning("%s metrics failed: %s", model_name, exc)
    else:
        metadata["test_auc"] = 0.0
        logger.warning("%s: test set too small or single-class — metrics skipped", model_name)

    # Persist SA selector alongside model if used
    if sa_selector is not None:
        sel_path = MODEL_DIR / f"{model_name}_sa_selector.pkl"
        joblib.dump(sa_selector, sel_path)

    metadata["total_rows"] = int(len(df))
    _save_model(model, model_name, metadata)


# ---------------------------------------------------------------------------
# Individual model trainers
# ---------------------------------------------------------------------------

def train_no_hr() -> None:
    logger.info("=== Training no_hr model ===")
    df = _load_historical_games()
    if df.empty:
        return
    if "no_hr" not in df.columns:
        if "total_runs" in df.columns:
            df["no_hr"] = (df["total_hr"] == 0).astype(int) if "total_hr" in df.columns else 0
        else:
            logger.warning("no_hr target column not found in historical_games")
            return
    # Drop columns that directly determine the target (data leakage)
    df = df.drop(columns=["hr_count", "total_hr"], errors="ignore")
    _train_model(df, NO_HR_FEATURE_COLUMNS, "no_hr", "no_hr_model", use_sa=True)


def train_ml() -> None:
    logger.info("=== Training ml_model ===")
    df = _load_historical_games()
    if df.empty:
        return
    # Try multiple possible column names
    if "result_home_win" in df.columns:
        target = "result_home_win"
    elif "home_win" in df.columns:
        target = "home_win"
    elif "home_score" in df.columns and "away_score" in df.columns:
        df["result_home_win"] = (df["home_score"] > df["away_score"]).astype(int)
        target = "result_home_win"
    else:
        logger.warning("Cannot derive home_win from historical_games — skipping ml_model")
        return
    _train_model(df, ML_FEATURE_COLUMNS, target, "ml_model")


def train_hr_prop() -> None:
    logger.info("=== Training hr_prop model ===")
    df = _load_dataset("hr")
    if df.empty:
        return
    target = "hit_hr" if "hit_hr" in df.columns else "hr"
    if target not in df.columns:
        logger.warning("HR target column not found in hr_dataset.csv")
        return
    # Validate that at least some non-leaky features exist before training
    non_leaky_numeric = [
        c for c in df.columns
        if c != target
        and c not in _LEAKY_COLS
        and pd.api.types.is_numeric_dtype(df[c])
        and df[c].nunique() > 1
    ]
    requested_available = [c for c in HR_PROP_FEATURE_COLUMNS if c in df.columns and c not in _LEAKY_COLS]
    if not non_leaky_numeric and not requested_available:
        logger.warning(
            "hr_prop dataset has no non-leaky numeric features — skipping. "
            "hr_dataset.csv needs engineered features (batter_power_score, ops_score, etc.)"
        )
        return
    _train_model(df, HR_PROP_FEATURE_COLUMNS, target, "hr_prop_model")


def train_hits_prop() -> None:
    logger.info("=== Training hits_prop model ===")
    df = _load_dataset("hits")
    if df.empty:
        return
    target = "hits_over" if "hits_over" in df.columns else "hits"
    _train_model(df, HITS_PROP_FEATURE_COLUMNS, target, "hits_prop_model")


def train_k_prop() -> None:
    logger.info("=== Training k_prop model ===")
    df = _load_dataset("k")
    if df.empty:
        return
    target = "k_over" if "k_over" in df.columns else "k"
    if target not in df.columns:
        logger.warning("k target column not found — skipping")
        return
    vc = df[target].value_counts()
    if vc.min() < 10:
        logger.warning(
            "k_prop target severely imbalanced (%s) — skipping training (need graded outcomes). "
            "Grade historical K prop outcomes in k_dataset.csv first.",
            vc.to_dict()
        )
        return
    # Enrich with Statcast pitcher data before training
    with _conn() as conn:
        df = enrich_k_dataset_with_statcast(df, conn)
    _train_model(df, K_PROP_FEATURE_COLUMNS, target, "k_prop_model")


def train_rbi_prop() -> None:
    logger.info("=== Training rbi_prop model ===")
    df = _load_dataset("rbi")
    if df.empty:
        return
    target = "rbi_over" if "rbi_over" in df.columns else "rbi"
    if target not in df.columns:
        logger.warning("rbi target column not found — skipping")
        return
    vc = df[target].value_counts()
    if vc.min() < 10:
        logger.warning(
            "rbi_prop target severely imbalanced (%s) — skipping training (need graded outcomes)",
            vc.to_dict()
        )
        return
    _train_model(df, RBI_PROP_FEATURE_COLUMNS, target, "rbi_prop_model")


def train_nrfi() -> None:
    logger.info("=== Training nrfi model ===")
    # Always use historical_games directly — it has 100+ feature columns
    df = _load_historical_games()
    if df.empty:
        logger.warning("historical_games empty — skipping nrfi")
        return
    target = "no_hr" if "no_hr" in df.columns else "nrfi"
    if target not in df.columns:
        logger.warning("nrfi/no_hr target column not found in historical_games — skipping")
        return
    # Drop columns that directly determine the target and hard leakage identifiers
    drop_cols = [
        "hr_count", "total_hr",
        "no_hr" if target != "no_hr" else "nrfi",
        "id", "game_pk", "result_home_win",
        "closing_odds_home", "closing_odds_away",
        "closing_implied_home", "closing_implied_away",
        "model_prob_home", "home_win_prob",
        "clv_captured",
    ]
    df = df.drop(columns=drop_cols, errors="ignore")
    _train_model(df, NRFI_PROP_FEATURE_COLUMNS, target, "nrfi_model")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

ALL_TRAINERS = {
    "no_hr":     train_no_hr,
    "ml":        train_ml,
    "hr_prop":   train_hr_prop,
    "hits_prop": train_hits_prop,
    "k_prop":    train_k_prop,
    "rbi_prop":  train_rbi_prop,
    "nrfi":      train_nrfi,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Retrain Diamond Savant models (Optuna + SA)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--all",   action="store_true", help="Retrain all models")
    g.add_argument("--model", choices=list(ALL_TRAINERS), help="Retrain one specific model")
    p.add_argument("--trials", type=int, default=OPTUNA_N_TRIALS, help="Optuna trials per model")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    OPTUNA_N_TRIALS = args.trials

    t0 = time.time()
    if args.all:
        for name, fn in ALL_TRAINERS.items():
            try:
                fn()
            except Exception as exc:
                logger.error("Error training %s: %s", name, exc)
    else:
        ALL_TRAINERS[args.model]()

    logger.info("Total retrain time: %.1fs", time.time() - t0)
