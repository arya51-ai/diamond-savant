#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import pickle
try:
    import joblib as _joblib
except ImportError:
    _joblib = None  # type: ignore
import sqlite3
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

try:
    import httpx
except ImportError:
    httpx = None

try:
    import statsapi
except ImportError:
    statsapi = None

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from features import (
    HITS_PROP_FEATURE_COLUMNS,
    HR_PROP_FEATURE_COLUMNS,
    K_PROP_FEATURE_COLUMNS,
    ML_FEATURE_COLUMNS,
    ML_NEUTRAL_DEFAULTS,
    NRFI_PROP_FEATURE_COLUMNS,
    NO_HR_FEATURE_COLUMNS,
    NO_HR_NEUTRAL_DEFAULTS,
    RBI_PROP_FEATURE_COLUMNS,
    build_ml_feature_vector,
    build_no_hr_feature_vector,
    coerce_feature_row,
    feature_frame_from_rows,
)
from hr_props_engine import DEFAULT_HR_ODDS_PATH, VENUE_HR_FACTORS, run_hr_props_engine
from odds_ingest import collect_normalized_odds, fetch_game_moneyline_odds, scan_hr_prop_market
from paths import (
    DB_PATH,
    EXPORT_JSON_PATH,
    LOG_DIR,
    MANUAL_PROP_ODDS_PATH,
    PLAYER_DATA_JS_PATH,
    PREDICT_LOG_PATH,
)


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = PLAYER_DATA_JS_PATH
EXPORT_PATH = EXPORT_JSON_PATH
MODEL_PATH = BASE_DIR / "ds_trained_model.pkl"
NO_HR_MODEL_PATH = BASE_DIR / "no_hr_model.pkl"
HR_PROP_MODEL_PATH = BASE_DIR / "hr_prop_model.pkl"
HITS_PROP_MODEL_PATH = BASE_DIR / "hits_prop_model.pkl"
RBI_PROP_MODEL_PATH = BASE_DIR / "rbi_prop_model.pkl"
K_PROP_MODEL_PATH = BASE_DIR / "k_prop_model.pkl"
NRFI_PROP_MODEL_PATH = BASE_DIR / "nrfi_prop_model.pkl"
CALIBRATION_DATA_PATH = BASE_DIR / "ds_prop_calibration.json"
HR_CALIBRATION_PATH = BASE_DIR / "hr_calibration.json"
K_CALIBRATION_PATH = BASE_DIR / "k_calibration.json"
NRFI_CALIBRATION_PATH = BASE_DIR / "nrfi_calibration.json"
ENGINE_NAME = "value_betting_engine_v2"
ODDS_API_URL = "https://api.the-odds-api.com/v4/sports/baseball_mlb/odds/"
BOOKMAKERS = ("fanduel", "draftkings")
logger = logging.getLogger("diamond_savant.make_predictions")
_UMP_MISSING_WARNED = False
_CATCHER_ABS_MISSING_WARNED = False
_HEURISTIC_CALIBRATION_CACHE: dict[str, dict[str, Any]] | None = None
_PROP_MODEL_CACHE: dict[str, dict[str, Any] | None] = {}


def setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    active_logger = logging.getLogger("diamond_savant.make_predictions")
    active_logger.setLevel(getattr(logging, os.getenv("DS_LOG_LEVEL", "INFO").upper(), logging.INFO))
    active_logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [predict] %(levelname)s %(message)s")

    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    active_logger.addHandler(stream)

    rotating = RotatingFileHandler(PREDICT_LOG_PATH, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
    rotating.setFormatter(formatter)
    active_logger.addHandler(rotating)
    return active_logger


if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")
logger = setup_logging()

TEAM_ALIASES = {
    "Arizona Diamondbacks": "ARI",
    "Atlanta Braves": "ATL",
    "Athletics": "OAK",
    "Baltimore Orioles": "BAL",
    "Boston Red Sox": "BOS",
    "Chicago Cubs": "CHC",
    "Chicago White Sox": "CWS",
    "Cincinnati Reds": "CIN",
    "Cleveland Guardians": "CLE",
    "Colorado Rockies": "COL",
    "Detroit Tigers": "DET",
    "Houston Astros": "HOU",
    "Kansas City Royals": "KC",
    "Los Angeles Angels": "LAA",
    "Los Angeles Dodgers": "LAD",
    "Miami Marlins": "MIA",
    "Milwaukee Brewers": "MIL",
    "Minnesota Twins": "MIN",
    "New York Mets": "NYM",
    "New York Yankees": "NYY",
    "Philadelphia Phillies": "PHI",
    "Pittsburgh Pirates": "PIT",
    "San Diego Padres": "SD",
    "San Francisco Giants": "SF",
    "Seattle Mariners": "SEA",
    "St. Louis Cardinals": "STL",
    "Tampa Bay Rays": "TB",
    "Texas Rangers": "TEX",
    "Toronto Blue Jays": "TOR",
    "Washington Nationals": "WSH",
    "WSN": "WSH",   # MLB-StatsAPI uses WSN; normalize to WSH
    "CHW": "CWS",   # White Sox alternate
    "OAK": "ATH",   # Athletics moved to Las Vegas (some sources still say OAK)
    "ARI": "ARI",
    "ATL": "ATL",
    "BAL": "BAL",
    "BOS": "BOS",
    "CHC": "CHC",
    "CIN": "CIN",
    "CLE": "CLE",
    "COL": "COL",
    "CWS": "CWS",
    "DET": "DET",
    "HOU": "HOU",
    "KC": "KC",
    "LAA": "LAA",
    "LAD": "LAD",
    "MIA": "MIA",
    "MIL": "MIL",
    "MIN": "MIN",
    "NYM": "NYM",
    "NYY": "NYY",
    "OAK": "OAK",
    "PHI": "PHI",
    "PIT": "PIT",
    "SD": "SD",
    "SEA": "SEA",
    "SF": "SF",
    "STL": "STL",
    "TB": "TB",
    "TEX": "TEX",
    "TOR": "TOR",
    "WSH": "WSH",
}

SPLIT_KEYS = {
    "L": ("opsVsLHP", "ops_vs_lhp", "wobaVsLHP", "woba_vs_lhp", "xwobaVsLHP", "xwoba_vs_lhp"),
    "R": ("opsVsRHP", "ops_vs_rhp", "wobaVsRHP", "woba_vs_rhp", "xwobaVsRHP", "xwoba_vs_rhp"),
}

VENUE_METADATA = {
    "Yankee Stadium": {"lat": 40.8296, "lon": -73.9262, "roof": False},
    "Fenway Park": {"lat": 42.3467, "lon": -71.0972, "roof": False},
    "Oriole Park at Camden Yards": {"lat": 39.2839, "lon": -76.6217, "roof": False},
    "Camden Yards": {"lat": 39.2839, "lon": -76.6217, "roof": False},
    "Rogers Centre": {"lat": 43.6414, "lon": -79.3894, "roof": True},
    "Tropicana Field": {"lat": 27.7683, "lon": -82.6534, "roof": True},
    "loanDepot park": {"lat": 25.7781, "lon": -80.2197, "roof": True},
    "Citi Field": {"lat": 40.7571, "lon": -73.8458, "roof": False},
    "Citizens Bank Park": {"lat": 39.9061, "lon": -75.1665, "roof": False},
    "Nationals Park": {"lat": 38.8729, "lon": -77.0074, "roof": False},
    "Truist Park": {"lat": 33.8908, "lon": -84.4677, "roof": False},
    "Wrigley Field": {"lat": 41.9484, "lon": -87.6553, "roof": False},
    "Guaranteed Rate Field": {"lat": 41.8300, "lon": -87.6338, "roof": False},
    "American Family Field": {"lat": 43.0280, "lon": -87.9712, "roof": True},
    "Busch Stadium": {"lat": 38.6226, "lon": -90.1928, "roof": False},
    "Great American Ball Park": {"lat": 39.0979, "lon": -84.5066, "roof": False},
    "PNC Park": {"lat": 40.4469, "lon": -80.0057, "roof": False},
    "Progressive Field": {"lat": 41.4962, "lon": -81.6852, "roof": False},
    "Comerica Park": {"lat": 42.3390, "lon": -83.0485, "roof": False},
    "Target Field": {"lat": 44.9817, "lon": -93.2776, "roof": False},
    "Kauffman Stadium": {"lat": 39.0517, "lon": -94.4803, "roof": False},
    "Daikin Park": {"lat": 29.7573, "lon": -95.3555, "roof": True},
    "Minute Maid Park": {"lat": 29.7573, "lon": -95.3555, "roof": True},
    "Globe Life Field": {"lat": 32.7473, "lon": -97.0845, "roof": True},
    "T-Mobile Park": {"lat": 47.5914, "lon": -122.3325, "roof": True},
    "Angel Stadium": {"lat": 33.8003, "lon": -117.8827, "roof": False},
    "Dodger Stadium": {"lat": 34.0739, "lon": -118.2400, "roof": False},
    "Petco Park": {"lat": 32.7073, "lon": -117.1573, "roof": False},
    "Oracle Park": {"lat": 37.7786, "lon": -122.3893, "roof": False},
    "Coors Field": {"lat": 39.7559, "lon": -104.9942, "roof": False},
    "Chase Field": {"lat": 33.4453, "lon": -112.0667, "roof": True},
    "Sutter Health Park": {"lat": 38.5800, "lon": -121.5136, "roof": False},
}

TEAM_ID_CACHE: dict[str, int | None] = {}
BULLPEN_CONTEXT_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
GAME_HR_COUNT_CACHE: dict[int, dict[str, Any]] = {}

CALIBRATION_CURVES = {
    "hr": {"midpoint": 63.0, "slope": 0.095, "floor": 0.02, "ceiling": 0.38},
    "k": {"midpoint": 58.0, "slope": 0.082, "floor": 0.12, "ceiling": 0.78},
    "nrfi": {"midpoint": 56.0, "slope": 0.088, "floor": 0.34, "ceiling": 0.78},
    "hits": {"midpoint": 51.0, "slope": 0.085, "floor": 0.18, "ceiling": 0.72},
    "rbi": {"midpoint": 43.0, "slope": 0.092, "floor": 0.03, "ceiling": 0.46},
}

PITCH_TYPE_KEYS = {
    "four-seam fastball": ("wobaVsFourSeam", "woba_vs_four_seam", "xwobaVsFourSeam", "xwoba_vs_four_seam", "opsVsFourSeam", "ops_vs_four_seam", "avg_vs_ff", "xwoba_vs_ff", "woba_vs_ff", "ops_vs_ff", "avg_vs_FF"),
    "ff": ("wobaVsFourSeam", "woba_vs_four_seam", "xwobaVsFourSeam", "xwoba_vs_four_seam", "opsVsFourSeam", "ops_vs_four_seam", "avg_vs_ff", "xwoba_vs_ff", "woba_vs_ff", "ops_vs_ff", "avg_vs_FF"),
    "sinker": ("wobaVsSinker", "woba_vs_sinker", "xwobaVsSinker", "xwoba_vs_sinker", "opsVsSinker", "ops_vs_sinker", "avg_vs_si", "xwoba_vs_si", "woba_vs_si", "ops_vs_si"),
    "si": ("wobaVsSinker", "woba_vs_sinker", "xwobaVsSinker", "xwoba_vs_sinker", "opsVsSinker", "ops_vs_sinker", "avg_vs_si", "xwoba_vs_si", "woba_vs_si", "ops_vs_si"),
    "slider": ("wobaVsSlider", "woba_vs_slider", "xwobaVsSlider", "xwoba_vs_slider", "opsVsSlider", "ops_vs_slider", "avg_vs_sl", "xwoba_vs_sl", "woba_vs_sl", "ops_vs_sl", "avg_vs_SL"),
    "sl": ("wobaVsSlider", "woba_vs_slider", "xwobaVsSlider", "xwoba_vs_slider", "opsVsSlider", "ops_vs_slider", "avg_vs_sl", "xwoba_vs_sl", "woba_vs_sl", "ops_vs_sl", "avg_vs_SL"),
    "curveball": ("wobaVsCurveball", "woba_vs_curveball", "xwobaVsCurveball", "xwoba_vs_curveball", "opsVsCurveball", "ops_vs_curveball", "avg_vs_cu", "xwoba_vs_cu", "woba_vs_cu", "ops_vs_cu"),
    "cu": ("wobaVsCurveball", "woba_vs_curveball", "xwobaVsCurveball", "xwoba_vs_curveball", "opsVsCurveball", "ops_vs_curveball", "avg_vs_cu", "xwoba_vs_cu", "woba_vs_cu", "ops_vs_cu"),
    "changeup": ("wobaVsChangeup", "woba_vs_changeup", "xwobaVsChangeup", "xwoba_vs_changeup", "opsVsChangeup", "ops_vs_changeup", "avg_vs_ch", "xwoba_vs_ch", "woba_vs_ch", "ops_vs_ch", "avg_vs_CH"),
    "ch": ("wobaVsChangeup", "woba_vs_changeup", "xwobaVsChangeup", "xwoba_vs_changeup", "opsVsChangeup", "ops_vs_changeup", "avg_vs_ch", "xwoba_vs_ch", "woba_vs_ch", "ops_vs_ch", "avg_vs_CH"),
    "cutter": ("wobaVsCutter", "woba_vs_cutter", "xwobaVsCutter", "xwoba_vs_cutter", "opsVsCutter", "ops_vs_cutter", "avg_vs_fc", "xwoba_vs_fc", "woba_vs_fc", "ops_vs_fc"),
    "fc": ("wobaVsCutter", "woba_vs_cutter", "xwobaVsCutter", "xwoba_vs_cutter", "opsVsCutter", "ops_vs_cutter", "avg_vs_fc", "xwoba_vs_fc", "woba_vs_fc", "ops_vs_fc"),
}

PITCH_CODE_ALIASES = {
    "ff": "FF",
    "four-seam fastball": "FF",
    "four_seam": "FF",
    "4-seam": "FF",
    "fastball": "FF",
    "si": "SI",
    "sinker": "SI",
    "sl": "SL",
    "slider": "SL",
    "ch": "CH",
    "changeup": "CH",
    "cu": "CU",
    "curveball": "CU",
    "fc": "FC",
    "cutter": "FC",
}


def resolve_artifact_path(default_path: Path, env_var: str | None = None) -> Path:
    if env_var:
        override = os.getenv(env_var)
        if override:
            return Path(override).expanduser()
    return default_path


PROP_MODEL_PATHS = {
    "hr": (HR_PROP_MODEL_PATH, "DS_HR_PROP_MODEL_PATH"),
    "hits": (HITS_PROP_MODEL_PATH, "DS_HITS_PROP_MODEL_PATH"),
    "rbi": (RBI_PROP_MODEL_PATH, "DS_RBI_PROP_MODEL_PATH"),
    "k": (K_PROP_MODEL_PATH, "DS_K_PROP_MODEL_PATH"),
    "nrfi": (NRFI_PROP_MODEL_PATH, "DS_NRFI_PROP_MODEL_PATH"),
}


def safe_float(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    if isinstance(value, bool):
        return default
    try:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "null", "n/a", "na", "--", "-"}:
            return default
        return float(text)
    except (TypeError, ValueError):
        return default


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def american_to_implied(odds: float | int | None) -> float | None:
    odds_float = safe_float(odds)
    if odds_float is None or odds_float == 0:
        return None
    if odds_float > 0:
        return 100.0 / (odds_float + 100.0)
    return abs(odds_float) / (abs(odds_float) + 100.0)


def prob_to_american(probability: float | None) -> int | None:
    prob = safe_float(probability)
    if prob is None or prob <= 0 or prob >= 1:
        return None
    if prob >= 0.5:
        return round(-(prob / (1 - prob)) * 100)
    return round(((1 - prob) / prob) * 100)


def american_to_decimal(odds: float | int | None) -> float | None:
    odds_float = safe_float(odds)
    if odds_float is None or odds_float == 0:
        return None
    if odds_float > 0:
        return 1.0 + (odds_float / 100.0)
    return 1.0 + (100.0 / abs(odds_float))


def better_prop_odds(current: float | int | None, candidate: float | int | None) -> float | None:
    current_decimal = american_to_decimal(current)
    candidate_decimal = american_to_decimal(candidate)
    if candidate_decimal is None:
        return safe_float(current)
    if current_decimal is None or candidate_decimal > current_decimal:
        return safe_float(candidate)
    return safe_float(current)


def remove_vig(away_odds: float | int | None, home_odds: float | int | None) -> dict[str, float | None]:
    away_implied = american_to_implied(away_odds)
    home_implied = american_to_implied(home_odds)
    if away_implied is None or home_implied is None:
        return {
            "away_implied": away_implied,
            "home_implied": home_implied,
            "away_no_vig": None,
            "home_no_vig": None,
            "hold": None,
        }

    total = away_implied + home_implied
    if total <= 0:
        away_no_vig = None
        home_no_vig = None
    else:
        away_no_vig = away_implied / total
        home_no_vig = home_implied / total

    return {
        "away_implied": away_implied,
        "home_implied": home_implied,
        "away_no_vig": away_no_vig,
        "home_no_vig": home_no_vig,
        "hold": total - 1.0,
    }


def expected_value(probability: float, odds: float | int | None) -> float | None:
    decimal_odds = american_to_decimal(odds)
    if decimal_odds is None:
        return None
    return (probability * decimal_odds) - 1.0


def fractional_kelly(
    probability: float,
    odds: float | int | None,
    fraction: float,
    cap: float = 0.05,
) -> float:
    """Fractional Kelly stake as a fraction of bankroll, hard-capped for safety.

    The raw Kelly criterion can recommend dangerously large stakes when the model edge or
    the price is high — and at this model's honest AUC, an apparent large edge is more likely
    noise than signal. We therefore (a) take a FRACTION of full Kelly (default ¼) and (b) clamp
    the result to `cap` (default 5% of bankroll). The clamp previously existed only in the
    bankroll-simulation path; applying it here protects every caller, including live serving."""
    decimal_odds = american_to_decimal(odds)
    if decimal_odds is None or decimal_odds <= 1.0:
        return 0.0

    b = decimal_odds - 1.0
    q = 1.0 - probability
    raw_kelly = ((b * probability) - q) / b
    if raw_kelly <= 0:
        return 0.0
    return min(raw_kelly * fraction, cap)


def profit_for_stake(stake: float, odds: float | int | None, won: bool) -> float:
    odds_float = safe_float(odds)
    if stake <= 0 or odds_float is None:
        return 0.0
    if not won:
        return -stake
    if odds_float > 0:
        return stake * odds_float / 100.0
    return stake * 100.0 / abs(odds_float)


def normalize_team(name: str | None) -> str:
    if not name:
        return ""
    text = str(name).strip()
    if text in TEAM_ALIASES:
        return TEAM_ALIASES[text]
    for source, abbr in TEAM_ALIASES.items():
        if source in text:
            return abbr
    upper = text.upper()
    if upper in TEAM_ALIASES:
        return TEAM_ALIASES[upper]
    return upper[:3]


def canonical_pitch_code(pitch_type: str | None) -> str | None:
    return PITCH_CODE_ALIASES.get(str(pitch_type or "").strip().lower())


def percent_like(value: Any) -> float | None:
    numeric = safe_float(value)
    if numeric is None:
        return None
    if 0.0 <= numeric <= 1.0:
        return numeric * 100.0
    return numeric


def pitcher_allowed_value(
    pitcher: dict[str, Any] | None,
    key: str,
    fallback_keys: tuple[str, ...] = (),
    default: float | None = None,
) -> float | None:
    pitcher = pitcher or {}
    allowed = pitcher.get("allowed_stats") or {}
    value = safe_float(allowed.get(key))
    if key in {"barrel_allowed", "hard_hit_allowed"}:
        value = percent_like(value)
    if value is not None:
        return value
    for fallback_key in (key, *fallback_keys):
        value = safe_float(pitcher.get(fallback_key))
        if key in {"barrel_allowed", "hard_hit_allowed"}:
            value = percent_like(value)
        if value is not None:
            return value
    return default


def batter_pitch_split_stat(player: dict[str, Any], pitch_type: str | None, stat: str) -> float | None:
    pitch_code = canonical_pitch_code(pitch_type)
    split_payload = player.get("pitch_type_splits") or {}
    if pitch_code and isinstance(split_payload, dict):
        pitch_row = split_payload.get(pitch_code) or {}
        value = safe_float(pitch_row.get(stat))
        if value is not None:
            return value
    lowered = (pitch_code or str(pitch_type or "")).lower()
    direct_keys = (
        f"{stat}_vs_{lowered}",
        f"{stat}_vs_{pitch_code}" if pitch_code else "",
        f"{stat}Vs{pitch_code}" if pitch_code else "",
    )
    for key in direct_keys:
        if not key:
            continue
        value = safe_float(player.get(key))
        if value is not None:
            return value
    return None


def extract_umpire_rating(game: dict[str, Any]) -> float:
    global _UMP_MISSING_WARNED
    rating = safe_float((game.get("umpire_context") or {}).get("rating"))
    if rating is None:
        if not _UMP_MISSING_WARNED:
            logger.warning("Missing umpire rating in game payload; defaulting to neutral 0.5")
            _UMP_MISSING_WARNED = True
        return 0.5
    return clamp(rating, 0.0, 1.0)


def extract_catcher_abs_score(game: dict[str, Any], season: int) -> float:
    global _CATCHER_ABS_MISSING_WARNED
    catcher_context = game.get("catcher_context") or {}
    scores = []
    for side in ("away", "home"):
        team_key = normalize_team(game.get(side))
        ctx = catcher_context.get(team_key) or catcher_context.get(side) or {}
        score = safe_float(ctx.get("abs_score"))
        if score is None:
            overturn = safe_float(ctx.get("abs_overturn_rate"))
            framing = safe_float(ctx.get("framing_rate"))
            if overturn is not None or framing is not None:
                score = 0.5 + (((overturn or 0.5) - 0.5) * 0.35) + (((framing or 0.5) - 0.5) * 0.2)
        if score is not None:
            scores.append(clamp(score, 0.0, 1.0))
    if scores:
        return round(sum(scores) / len(scores), 4)
    if season >= 2026 and not _CATCHER_ABS_MISSING_WARNED:
        logger.warning("Missing catcher ABS score in game payload; defaulting to neutral 0.5")
        _CATCHER_ABS_MISSING_WARNED = True
    return 0.5


def parse_game_season(game: dict[str, Any]) -> int:
    for value in (game.get("season"), game.get("gameDate"), game.get("date"), game.get("gameTime")):
        text = str(value or "")
        if len(text) >= 4 and text[:4].isdigit():
            return int(text[:4])
    return datetime.now().year


def total_runs_line_for_game(game: dict[str, Any]) -> float:
    total = safe_float(game.get("totalRunsLine"), safe_float(game.get("total_runs_line")))
    return round(total, 2) if total is not None else 8.5


def weather_boost_for_game(game: dict[str, Any]) -> float:
    temp = safe_float(game.get("tempF"), safe_float((game.get("weather") or {}).get("temperatureF"), 72.0)) or 72.0
    wind = safe_float(game.get("windMph"), safe_float((game.get("weather") or {}).get("windMph"), 8.0)) or 8.0
    park_factor = safe_float(game.get("parkFactor"), 100.0) or 100.0
    boost = 0.5
    boost += clamp((temp - 70.0) / 40.0, -0.18, 0.18)
    boost += clamp(wind / 40.0, -0.12, 0.18)
    boost += clamp((park_factor - 100.0) / 120.0, -0.08, 0.12)
    return round(clamp(boost, 0.0, 1.0), 4)


def lineup_power_score(game: dict[str, Any], team_key: str, team_abbr: str, pitcher_hand: str | None, indexes: dict[str, Any]) -> float:
    lineup = projected_lineup(game, team_key, team_abbr, pitcher_hand, indexes)
    if not lineup:
        return 0.5
    barrel_values = [safe_float(player.get("barrel"), 7.0) or 7.0 for player in lineup[:9]]
    avg_barrel = sum(barrel_values) / max(len(barrel_values), 1)
    return round(clamp(avg_barrel / 20.0, 0.0, 1.0), 4)


def lineup_players_for_team(
    game: dict[str, Any],
    team_key: str,
    team_abbr: str,
    pitcher_hand: str | None,
    indexes: dict[str, Any],
) -> list[dict[str, Any]]:
    return projected_lineup(game, team_key, team_abbr, pitcher_hand, indexes) or []


def pitcher_flyball_rate_score(pitcher: dict[str, Any] | None) -> float:
    pitcher = pitcher or {}
    gb_pct = safe_float(pitcher.get("gbPct"), safe_float(pitcher.get("gb_pct")))
    fb_rate = safe_float(pitcher.get("flyball_rate"), safe_float(pitcher.get("fbPct"), safe_float(pitcher.get("fb_pct"))))
    if fb_rate is None and gb_pct is not None:
        gb_value = gb_pct / 100.0 if gb_pct > 1.0 else gb_pct
        fb_rate = 1.0 - gb_value
    if fb_rate is None:
        barrel_allowed = pitcher_allowed_value(pitcher, "barrel_allowed", ("barrel",), 8.0) or 8.0
        fb_rate = 0.32 + ((barrel_allowed - 7.0) / 100.0)
    if fb_rate > 1.0:
        fb_rate = fb_rate / 100.0
    return round(clamp(fb_rate, 0.0, 1.0), 4)


def pitcher_kpct_score(pitcher: dict[str, Any] | None) -> float:
    kpct = safe_float((pitcher or {}).get("kPct"), safe_float((pitcher or {}).get("kpct"), 22.0)) or 22.0
    if kpct > 1.0:
        kpct = kpct / 100.0
    return round(clamp(kpct, 0.0, 1.0), 4)


def lineup_team_kpct(
    game: dict[str, Any],
    team_key: str,
    team_abbr: str,
    pitcher_hand: str | None,
    indexes: dict[str, Any],
) -> float:
    lineup = lineup_players_for_team(game, team_key, team_abbr, pitcher_hand, indexes)
    if not lineup:
        return 0.22
    values = []
    for player in lineup[:9]:
        kpct = safe_float(player.get("kPct"), safe_float(player.get("kpct")))
        if kpct is None:
            whiff = safe_float(player.get("whiffRate"), safe_float(player.get("whiff_percent")))
            if whiff is not None:
                kpct = whiff / 100.0 if whiff > 1.0 else whiff
        elif kpct > 1.0:
            kpct = kpct / 100.0
        if kpct is not None:
            values.append(clamp(kpct, 0.0, 1.0))
    return round(sum(values) / len(values), 4) if values else 0.22


def lineup_team_hr_per_pa(
    game: dict[str, Any],
    team_key: str,
    team_abbr: str,
    pitcher_hand: str | None,
    indexes: dict[str, Any],
) -> float:
    lineup = lineup_players_for_team(game, team_key, team_abbr, pitcher_hand, indexes)
    if not lineup:
        return 0.03
    values = []
    for player in lineup[:9]:
        hr_pa = safe_float(player.get("hrPA"), safe_float(player.get("hr_per_pa")))
        if hr_pa is None:
            hr = safe_float(player.get("hr"), 0.0) or 0.0
            pa = safe_float(player.get("pa"), safe_float(player.get("PA"), 0.0)) or 0.0
            if pa > 0:
                hr_pa = hr / pa
        if hr_pa is not None:
            values.append(clamp(hr_pa, 0.0, 0.20))
    return round(sum(values) / len(values), 4) if values else 0.03


def team_pitching_hr_allowed_per_pa(team_abbr: str, indexes: dict[str, Any]) -> float:
    team = (indexes.get("teams") or {}).get(team_abbr) or {}
    hr9 = safe_float(team.get("hr9"), safe_float(team.get("HR/9"), 1.1))
    if hr9 is None:
        hr9 = safe_float(team.get("hr_per_9"), 1.1) or 1.1
    return round(clamp((hr9 / 27.0), 0.0, 0.20), 4)


def pitcher_recent_hr9_score(pitcher: dict[str, Any] | None) -> float:
    recent_hr9 = safe_float((pitcher or {}).get("recent3_hr9"), safe_float((pitcher or {}).get("recent_hr9")))
    if recent_hr9 is None:
        recent_hr9 = safe_float((pitcher or {}).get("hr9"), 1.1) or 1.1
    return round(clamp(recent_hr9 / 3.0, 0.0, 1.0), 4)


def lineup_power_rolling_score(
    game: dict[str, Any],
    team_key: str,
    team_abbr: str,
    pitcher_hand: str | None,
    indexes: dict[str, Any],
) -> float:
    lineup = lineup_players_for_team(game, team_key, team_abbr, pitcher_hand, indexes)
    if not lineup:
        return 0.5
    values = []
    for player in lineup[:9]:
        hr_pa = safe_float(player.get("hrPA"), safe_float(player.get("hr_per_pa")))
        ops7 = safe_float(player.get("ops7"), safe_float(player.get("recentOps7")))
        ops15 = safe_float(player.get("ops15"), safe_float(player.get("recentOps15")))
        power = 0.0
        if hr_pa is not None:
            power += clamp(hr_pa / 0.08, 0.0, 1.0) * 0.65
        if ops7 is not None:
            power += clamp((ops7 - 0.600) / 0.450, 0.0, 1.0) * 0.2
        if ops15 is not None:
            power += clamp((ops15 - 0.620) / 0.420, 0.0, 1.0) * 0.15
        values.append(power)
    return round(clamp(sum(values) / max(len(values), 1), 0.0, 1.0), 4)


def extract_umpire_hr_rate(game: dict[str, Any], umpire_rating: float) -> float:
    context = game.get("umpire_context") or {}
    rate = safe_float(context.get("hr_rate"), safe_float(context.get("hr_per_game")))
    if rate is None:
        rate = 0.022 + ((umpire_rating - 0.5) * 0.018)
    if rate > 1.0:
        rate = rate / 100.0
    return round(clamp(rate / 0.06, 0.0, 1.0), 4)


def catcher_hr_suppression_score(game: dict[str, Any], season: int) -> float:
    catcher_abs_score = extract_catcher_abs_score(game, season)
    catcher_context = game.get("catcher_context") or {}
    framing_values = []
    for side in ("away", "home"):
        team_key = normalize_team(game.get(side))
        ctx = catcher_context.get(team_key) or catcher_context.get(side) or {}
        framing = safe_float(ctx.get("framing_rate"), safe_float(ctx.get("framing_runs")))
        if framing is not None:
            if framing > 1.0:
                framing = clamp((framing + 10.0) / 20.0, 0.0, 1.0)
            framing_values.append(clamp(framing, 0.0, 1.0))
    framing_score = (sum(framing_values) / len(framing_values)) if framing_values else 0.5
    suppression = 0.55 + ((catcher_abs_score - 0.5) * 0.25) + ((framing_score - 0.5) * 0.20)
    return round(clamp(suppression, 0.0, 1.0), 4)


def normalized_temperature(game: dict[str, Any]) -> float:
    temp = safe_float(game.get("tempF"), safe_float((game.get("weather") or {}).get("temperatureF"), 72.0)) or 72.0
    return round(clamp((temp - 35.0) / 65.0, 0.0, 1.0), 4)


def humidity_score(game: dict[str, Any]) -> float:
    humidity = safe_float(game.get("humidity"), safe_float((game.get("weather") or {}).get("humidity"), 0.5))
    if humidity is None:
        humidity = 0.5
    if humidity > 1.0:
        humidity = humidity / 100.0
    return round(clamp(humidity, 0.0, 1.0), 4)


def precipitation_score(game: dict[str, Any]) -> float:
    precipitation = safe_float(game.get("precipitation"), safe_float((game.get("weather") or {}).get("precipitation"), safe_float((game.get("weather") or {}).get("precipitation_probability"), 0.0)))
    if precipitation is None:
        precipitation = 0.0
    if precipitation > 1.0:
        precipitation = precipitation / 100.0
    return round(clamp(precipitation, 0.0, 1.0), 4)


def wind_speed_out_score(game: dict[str, Any]) -> float:
    weather = game.get("weather") or {}
    wind = safe_float(game.get("windMph"), safe_float(weather.get("windMph"), safe_float(weather.get("wind_speed_10m"), 8.0))) or 8.0
    summary = str(weather.get("summary") or game.get("weatherSummary") or "").lower()
    if "wind in" in summary:
        outward = 0.0
    elif "wind out" in summary:
        outward = wind
    else:
        outward = wind * 0.55
    return round(clamp(outward / 25.0, 0.0, 1.0), 4)


def is_night_game_score(game: dict[str, Any]) -> float:
    time_text = str(game.get("gameTime") or "").strip()
    if not time_text:
        return 0.0
    try:
        hour = datetime.fromisoformat(time_text.replace("Z", "+00:00")).hour
        return 1.0 if hour >= 22 or hour <= 4 else 0.0
    except Exception:
        lowered = time_text.lower()
        return 1.0 if "pm" in lowered else 0.0


def is_dome_score(game: dict[str, Any]) -> float:
    if game.get("roof") is not None:
        return 1.0 if bool(game.get("roof")) else 0.0
    venue = str(game.get("venue") or "")
    metadata = VENUE_METADATA.get(venue) or {}
    return 1.0 if bool(metadata.get("roof")) else 0.0


def is_playoff_score(game: dict[str, Any]) -> float:
    game_type = str(game.get("gameType") or game.get("game_type") or "").upper()
    if game_type in {"F", "D", "L", "W"}:
        return 1.0
    label = str(game.get("seriesDescription") or game.get("series_description") or "").lower()
    return 1.0 if "wild card" in label or "division series" in label or "championship" in label or "world series" in label else 0.0


def pitcher_hr_per_pa(pitcher: dict[str, Any] | None) -> float:
    pitcher = pitcher or {}
    hr_per_pa_allowed = pitcher_allowed_value(pitcher, "hr_per_pa_allowed")
    if hr_per_pa_allowed is None:
        hr9 = safe_float(pitcher.get("hr9"), 1.10) or 1.10
        hr_per_pa_allowed = hr9 / 27.0
    return round(clamp((hr_per_pa_allowed or 0.0) / 0.08, 0.0, 1.0), 4)


def pitcher_allowed_feature_value(pitcher: dict[str, Any] | None, key: str) -> float:
    if key == "barrel_allowed":
        value = pitcher_allowed_value(pitcher, key, ("barrel",), 8.0) or 8.0
        return round(clamp(value / 20.0, 0.0, 1.0), 4)
    if key == "hard_hit_allowed":
        value = pitcher_allowed_value(pitcher, key, ("hardhit_allowed", "hardHit"), 39.0) or 39.0
        return round(clamp(value / 60.0, 0.0, 1.0), 4)
    if key == "avg_ev_allowed":
        value = pitcher_allowed_value(pitcher, key, ("avgEV",), 89.0) or 89.0
        return round(clamp((value - 80.0) / 20.0, 0.0, 1.0), 4)
    if key == "whiff_rate_allowed":
        value = pitcher_allowed_value(pitcher, key, ("whiff_rate", "whiff_pct"), 24.0) or 24.0
        return round(clamp(value / 45.0, 0.0, 1.0), 4)
    return 0.5


def pitcher_contact_quality_score(pitcher: dict[str, Any] | None) -> float:
    barrel_allowed = pitcher_allowed_value(pitcher, "barrel_allowed", ("barrel",), 8.0) or 8.0
    hard_hit_allowed = pitcher_allowed_value(pitcher, "hard_hit_allowed", ("hardhit_allowed", "hardHit"), 39.0) or 39.0
    avg_ev_allowed = pitcher_allowed_value(pitcher, "avg_ev_allowed", ("avgEV",), 89.0) or 89.0
    score = 0.0
    score += -0.45 * z_score(barrel_allowed, 8.0, 2.5)
    score += -0.35 * z_score(hard_hit_allowed, 39.0, 6.0)
    score += -0.20 * z_score(avg_ev_allowed, 89.0, 2.5)
    return round(score, 6)


def lineup_pitch_matchup_score(
    game: dict[str, Any],
    team_key: str,
    team_abbr: str,
    opposing_pitcher: dict[str, Any] | None,
    indexes: dict[str, Any],
    stat: str = "xwoba",
) -> float:
    lineup = projected_lineup(game, team_key, team_abbr, str((opposing_pitcher or {}).get("hand") or "").upper(), indexes)
    if not lineup:
        return 0.5
    primary_pitch = infer_primary_pitch_type(opposing_pitcher)
    values = []
    for player in lineup[:6]:
        value = batter_pitch_split_stat(player, primary_pitch, stat)
        if value is None and stat == "xwoba":
            value = batter_pitch_split_stat(player, primary_pitch, "avg")
        if value is not None:
            values.append(value)
    if not values:
        return 0.5
    avg_value = sum(values) / len(values)
    if stat == "avg":
        return round(clamp((avg_value - 0.180) / 0.170, 0.0, 1.0), 4)
    return round(clamp((avg_value - 0.250) / 0.140, 0.0, 1.0), 4)


def bullpen_fatigue_from_game(game: dict[str, Any], team: str) -> float:
    ctx = (game.get("bullpen_context") or {}).get(team) or {}
    fatigue = safe_float(ctx.get("fatigue_score"))
    if fatigue is None:
        return 0.5
    if fatigue > 1.0:
        fatigue = fatigue / 100.0
    return round(clamp(fatigue, 0.0, 1.0), 4)


def lineup_handedness_payload(game: dict[str, Any], team: str) -> dict[str, Any]:
    return ((game.get("lineup_handedness") or {}).get(team) or {})


def probable_pitcher_payload(game: dict[str, Any], team: str) -> dict[str, Any]:
    return ((game.get("probable_pitchers") or {}).get(team) or {})


def bullpen_quality_payload(game: dict[str, Any], team: str) -> dict[str, Any]:
    return ((game.get("bullpen_quality") or {}).get(team) or {})


def injury_context_payload(game: dict[str, Any], team: str) -> dict[str, Any]:
    return ((game.get("injury_context") or {}).get(team) or {})


def dominant_lineup_hand(lhb_count: float, rhb_count: float) -> str:
    if lhb_count > rhb_count:
        return "L"
    if rhb_count > lhb_count:
        return "R"
    return "B"


def pitcher_hr9_vs_hand_feature(game: dict[str, Any], team: str, pitcher: dict[str, Any] | None, opponent_lhb: float, opponent_rhb: float) -> tuple[float, float]:
    probable = probable_pitcher_payload(game, team)
    dominant = dominant_lineup_hand(opponent_lhb, opponent_rhb)
    if dominant == "L":
        hr9 = safe_float(probable.get("hr9_vs_lhb"), safe_float((pitcher or {}).get("hr9_vs_lhb"), safe_float((pitcher or {}).get("hr9"), 1.1)))
        bf = safe_float(probable.get("hr9_vs_lhb_bf"), safe_float((pitcher or {}).get("hr9_vs_lhb_bf"), 120.0))
    elif dominant == "R":
        hr9 = safe_float(probable.get("hr9_vs_rhb"), safe_float((pitcher or {}).get("hr9_vs_rhb"), safe_float((pitcher or {}).get("hr9"), 1.1)))
        bf = safe_float(probable.get("hr9_vs_rhb_bf"), safe_float((pitcher or {}).get("hr9_vs_rhb_bf"), 120.0))
    else:
        left_hr9 = safe_float(probable.get("hr9_vs_lhb"), safe_float((pitcher or {}).get("hr9_vs_lhb"), safe_float((pitcher or {}).get("hr9"), 1.1))) or 1.1
        right_hr9 = safe_float(probable.get("hr9_vs_rhb"), safe_float((pitcher or {}).get("hr9_vs_rhb"), safe_float((pitcher or {}).get("hr9"), 1.1))) or 1.1
        hr9 = (left_hr9 + right_hr9) / 2.0
        bf = (
            (safe_float(probable.get("hr9_vs_lhb_bf"), safe_float((pitcher or {}).get("hr9_vs_lhb_bf"), 120.0)) or 120.0)
            + (safe_float(probable.get("hr9_vs_rhb_bf"), safe_float((pitcher or {}).get("hr9_vs_rhb_bf"), 120.0)) or 120.0)
        ) / 2.0
    return round(hr9 or 1.1, 4), round(bf or 120.0, 1)


def extract_no_hr_features(game: dict[str, Any], indexes: dict[str, Any], home_win_prob: float | None = None) -> dict[str, float]:
    away = normalize_team(game.get("away"))
    home = normalize_team(game.get("home"))
    away_pitcher = get_pitcher(game.get("awaySP"), indexes)
    home_pitcher = get_pitcher(game.get("homeSP"), indexes)
    away_hand = str(away_pitcher.get("hand") or "").upper()
    home_hand = str(home_pitcher.get("hand") or "").upper()
    season = parse_game_season(game)
    catcher_abs_score = extract_catcher_abs_score(game, season)
    umpire_rating = extract_umpire_rating(game) if season < 2026 else 0.5
    umpire_hr_rate = extract_umpire_hr_rate(game, umpire_rating)
    catcher_hr_suppression = catcher_hr_suppression_score(game, season)
    away_pitch_matchup = lineup_pitch_matchup_score(game, "away", away, home_pitcher, indexes, stat="xwoba")
    home_pitch_matchup = lineup_pitch_matchup_score(game, "home", home, away_pitcher, indexes, stat="xwoba")
    away_pitch_type_avg = lineup_pitch_matchup_score(game, "away", away, home_pitcher, indexes, stat="avg")
    home_pitch_type_avg = lineup_pitch_matchup_score(game, "home", home, away_pitcher, indexes, stat="avg")
    away_team_kpct = lineup_team_kpct(game, "away", away, home_hand, indexes)
    home_team_kpct = lineup_team_kpct(game, "home", home, away_hand, indexes)
    away_team_hr_pa = lineup_team_hr_per_pa(game, "away", away, home_hand, indexes)
    home_team_hr_pa = lineup_team_hr_per_pa(game, "home", home, away_hand, indexes)
    away_lineup_power_rolling = lineup_power_rolling_score(game, "away", away, home_hand, indexes)
    home_lineup_power_rolling = lineup_power_rolling_score(game, "home", home, away_hand, indexes)
    away_handed = lineup_handedness_payload(game, away)
    home_handed = lineup_handedness_payload(game, home)
    away_probable = probable_pitcher_payload(game, away)
    home_probable = probable_pitcher_payload(game, home)
    away_bullpen = bullpen_quality_payload(game, away)
    home_bullpen = bullpen_quality_payload(game, home)
    away_injury = injury_context_payload(game, away)
    home_injury = injury_context_payload(game, home)
    away_pitcher_hr9_vs_hand, away_pitcher_hr9_vs_hand_bf = pitcher_hr9_vs_hand_feature(
        game, away, away_pitcher, safe_float(home_handed.get("lhb_count"), 3.0) or 3.0, safe_float(home_handed.get("rhb_count"), 6.0) or 6.0
    )
    home_pitcher_hr9_vs_hand, home_pitcher_hr9_vs_hand_bf = pitcher_hr9_vs_hand_feature(
        game, home, home_pitcher, safe_float(away_handed.get("lhb_count"), 3.0) or 3.0, safe_float(away_handed.get("rhb_count"), 6.0) or 6.0
    )
    temperature_f = normalized_temperature(game)
    humidity = humidity_score(game)
    precipitation = precipitation_score(game)
    wind_out = wind_speed_out_score(game)
    is_dome = is_dome_score(game)

    return build_no_hr_feature_vector(
        away_pitcher_hr_per_pa=pitcher_hr_per_pa(away_pitcher),
        home_pitcher_hr_per_pa=pitcher_hr_per_pa(home_pitcher),
        away_pitcher_barrel_allowed=pitcher_allowed_feature_value(away_pitcher, "barrel_allowed"),
        home_pitcher_barrel_allowed=pitcher_allowed_feature_value(home_pitcher, "barrel_allowed"),
        away_pitcher_hard_hit_allowed=pitcher_allowed_feature_value(away_pitcher, "hard_hit_allowed"),
        home_pitcher_hard_hit_allowed=pitcher_allowed_feature_value(home_pitcher, "hard_hit_allowed"),
        away_pitcher_avg_ev_allowed=pitcher_allowed_feature_value(away_pitcher, "avg_ev_allowed"),
        home_pitcher_avg_ev_allowed=pitcher_allowed_feature_value(home_pitcher, "avg_ev_allowed"),
        away_pitcher_whiff_rate_allowed=pitcher_allowed_feature_value(away_pitcher, "whiff_rate_allowed"),
        home_pitcher_whiff_rate_allowed=pitcher_allowed_feature_value(home_pitcher, "whiff_rate_allowed"),
        away_lineup_power=lineup_power_score(game, "away", away, home_hand, indexes),
        home_lineup_power=lineup_power_score(game, "home", home, away_hand, indexes),
        away_pitch_type_avg=away_pitch_type_avg,
        home_pitch_type_avg=home_pitch_type_avg,
        away_pitch_type_xwoba=away_pitch_matchup,
        home_pitch_type_xwoba=home_pitch_matchup,
        away_pitch_matchup=away_pitch_matchup,
        home_pitch_matchup=home_pitch_matchup,
        away_pitcher_flyball_rate=pitcher_flyball_rate_score(away_pitcher),
        home_pitcher_flyball_rate=pitcher_flyball_rate_score(home_pitcher),
        away_pitcher_kpct=pitcher_kpct_score(away_pitcher),
        home_pitcher_kpct=pitcher_kpct_score(home_pitcher),
        away_team_kpct=away_team_kpct,
        home_team_kpct=home_team_kpct,
        away_team_hr_per_pa=clamp(away_team_hr_pa / 0.08, 0.0, 1.0),
        home_team_hr_per_pa=clamp(home_team_hr_pa / 0.08, 0.0, 1.0),
        away_team_hr_allowed_per_pa=clamp(team_pitching_hr_allowed_per_pa(away, indexes) / 0.08, 0.0, 1.0),
        home_team_hr_allowed_per_pa=clamp(team_pitching_hr_allowed_per_pa(home, indexes) / 0.08, 0.0, 1.0),
        away_pitcher_recent_hr9=pitcher_recent_hr9_score(away_pitcher),
        home_pitcher_recent_hr9=pitcher_recent_hr9_score(home_pitcher),
        away_team_lhb_count=safe_float(away_handed.get("lhb_count"), 3.0) or 3.0,
        home_team_lhb_count=safe_float(home_handed.get("lhb_count"), 3.0) or 3.0,
        away_team_rhb_count=safe_float(away_handed.get("rhb_count"), 6.0) or 6.0,
        home_team_rhb_count=safe_float(home_handed.get("rhb_count"), 6.0) or 6.0,
        away_batter_ops_vs_hand=safe_float(away_handed.get("ops_vs_hand"), 0.720) or 0.720,
        home_batter_ops_vs_hand=safe_float(home_handed.get("ops_vs_hand"), 0.720) or 0.720,
        away_batter_ops_vs_hand_pa=safe_float(away_handed.get("ops_vs_hand_pa"), 120.0) or 120.0,
        home_batter_ops_vs_hand_pa=safe_float(home_handed.get("ops_vs_hand_pa"), 120.0) or 120.0,
        away_pitcher_hr9_vs_hand=away_pitcher_hr9_vs_hand,
        home_pitcher_hr9_vs_hand=home_pitcher_hr9_vs_hand,
        away_pitcher_hr9_vs_hand_bf=away_pitcher_hr9_vs_hand_bf,
        home_pitcher_hr9_vs_hand_bf=home_pitcher_hr9_vs_hand_bf,
        away_starter_days_rest=safe_float(away_probable.get("days_rest"), safe_float((away_pitcher or {}).get("days_rest"), 4.0)) or 4.0,
        home_starter_days_rest=safe_float(home_probable.get("days_rest"), safe_float((home_pitcher or {}).get("days_rest"), 4.0)) or 4.0,
        away_starter_last_pitch_count=safe_float(away_probable.get("last_pitch_count"), safe_float((away_pitcher or {}).get("last_pitch_count"), 85.0)) or 85.0,
        home_starter_last_pitch_count=safe_float(home_probable.get("last_pitch_count"), safe_float((home_pitcher or {}).get("last_pitch_count"), 85.0)) or 85.0,
        away_starter_innings_last_30d=safe_float(away_probable.get("innings_last_30d"), safe_float((away_pitcher or {}).get("innings_last_30d"), 18.0)) or 18.0,
        home_starter_innings_last_30d=safe_float(home_probable.get("innings_last_30d"), safe_float((home_pitcher or {}).get("innings_last_30d"), 18.0)) or 18.0,
        away_bullpen_era=safe_float(away_bullpen.get("era"), 4.2) or 4.2,
        home_bullpen_era=safe_float(home_bullpen.get("era"), 4.2) or 4.2,
        away_bullpen_fip=safe_float(away_bullpen.get("fip"), 4.15) or 4.15,
        home_bullpen_fip=safe_float(home_bullpen.get("fip"), 4.15) or 4.15,
        away_bullpen_k9=safe_float(away_bullpen.get("k9"), 8.7) or 8.7,
        home_bullpen_k9=safe_float(home_bullpen.get("k9"), 8.7) or 8.7,
        away_bullpen_hr9=safe_float(away_bullpen.get("hr9"), 1.1) or 1.1,
        home_bullpen_hr9=safe_float(home_bullpen.get("hr9"), 1.1) or 1.1,
        away_bullpen_whip=safe_float(away_bullpen.get("whip"), 1.3) or 1.3,
        home_bullpen_whip=safe_float(home_bullpen.get("whip"), 1.3) or 1.3,
        away_bullpen_barrel_allowed=safe_float(away_bullpen.get("barrel_allowed"), 8.0) or 8.0,
        home_bullpen_barrel_allowed=safe_float(home_bullpen.get("barrel_allowed"), 8.0) or 8.0,
        away_missing_top_power_bat_1=safe_float(away_injury.get("missing_top_power_bat_1"), 0.0) or 0.0,
        home_missing_top_power_bat_1=safe_float(home_injury.get("missing_top_power_bat_1"), 0.0) or 0.0,
        away_missing_top_power_bat_count=safe_float(away_injury.get("missing_top_power_bat_count"), 0.0) or 0.0,
        home_missing_top_power_bat_count=safe_float(home_injury.get("missing_top_power_bat_count"), 0.0) or 0.0,
        away_missing_primary_starter_flag=safe_float(away_injury.get("missing_primary_starter_flag"), 0.0) or 0.0,
        home_missing_primary_starter_flag=safe_float(home_injury.get("missing_primary_starter_flag"), 0.0) or 0.0,
        away_lineup_power_rolling=away_lineup_power_rolling,
        home_lineup_power_rolling=home_lineup_power_rolling,
        umpire_hr_rate=umpire_hr_rate,
        catcher_hr_suppression=catcher_hr_suppression,
        wind_speed_out=wind_out,
        temperature_f=temperature_f,
        humidity=humidity,
        precipitation=precipitation,
        game_temperature=temperature_f,
        park_factor_hand=(safe_float(game.get("parkFactor"), 100.0) or 100.0) / 140.0,
        weather_boost=weather_boost_for_game(game),
        bullpen_fatigue_away=bullpen_fatigue_from_game(game, away),
        bullpen_fatigue_home=bullpen_fatigue_from_game(game, home),
        total_runs_line=(safe_float(total_runs_line_for_game(game), 6.0) or 6.0) / 12.0,
        home_win_prob=safe_float(home_win_prob, 0.5) or 0.5,
        is_night_game=is_night_game_score(game),
        is_dome=is_dome,
        is_playoff=is_playoff_score(game),
        umpire_rating=umpire_rating,
        catcher_abs_score=catcher_abs_score,
        is_abs=1.0 if season >= 2026 else 0.0,
    )


def _load_pkl(path: Path) -> Any:
    """Load a pkl file using joblib (preferred) then pickle as fallback."""
    if _joblib is not None:
        try:
            return _joblib.load(str(path))
        except Exception:
            pass
    with path.open("rb") as fh:
        return pickle.load(fh)


def load_no_hr_model(path: Path | None = None) -> dict[str, Any] | None:
    resolved_path = resolve_artifact_path(path or NO_HR_MODEL_PATH, "DS_NO_HR_MODEL_PATH")
    if not resolved_path.exists():
        return None
    try:
        artifact = _load_pkl(resolved_path)
        if isinstance(artifact, dict) and artifact.get("model") is not None:
            return artifact
    except Exception:
        return None
    return None


def predict_no_hr_probability(
    game: dict[str, Any],
    indexes: dict[str, Any],
    home_win_prob: float | None = None,
    artifact: dict[str, Any] | None = None,
) -> tuple[float, dict[str, Any]]:
    features = extract_no_hr_features(game, indexes, home_win_prob=home_win_prob)
    feature_names = (artifact or {}).get("feature_names") or NO_HR_FEATURE_COLUMNS
    ordered = coerce_feature_row(features, feature_names, NO_HR_NEUTRAL_DEFAULTS)

    probability = None
    if artifact:
        try:
            if pd is not None:
                vector = feature_frame_from_rows([ordered], feature_names, NO_HR_NEUTRAL_DEFAULTS)
            else:
                vector = [[ordered[name] for name in feature_names]]
            raw_prob = float(artifact["model"].predict_proba(vector)[0][1])
            calibrator = artifact.get("calibrator")
            if calibrator is not None:
                probability = float(calibrator.predict([raw_prob])[0])
            else:
                probability = raw_prob
        except Exception:
            probability = None

    if probability is None:
        probability = 0.30

    return round(clamp(probability, 0.0, 1.0), 4), ordered


def load_data(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    start = raw.find("=")
    end = raw.rfind("};")
    if start == -1 or end == -1:
        raise ValueError(f"Could not parse JSON payload from {path}")
    return json.loads(raw[start + 1 : end + 1].strip())


def build_indexes(data: dict[str, Any]) -> dict[str, Any]:
    players = data.get("players") or []
    pitchers = data.get("pitchers") or []
    teams = data.get("teams") or {}

    players_by_team: dict[str, list[dict[str, Any]]] = defaultdict(list)
    players_by_name: dict[str, dict[str, Any]] = {}
    players_by_id: dict[str, dict[str, Any]] = {}

    for player in players:
        team = normalize_team(player.get("team"))
        if team:
            players_by_team[team].append(player)

        name = str(player.get("name") or "").strip().lower()
        if name:
            players_by_name[name] = player

        for key in ("mlbId", "savantId"):
            value = player.get(key)
            if value is not None:
                players_by_id[str(value)] = player

    pitchers_by_name: dict[str, dict[str, Any]] = {}
    for pitcher in pitchers:
        name = str(pitcher.get("name") or "").strip().lower()
        if name:
            pitchers_by_name[name] = pitcher
            # Also index accent-stripped variant so "eury pérez" → "eury perez"
            import unicodedata as _ud
            stripped = _ud.normalize("NFD", name)
            stripped = "".join(c for c in stripped if _ud.category(c) != "Mn")
            if stripped != name:
                pitchers_by_name[stripped] = pitcher

    return {
        "players_by_team": players_by_team,
        "players_by_name": players_by_name,
        "players_by_id": players_by_id,
        "pitchers_by_name": pitchers_by_name,
        "teams": teams,
    }


def find_player(entry: dict[str, Any], indexes: dict[str, Any]) -> dict[str, Any] | None:
    player_id = entry.get("id")
    if player_id is not None:
        found = indexes["players_by_id"].get(str(player_id))
        if found:
            return found

    name = str(entry.get("name") or "").strip().lower()
    if name:
        return indexes["players_by_name"].get(name)

    return None


def parse_iso_date(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        if "T" in text:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def pitch_count(value: Any) -> int:
    return int(round(safe_float(value, 0.0) or 0.0))


def innings_to_outs(value: Any) -> int:
    text = str(value or "").strip()
    if not text:
        return 0
    if "." not in text:
        whole = int(safe_float(text, 0.0) or 0.0)
        return whole * 3
    whole_text, fraction_text = text.split(".", 1)
    whole = int(safe_float(whole_text, 0.0) or 0.0)
    fraction = int(safe_float(fraction_text, 0.0) or 0.0)
    return (whole * 3) + min(fraction, 2)


def lookup_team_id(team_abbr: str, season: int | None = None) -> int | None:
    team = normalize_team(team_abbr)
    if not team:
        return None
    cache_key = f"{team}:{season or datetime.now().year}"
    if cache_key in TEAM_ID_CACHE:
        return TEAM_ID_CACHE[cache_key]
    if statsapi is None:
        TEAM_ID_CACHE[cache_key] = None
        return None

    try:
        matches = statsapi.lookup_team(team, season=season)
    except Exception as exc:
        logger.debug("Team lookup failed for %s: %s", team, exc)
        TEAM_ID_CACHE[cache_key] = None
        return None

    for match in matches or []:
        candidates = (
            normalize_team(match.get("teamCode")),
            normalize_team(match.get("fileCode")),
            normalize_team(match.get("name")),
            normalize_team(match.get("teamName")),
            normalize_team(match.get("shortName")),
        )
        if team in candidates:
            TEAM_ID_CACHE[cache_key] = int(match.get("id"))
            return TEAM_ID_CACHE[cache_key]

    if matches:
        TEAM_ID_CACHE[cache_key] = int(matches[0].get("id"))
        return TEAM_ID_CACHE[cache_key]

    TEAM_ID_CACHE[cache_key] = None
    return None


def bullpen_usage_label(pitches_last_3: int, appearances_last_3: int, rest_days: int) -> str:
    stress_score = pitches_last_3 + (appearances_last_3 * 10) - (rest_days * 14)
    if stress_score >= 85:
        return "High"
    if stress_score >= 45:
        return "Medium"
    return "Low"


def fallback_bullpen_context(team_abbr: str, team_info: dict[str, Any]) -> dict[str, Any]:
    weekly_ip = safe_float(team_info.get("bullpenIP7"), 24.0) or 24.0
    rest_days = int(safe_float(team_info.get("bullpenRest"), 1.0) or 1)
    estimated_outs = int(round((weekly_ip / 7.0) * 3.0 * 3.0))
    estimated_pitches = int(round((estimated_outs / 3.0) * 15.8))
    estimated_appearances = max(1, int(round(estimated_outs / 4.0)))
    usage_last_3 = team_info.get("bullpenUsageLast3") or bullpen_usage_label(
        estimated_pitches,
        estimated_appearances,
        rest_days,
    )
    fatigue = clamp(((estimated_pitches - 45.0) / 55.0) + (estimated_appearances * 0.08) - (rest_days * 0.18), 0.0, 1.0)
    return {
        "team": team_abbr,
        "rolling_pitch_count_3d": estimated_pitches,
        "rolling_appearances_3d": estimated_appearances,
        "rolling_outs_3d": estimated_outs,
        "rest_days": rest_days,
        "usage_last_3": usage_last_3,
        "fatigue_score": round(fatigue, 3),
        "last_used_date": None,
        "source": "team_fallback",
        "confidence": "medium",
    }


def fetch_bullpen_context(
    team_abbr: str,
    game_date: str,
    team_info: dict[str, Any],
) -> dict[str, Any]:
    team = normalize_team(team_abbr)
    cache_key = (team, game_date)
    if cache_key in BULLPEN_CONTEXT_CACHE:
        return BULLPEN_CONTEXT_CACHE[cache_key]

    fallback = fallback_bullpen_context(team, team_info)
    if statsapi is None:
        BULLPEN_CONTEXT_CACHE[cache_key] = fallback
        return fallback

    game_day = parse_iso_date(game_date)
    if game_day is None:
        BULLPEN_CONTEXT_CACHE[cache_key] = fallback
        return fallback

    team_id = lookup_team_id(team, season=game_day.year)
    if team_id is None:
        BULLPEN_CONTEXT_CACHE[cache_key] = fallback
        return fallback

    start_day = (game_day - timedelta(days=3)).strftime("%Y-%m-%d")
    end_day = (game_day - timedelta(days=1)).strftime("%Y-%m-%d")

    try:
        recent_games = statsapi.schedule(start_date=start_day, end_date=end_day, team=team_id, sportId=1)
    except Exception as exc:
        logger.debug("Bullpen schedule lookup failed for %s: %s", team, exc)
        BULLPEN_CONTEXT_CACHE[cache_key] = fallback
        return fallback

    pitches_last_3 = 0
    appearances_last_3 = 0
    outs_last_3 = 0
    last_used_date: str | None = None

    for recent_game in sorted(recent_games or [], key=lambda item: str(item.get("game_datetime") or item.get("game_date") or ""), reverse=True):
        game_pk = recent_game.get("game_id")
        if not game_pk:
            continue
        try:
            box = statsapi.boxscore_data(game_pk)
        except Exception as exc:
            logger.debug("Bullpen boxscore fetch failed for %s game %s: %s", team, game_pk, exc)
            continue

        side = "home" if int(recent_game.get("home_id") or 0) == int(team_id) else "away"
        pitchers = box.get(f"{side}Pitchers") or []
        bullpen_arms = pitchers[1:] if len(pitchers) > 1 else []
        if not bullpen_arms:
            continue

        used_today = False
        for arm in bullpen_arms:
            current_pitches = pitch_count(arm.get("p"))
            current_outs = innings_to_outs(arm.get("ip"))
            if current_pitches <= 0 and current_outs <= 0:
                continue
            used_today = True
            pitches_last_3 += current_pitches
            outs_last_3 += current_outs
            appearances_last_3 += 1

        if used_today and last_used_date is None:
            last_used_date = str(recent_game.get("game_date") or recent_game.get("official_date") or "")[:10] or None

    if last_used_date:
        rest_days = max((game_day.date() - datetime.fromisoformat(last_used_date).date()).days - 1, 0)
    else:
        rest_days = 3

    result = {
        "team": team,
        "rolling_pitch_count_3d": pitches_last_3,
        "rolling_appearances_3d": appearances_last_3,
        "rolling_outs_3d": outs_last_3,
        "rest_days": rest_days,
        "usage_last_3": bullpen_usage_label(pitches_last_3, appearances_last_3, rest_days),
        "fatigue_score": round(clamp(((pitches_last_3 - 40.0) / 60.0) + (appearances_last_3 * 0.07) - (rest_days * 0.16), 0.0, 1.0), 3),
        "last_used_date": last_used_date,
        "source": "statsapi",
        "confidence": "high" if appearances_last_3 > 0 else "medium",
    }
    if appearances_last_3 == 0 and pitches_last_3 == 0:
        result = {**fallback, "source": "statsapi_fallback"}

    BULLPEN_CONTEXT_CACHE[cache_key] = result
    return result


def z_score(value: float | None, baseline: float, scale: float) -> float:
    if value is None or scale == 0:
        return 0.0
    return (value - baseline) / scale


def ops_windows(player: dict[str, Any]) -> dict[str, float]:
    season_ops = safe_float(player.get("ops25"), safe_float(player.get("ops"), 0.720)) or 0.720
    ops7 = safe_float(
        player.get("ops7"),
        safe_float(player.get("rollingOPS"), safe_float(player.get("recentOps7"), season_ops)),
    ) or season_ops
    ops15 = safe_float(
        player.get("ops15"),
        safe_float(player.get("rollingOPS15"), (ops7 * 0.65) + (season_ops * 0.35)),
    ) or ((ops7 * 0.65) + (season_ops * 0.35))
    ops30 = safe_float(player.get("ops30"), season_ops) or season_ops
    weighted = (ops7 * 0.50) + (ops15 * 0.30) + (season_ops * 0.20)
    return {
        "ops7": ops7,
        "ops15": ops15,
        "ops30": ops30,
        "season_ops": season_ops,
        "weighted_ops": weighted,
    }


def ops_trend_analysis(player: dict[str, Any]) -> dict[str, Any]:
    windows = ops_windows(player)
    trend_15_to_7 = windows["ops7"] - windows["ops15"]
    trend_30_to_15 = windows["ops15"] - windows["ops30"]
    accelerating = trend_15_to_7 > trend_30_to_15 and trend_15_to_7 > 0
    market_edge = 0.03 if accelerating else 0.0
    percentile = clamp((windows["weighted_ops"] - 0.650) / 0.350, 0.0, 1.0)
    return {
        **windows,
        "trend_15_to_7": round(trend_15_to_7, 4),
        "trend_30_to_15": round(trend_30_to_15, 4),
        "accelerating": accelerating,
        "market_edge": market_edge,
        "ops_percentile": round(percentile, 4),
    }


def platoon_adjusted_ops(player: dict[str, Any], pitcher_hand: str | None) -> dict[str, Any]:
    analysis = ops_trend_analysis(player)
    hand = (pitcher_hand or "").upper()
    split_ops = None
    if hand == "L":
        split_ops = safe_float(player.get("opsVsLHP"), safe_float(player.get("ops_vs_lhp")))
    elif hand == "R":
        split_ops = safe_float(player.get("opsVsRHP"), safe_float(player.get("ops_vs_rhp")))
    if split_ops is None:
        split_ops = analysis["weighted_ops"]

    batter_hand = str(player.get("bats") or "").upper()
    platoon_bonus = 0.0
    if batter_hand == "L" and hand == "R":
        platoon_bonus = 0.12
    elif batter_hand == "R" and hand == "L":
        platoon_bonus = 0.08
    elif batter_hand in {"L", "R"} and hand in {"L", "R"} and batter_hand == hand:
        platoon_bonus = -0.05

    adjusted_ops = split_ops * (1.0 + platoon_bonus)
    normalized = clamp((adjusted_ops - 0.650) / 0.350, 0.0, 1.0)
    return {
        **analysis,
        "split_ops": round(split_ops, 4),
        "adjusted_ops": round(adjusted_ops, 4),
        "platoon_bonus": round(platoon_bonus, 4),
        "ops_score": round(normalized, 4),
    }


def starter_rating(pitcher: dict[str, Any] | None) -> float:
    if not pitcher:
        return 0.0

    xera = safe_float(pitcher.get("xera"), safe_float(pitcher.get("era"), 4.20))
    xfip = safe_float(pitcher.get("xfip"), safe_float(pitcher.get("fip"), xera))
    kbb = safe_float(pitcher.get("kbb"))
    if kbb is None:
        k_pct = safe_float(pitcher.get("kPct"), safe_float(pitcher.get("kpct")))
        bb_pct = safe_float(pitcher.get("bbPct"))
        kbb = (k_pct - bb_pct) if k_pct is not None and bb_pct is not None else 14.0
    barrel_allowed = safe_float(pitcher.get("barrel_allowed"), safe_float(pitcher.get("barrel"), 8.0))
    hardhit_allowed = safe_float(pitcher.get("hardhit_allowed"), safe_float(pitcher.get("hardHit"), 39.0))
    recent3_era = safe_float(pitcher.get("recent3_era"), xera)
    recent3_whip = safe_float(pitcher.get("recent3_whip"), safe_float(pitcher.get("whip"), 1.30))

    score = 0.0
    score += -0.44 * z_score(xera, 4.10, 0.65)
    score += 0.34 * z_score(kbb, 14.0, 5.5)
    score += -0.20 * z_score(xfip, 4.10, 0.60)
    score += -0.12 * z_score(barrel_allowed, 8.0, 2.0)
    score += -0.10 * z_score(hardhit_allowed, 39.0, 5.0)
    score += -0.10 * z_score(recent3_era, 4.10, 0.90)
    score += -0.08 * z_score(recent3_whip, 1.30, 0.14)
    return score


def hitter_split_adjustment(player: dict[str, Any], pitcher_hand: str | None) -> float:
    hand = (pitcher_hand or "").upper()
    split_keys = SPLIT_KEYS.get(hand)
    if split_keys:
        for key in split_keys:
            value = safe_float(player.get(key))
            if value is not None:
                if "ops" in key.lower():
                    return 0.60 * z_score(value, 0.710, 0.055)
                return 0.55 * z_score(value, 0.320, 0.030)

    batter_hand = str(player.get("bats") or "").upper()
    if hand and batter_hand in {"L", "R"} and hand in {"L", "R"}:
        if batter_hand != hand:
            return 0.08
        return -0.03
    return 0.0


def hitter_projection(player: dict[str, Any], pitcher_hand: str | None) -> float:
    ops_meta = platoon_adjusted_ops(player, pitcher_hand)
    ops = safe_float(player.get("ops25"), safe_float(player.get("ops")))
    quality = batter_quality_profile(player, pitcher_hand)
    xwoba = quality["value"]
    woba = safe_float(player.get("woba25"), safe_float(player.get("woba"), xwoba))
    wrc_plus = safe_float(player.get("wrcPlus"))
    hard_hit = safe_float(player.get("hardHit"))
    recent_ops = ops_meta["ops7"]
    recent_hits = safe_float(player.get("recentHits"), 0.0)
    recent_hr = safe_float(player.get("recentHR"), 0.0)
    recent_rbi = safe_float(player.get("recentRBI"), 0.0)

    score = 0.0
    score += 0.46 * z_score(ops_meta["weighted_ops"], 0.710, 0.050)
    score += 0.28 * z_score(xwoba or woba, 0.320, 0.030)
    score += 0.18 * z_score(wrc_plus, 100.0, 20.0)
    score += 0.08 * z_score(hard_hit, 38.0, 8.0)
    score += 0.12 * z_score(recent_ops, 0.710, 0.080)
    score += 0.08 * z_score(ops, 0.710, 0.050)
    score += 0.06 * ((quality["confidence"] or 0.5) - 0.5)
    score += 0.03 * clamp(recent_hits / 3.0, 0.0, 2.0)
    score += 0.04 * clamp(recent_hr, 0.0, 2.0)
    score += 0.02 * clamp(recent_rbi / 3.0, 0.0, 2.0)
    score += ops_meta["market_edge"]
    score += hitter_split_adjustment(player, pitcher_hand)
    return score


def batter_quality_profile(player: dict[str, Any], pitcher_hand: str | None) -> dict[str, Any]:
    ops_meta = platoon_adjusted_ops(player, pitcher_hand)
    raw_xwoba = safe_float(player.get("xwOBA"), safe_float(player.get("xwoba")))
    season_woba = safe_float(player.get("woba25"), safe_float(player.get("woba")))
    cached_estimate = safe_float(player.get("xwOBA_est"))
    pa = safe_float(player.get("pa25"), safe_float(player.get("pa"), 0.0)) or 0.0
    existing_source = str(player.get("xwoba_source") or "").strip()
    existing_confidence = safe_float(player.get("xwoba_confidence"))

    if raw_xwoba is not None:
        source = existing_source or "statcast"
        confidence = existing_confidence if existing_confidence is not None else min(0.98, 0.58 + min(pa, 650.0) / 900.0)
        value = raw_xwoba
        estimated = False
    elif season_woba is not None:
        source = existing_source or "woba_blend"
        confidence = existing_confidence if existing_confidence is not None else min(0.78, 0.46 + min(pa, 650.0) / 1800.0)
        ops_estimate = cached_estimate if cached_estimate is not None else safe_float(player.get("xwOBA_est"), 0.320)
        if ops_estimate is None:
            ops_estimate = clamp(0.238 + (ops_meta["adjusted_ops"] * 0.118), 0.260, 0.460)
        value = round((season_woba * 0.72) + (ops_estimate * 0.28), 4)
        estimated = True
    else:
        source = existing_source or "ops_estimate"
        confidence = existing_confidence if existing_confidence is not None else min(0.62, 0.34 + min(pa, 650.0) / 2600.0)
        value = cached_estimate
        if value is None:
            value = clamp(0.238 + (ops_meta["adjusted_ops"] * 0.118), 0.260, 0.460)
        estimated = True

    confidence = clamp(safe_float(confidence, 0.5) or 0.5, 0.15, 0.99)
    display_label = "Est. xwOBA" if estimated else "xwOBA"
    return {
        "value": clamp(safe_float(value, 0.320) or 0.320, 0.255, 0.460),
        "source": source,
        "confidence": round(confidence, 3),
        "estimated": estimated,
        "label": display_label,
        "sample_pa": int(pa),
    }


def projected_woba(player: dict[str, Any], pitcher_hand: str | None) -> float:
    quality = batter_quality_profile(player, pitcher_hand)
    ops_meta = platoon_adjusted_ops(player, pitcher_hand)
    base = quality["value"]
    ops_delta = ops_meta["adjusted_ops"] - ops_meta["season_ops"]
    confidence_drag = (0.5 - quality["confidence"]) * 0.018 if quality["estimated"] else 0.0
    return clamp(base + (ops_delta * 0.11) + (ops_meta["market_edge"] * 0.18) - confidence_drag, 0.255, 0.460)


def lineup_identity_score(player: dict[str, Any], pitcher_hand: str | None) -> tuple[float, float, float]:
    ops_meta = platoon_adjusted_ops(player, pitcher_hand)
    sprint = safe_float(player.get("sprintSpeed"), 27.0) or 27.0
    barrel = safe_float(player.get("barrelPct"), safe_float(player.get("barrel"), 7.0)) or 7.0
    hr = safe_float(player.get("hr25"), 10.0) or 10.0
    speed_score = sprint + (ops_meta["weighted_ops"] * 30.0)
    power_score = hr + barrel + (ops_meta["adjusted_ops"] * 12.0)
    overall = hitter_projection(player, pitcher_hand) + (speed_score * 0.015) + (power_score * 0.02)
    return overall, speed_score, power_score


def _official_lineup_players(
    game: dict[str, Any],
    team_key: str,
    indexes: dict[str, Any],
) -> list[tuple[int, dict[str, Any]]]:
    lineup_entries = game.get(f"{team_key}Lineup") or []
    resolved: list[tuple[int, dict[str, Any]]] = []
    for idx, entry in enumerate(lineup_entries, start=1):
        player = find_player(entry, indexes)
        if not player:
            continue
        spot = int(entry.get("spot") or idx)
        resolved.append((spot, player))
    resolved.sort(key=lambda item: item[0])
    return resolved


def generate_projected_lineup(
    game: dict[str, Any],
    team_key: str,
    team_abbr: str,
    pitcher_hand: str | None,
    indexes: dict[str, Any],
) -> dict[str, Any]:
    official = _official_lineup_players(game, team_key, indexes)
    if official:
        used = {str(player.get("name") or "").strip().lower() for _, player in official}
        bench = [
            player for player in indexes["players_by_team"].get(team_abbr, [])
            if str(player.get("name") or "").strip().lower() not in used
        ]
        bench.sort(key=lambda player: hitter_projection(player, pitcher_hand), reverse=True)
        return {
            "status": "confirmed",
            "lineup": [
                {
                    "spot": spot,
                    "name": player.get("name"),
                    "pos": player.get("pos"),
                    "team": team_abbr,
                }
                for spot, player in official[:9]
            ],
            "bench": [
                {
                    "name": player.get("name"),
                    "pos": player.get("pos"),
                    "team": team_abbr,
                }
                for player in bench[:3]
            ],
            "players": [player for _, player in official[:9]],
        }

    team_players = list(indexes["players_by_team"].get(team_abbr, []))
    ranked = []
    for player in team_players:
        position = str(player.get("pos") or "")
        if position == "SP":
            continue
        overall, speed_score, power_score = lineup_identity_score(player, pitcher_hand)
        ranked.append({**player, "_overall": overall, "_speed": speed_score, "_power": power_score})
    ranked.sort(key=lambda player: player["_overall"], reverse=True)
    ranked = ranked[:12]
    if not ranked:
        return {"status": "projected", "lineup": [], "bench": [], "players": []}

    leadoff = max(ranked, key=lambda player: player["_speed"])
    middle = [player for player in ranked if player is not leadoff]
    middle.sort(key=lambda player: player["_power"], reverse=True)
    core_middle = middle[:3]
    excluded_ids = {id(leadoff), *(id(player) for player in core_middle)}
    remaining = [player for player in ranked if id(player) not in excluded_ids]
    remaining.sort(key=lambda player: player["_overall"], reverse=True)

    order = [
        leadoff,
        remaining.pop(0) if remaining else (core_middle.pop(0) if core_middle else leadoff),
        core_middle[0] if len(core_middle) > 0 else (remaining.pop(0) if remaining else None),
        core_middle[1] if len(core_middle) > 1 else (remaining.pop(0) if remaining else None),
        core_middle[2] if len(core_middle) > 2 else (remaining.pop(0) if remaining else None),
        remaining.pop(0) if remaining else None,
        remaining.pop(0) if remaining else None,
        remaining.pop(0) if remaining else None,
        remaining.pop(0) if remaining else None,
    ]

    lineup_players = []
    seen: set[str] = set()
    for player in order:
        if not player:
            continue
        name = str(player.get("name") or "").strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        lineup_players.append(player)
        if len(lineup_players) == 9:
            break

    bench = [player for player in ranked if str(player.get("name") or "").strip().lower() not in seen]
    bench.sort(key=lambda player: player["_overall"], reverse=True)
    return {
        "status": "projected",
        "lineup": [
            {
                "spot": idx,
                "name": player.get("name"),
                "pos": player.get("pos"),
                "team": team_abbr,
            }
            for idx, player in enumerate(lineup_players, start=1)
        ],
        "bench": [
            {
                "name": player.get("name"),
                "pos": player.get("pos"),
                "team": team_abbr,
            }
            for player in bench[:3]
        ],
        "players": lineup_players,
    }


def projected_lineup(
    game: dict[str, Any],
    team_key: str,
    team_abbr: str,
    pitcher_hand: str | None,
    indexes: dict[str, Any],
) -> list[dict[str, Any]]:
    return generate_projected_lineup(game, team_key, team_abbr, pitcher_hand, indexes)["players"]


def lineup_quality_context(
    game: dict[str, Any],
    team_key: str,
    team_abbr: str,
    pitcher_hand: str | None,
    indexes: dict[str, Any],
) -> dict[str, Any]:
    payload = generate_projected_lineup(game, team_key, team_abbr, pitcher_hand, indexes)
    lineup = payload["players"]
    if not lineup:
        return {
            "status": payload["status"],
            "score": 0.0,
            "names": [],
            "top3_woba": 0.320,
            "players": [],
            "lineup": payload["lineup"],
            "bench": payload["bench"],
        }

    weights = (0.30, 0.24, 0.19, 0.15, 0.12)
    scores: list[float] = []
    names: list[str] = []
    for player in lineup[:5]:
        scores.append(hitter_projection(player, pitcher_hand))
        names.append(str(player.get("name") or "Unknown"))
    total_weight = sum(weights[: len(scores)]) or 1.0
    weighted = sum(score * weights[idx] for idx, score in enumerate(scores)) / total_weight
    top3 = lineup[:3]
    top3_woba = sum(projected_woba(player, pitcher_hand) for player in top3) / max(len(top3), 1)
    return {
        "status": payload["status"],
        "score": weighted,
        "names": names,
        "top3_woba": round(top3_woba, 4),
        "players": lineup,
        "lineup": payload["lineup"],
        "bench": payload["bench"],
    }


def lineup_strength(
    game: dict[str, Any],
    team_key: str,
    team_abbr: str,
    pitcher_hand: str | None,
    indexes: dict[str, Any],
) -> tuple[float, list[str]]:
    context = lineup_quality_context(game, team_key, team_abbr, pitcher_hand, indexes)
    return context["score"], context["names"]


def get_lineup_status(game: dict[str, Any], team_key: str, indexes: dict[str, Any]) -> str:
    team_abbr = normalize_team(game.get(team_key))
    pitcher_name = game.get("homeSP" if team_key == "away" else "awaySP")
    pitcher_hand = str(get_pitcher(pitcher_name, indexes).get("hand") or "").upper()
    return generate_projected_lineup(game, team_key, team_abbr, pitcher_hand, indexes)["status"]


def infer_primary_pitch_type(pitcher: dict[str, Any] | None) -> str:
    pitcher = pitcher or {}
    explicit = (
        pitcher.get("primaryPitchType")
        or pitcher.get("primary_pitch_type")
        or pitcher.get("primaryPitch")
        or pitcher.get("pitchType")
    )
    if explicit:
        return str(explicit)

    usage_map = pitcher.get("pitch_usage") or {}
    if isinstance(usage_map, dict) and usage_map:
        fastball_usage = percent_like(usage_map.get("FF")) or percent_like(usage_map.get("fastball"))
        if fastball_usage is not None and fastball_usage > 50.0:
            return "FF"
        ranked = [
            (pitch_code, percent_like(value))
            for pitch_code, value in usage_map.items()
            if percent_like(value) is not None
        ]
        if ranked:
            ranked.sort(key=lambda item: item[1], reverse=True)
            return str(ranked[0][0])

    for pitch_code, keys in (
        ("FF", ("ff_usage", "fastball_usage", "four_seam_usage")),
        ("SI", ("si_usage", "sinker_usage")),
        ("SL", ("sl_usage", "slider_usage")),
        ("CH", ("ch_usage", "changeup_usage")),
        ("CU", ("cu_usage", "curveball_usage")),
        ("FC", ("fc_usage", "cutter_usage")),
    ):
        values = [safe_float(pitcher.get(key)) for key in keys]
        values = [percent_like(value) for value in values if percent_like(value) is not None]
        if values:
            usage_map[pitch_code] = max(values)
    if usage_map:
        fastball_usage = safe_float(usage_map.get("FF"))
        if fastball_usage is not None and fastball_usage > 50.0:
            return "FF"
        ranked = sorted(
            ((pitch_code, safe_float(value)) for pitch_code, value in usage_map.items() if safe_float(value) is not None),
            key=lambda item: item[1],
            reverse=True,
        )
        if ranked:
            return str(ranked[0][0])

    gb_pct = safe_float(pitcher.get("gbPct"), 43.0) or 43.0
    k9 = safe_float(pitcher.get("k9"), 8.5) or 8.5
    hard_hit = safe_float(pitcher.get("hardHit"), 39.0) or 39.0
    if gb_pct >= 48.0:
        return "Sinker"
    if k9 >= 10.0:
        return "Slider"
    if hard_hit <= 34.0:
        return "Cutter"
    return "Four-Seam Fastball"


def pitch_type_metric(player: dict[str, Any], pitch_type: str) -> tuple[float | None, str | None]:
    split_avg = batter_pitch_split_stat(player, pitch_type, "avg")
    if split_avg is not None:
        return split_avg, f"avg_vs_{canonical_pitch_code(pitch_type) or str(pitch_type).lower()}"
    keys = PITCH_TYPE_KEYS.get(str(pitch_type or "").strip().lower(), ())
    for key in keys:
        value = safe_float(player.get(key))
        if value is not None:
            return value, key
    return None, None


def direct_bvp_sample(player: dict[str, Any], pitcher_name: str | None) -> dict[str, Any] | None:
    pitcher_key = str(pitcher_name or "").strip().lower()
    if not pitcher_key:
        return None

    for key in ("bvp", "bvpData", "batterVsPitcher"):
        payload = player.get(key)
        if isinstance(payload, dict):
            row = payload.get(pitcher_key) or payload.get(pitcher_name)
            if isinstance(row, dict):
                return row
        if isinstance(payload, list):
            for row in payload:
                if str(row.get("pitcher") or "").strip().lower() == pitcher_key:
                    return row
    return None


def bvp_or_pitch_mix_row(
    player: dict[str, Any],
    pitcher: dict[str, Any] | None,
    pitcher_name: str | None,
    pitcher_hand: str | None,
) -> dict[str, Any]:
    direct = direct_bvp_sample(player, pitcher_name)
    direct_pa = int(safe_float((direct or {}).get("pa"), 0.0) or 0)
    if direct and direct_pa >= 10:
        return {
            "batter": player.get("name"),
            "pitcher": pitcher_name or "Pitcher",
            "avg": direct.get("avg") or f".{round((safe_float(player.get('avg25'), 0.250) or 0.250) * 1000):03d}",
            "ops": direct.get("ops") or f"{safe_float(player.get('ops25'), 0.720) or 0.720:.3f}",
            "hr": int(safe_float(direct.get("hr"), safe_float(player.get("hr25"), 10.0)) or 0),
            "pa": direct_pa,
            "source": "direct_bvp",
            "note": "Historical batter-vs-pitcher sample",
        }

    pitch_type = infer_primary_pitch_type(pitcher)
    pitch_metric, pitch_key = pitch_type_metric(player, pitch_type)
    ops_meta = platoon_adjusted_ops(player, pitcher_hand)
    fallback_woba = projected_woba(player, pitcher_hand)
    metric_label = "pitch_mix_fallback" if pitch_metric is not None else "season_split_fallback"
    display_metric = pitch_metric if pitch_metric is not None else fallback_woba
    return {
        "batter": player.get("name"),
        "pitcher": pitcher_name or "Pitcher split",
        "avg": f".{round((safe_float(player.get('avg25'), 0.250) or 0.250) * 1000):03d}",
        "ops": f"{ops_meta['adjusted_ops']:.3f}",
        "hr": int(safe_float(player.get("hr25"), 10.0) or 10),
        "pa": int(safe_float(player.get("pa25"), 80.0) or 80),
        "pitch_type": pitch_type,
        "pitch_metric": round(display_metric, 3),
        "source": metric_label,
        "note": (
            f"BvP sample under 10 PA; using {pitch_type} split ({pitch_key})"
            if pitch_metric is not None
            else "Season only — no direct BvP available"
        ),
    }


def venue_context(game: dict[str, Any]) -> dict[str, Any]:
    venue = str(game.get("venue") or "")
    metadata = VENUE_METADATA.get(venue, {})
    factor = VENUE_HR_FACTORS.get(venue, 1.0)
    return {
        "venue": venue,
        "parkFactor": int(round(factor * 100)),
        "lat": metadata.get("lat"),
        "lon": metadata.get("lon"),
        "roof": bool(metadata.get("roof")),
    }


def batter_form_payload(player: dict[str, Any]) -> dict[str, Any]:
    ops_meta = ops_trend_analysis(player)
    avg25 = safe_float(player.get("avg25"), 0.250) or 0.250
    rolling_avg = safe_float(player.get("rollingAvg"), avg25) or avg25
    return {
        "name": player.get("name"),
        "last7": f".{round(rolling_avg * 1000):03d}/{ops_meta['ops7']:.3f}",
        "last15": f".{round(((rolling_avg + avg25) / 2) * 1000):03d}/{ops_meta['ops15']:.3f}",
        "last30": f".{round(avg25 * 1000):03d}/{ops_meta['ops30']:.3f}",
        "ops_7d": ops_meta["ops7"],
        "ops_15d": ops_meta["ops15"],
        "ops_30d": ops_meta["ops30"],
        "accelerating": ops_meta["accelerating"],
    }


def pitcher_form_payload(pitcher: dict[str, Any] | None, fallback_name: str | None) -> dict[str, Any]:
    pitcher = pitcher or {}
    era = safe_float(pitcher.get("recent3_era"), safe_float(pitcher.get("era"), 4.20)) or 4.20
    whip = safe_float(pitcher.get("recent3_whip"), safe_float(pitcher.get("whip"), 1.28)) or 1.28
    k9 = safe_float(pitcher.get("k9"), 8.5) or 8.5
    return {
        "name": pitcher.get("name") or fallback_name,
        "last3": f"{era:.2f} ERA, {whip:.2f} WHIP, {int(round(k9 * 3.0))} K",
    }


def bullpen_strength_payload(team_info: dict[str, Any]) -> dict[str, Any]:
    return {
        "era": round(safe_float(team_info.get("bullpenERA7"), safe_float(team_info.get("teamERA"), 4.20)) or 4.20, 2),
        "whip": round(safe_float(team_info.get("teamWHIP"), 1.30) or 1.30, 2),
        "k9": round(safe_float(team_info.get("teamK9"), 8.8) or 8.8, 1),
        "rest": int(safe_float(team_info.get("bullpenRest"), 1) or 1),
        "usage_last3": team_info.get("bullpenUsageLast3") or ("High" if (safe_float(team_info.get("bullpenIP7"), 24.0) or 24.0) > 27 else "Low"),
    }


def concise_reason(parts: list[str], max_parts: int = 3) -> str:
    clean = [str(part).strip() for part in parts if str(part or "").strip()]
    return " · ".join(clean[:max_parts]) if clean else "Model sees a blended edge from matchup context."


def build_value_reasoning(record: dict[str, Any]) -> str:
    detail = record.get("detail") or {}
    model = detail.get("model") or {}
    home_components = model.get("home_components") or {}
    away_components = model.get("away_components") or {}
    team = record.get("team")
    is_home = str(record.get("side")) == "home"
    target = home_components if is_home else away_components
    other = away_components if is_home else home_components
    parts = []
    if (target.get("starter", 0) - other.get("starter", 0)) > 0.12:
        parts.append("Starter edge leads matchup")
    if (target.get("bullpen", 0) - other.get("bullpen", 0)) > 0.10:
        parts.append("Bullpen profile grades stronger")
    lineup_key = "home_top3_lineup_woba" if is_home else "away_top3_lineup_woba"
    other_key = "away_top3_lineup_woba" if is_home else "home_top3_lineup_woba"
    if safe_float(model.get(lineup_key), 0.320) > safe_float(model.get(other_key), 0.320) + 0.010:
        parts.append("Top-3 lineup quality advantage")
    edge = safe_float(record.get("edge"), safe_float(record.get("edge_pct")))
    if edge is not None and edge > 0:
        parts.append(f"{team} shows {edge * 100:.1f}% model edge")
    return concise_reason(parts)


# Plain-English labels for the model's component scores (all on a comparable 0–1 scale).
_DRIVER_LABELS = {
    "starter": "Starting pitcher",
    "bullpen": "Bullpen",
    "bullpen_fatigue": "Bullpen freshness",
    "lineup": "Lineup quality",
    "pitch_matchup": "Pitch matchup",
    "pitcher_contact": "Contact suppression",
    "recent": "Recent form",
    "split": "Home/road split",
    "team": "Overall team",
}


def build_pick_drivers(record: dict[str, Any], top_n: int = 3) -> list[dict[str, Any]]:
    """Honest 'why this pick': rank the model's per-component differentials (picked side minus
    opponent) and return the top_n by absolute magnitude, each with a +/- direction and a
    plain-English label. These are the SAME component scores the model's reasoning is built from
    — not a post-hoc fabrication. Direction is from the picked team's perspective.

    Each driver: {key, label, delta (signed, picked-opponent), direction '+'/'-', magnitude}.
    Returns [] when component detail isn't available (e.g. naive-fallback path)."""
    detail = record.get("detail") or {}
    model = detail.get("model") or {}
    home_c = model.get("home_components") or {}
    away_c = model.get("away_components") or {}
    if not home_c or not away_c:
        return []
    is_home = str(record.get("side")) == "home"
    target = home_c if is_home else away_c
    other = away_c if is_home else home_c

    drivers = []
    for key in _DRIVER_LABELS:
        if key not in target or key not in other:
            continue
        delta = safe_float(target.get(key), 0.0) - safe_float(other.get(key), 0.0)
        if abs(delta) < 1e-4:
            continue
        drivers.append({
            "key": key,
            "label": _DRIVER_LABELS[key],
            "delta": round(delta, 4),
            "direction": "+" if delta > 0 else "-",
            "magnitude": round(abs(delta), 4),
        })
    drivers.sort(key=lambda d: d["magnitude"], reverse=True)
    return drivers[:top_n]


def build_hr_reasoning(record: dict[str, Any]) -> str:
    detail = record.get("detail") or {}
    ops_analysis = detail.get("ops_analysis") or {}
    player = detail.get("player_context") or {}
    park_factor = safe_float(record.get("park_factor"), 1.0) or 1.0
    parts = []
    if safe_float(player.get("barrel"), 0.0) >= 12.0:
        parts.append(f"Barrel rate {safe_float(player.get('barrel'), 0.0):.1f}%")
    if ops_analysis.get("accelerating"):
        parts.append("OPS trend accelerating")
    pitcher = detail.get("pitcher_context") or {}
    if safe_float(pitcher.get("hr9"), 0.0) >= 1.2:
        parts.append(f"Pitcher allows {safe_float(pitcher.get('hr9'), 0.0):.1f} HR/9")
    if park_factor >= 1.05:
        parts.append("Park boosts HR carry")
    if record.get("is_disagreement_opportunity"):
        parts.append("Books disagree on price")
    return concise_reason(parts)


def build_hits_reasoning(batter: dict[str, Any], pitcher: dict[str, Any], meta: dict[str, Any], game_context: dict[str, Any]) -> str:
    parts = []
    quality = meta.get("batter_quality") or batter_quality_profile(batter, pitcher.get("hand"))
    primary_pitch = meta.get("primary_pitch")
    pitch_avg = safe_float(meta.get("pitch_type_avg"))
    pitch_match = safe_float(meta.get("pitch_type_matchup"), 0.0) or 0.0
    if primary_pitch and pitch_avg is not None and pitch_avg >= 0.280:
        parts.append(f"Hitting .{round(pitch_avg * 1000):03d} vs {pitch_type_label(primary_pitch)}")
    elif primary_pitch and pitch_match >= 0.55:
        parts.append(f"Strong vs {pitch_type_label(primary_pitch)}")
    weighted_form = safe_float(meta.get("weighted_form"), 0.0) or 0.0
    if weighted_form >= 0.820:
        parts.append("Recent OPS trend is hot")
    if safe_float(batter.get("hard_hit_7d"), safe_float(batter.get("hardHit"), 0.0)) >= 45.0:
        parts.append("Hard-hit profile is elevated")
    if pitcher_allowed_value(pitcher, "hard_hit_allowed", ("hardhit_allowed", "hardHit"), 39.0) >= 42.0:
        parts.append("Pitcher allows loud contact")
    if safe_float(game_context.get("park_factor"), 100.0) >= 104.0:
        parts.append("Park supports contact")
    if safe_float(meta.get("bvp_hit_rate"), 0.0) >= 0.290:
        parts.append("History vs this look is favorable")
    if quality.get("estimated") and safe_float(quality.get("confidence"), 0.0) < 0.60:
        parts.append("Batter quality inferred from season context")
    return concise_reason(parts)


def build_rbi_reasoning(batter: dict[str, Any], pitcher: dict[str, Any], meta: dict[str, Any], team_context: dict[str, Any]) -> str:
    parts = []
    quality = meta.get("batter_quality") or batter_quality_profile(batter, pitcher.get("hand"))
    lineup_spot = int(safe_float(batter.get("lineup_spot"), 5) or 5)
    if 3 <= lineup_spot <= 5:
        parts.append(f"Batting {lineup_spot}th for RBI volume")
    if safe_float(team_context.get("obp"), 0.0) >= 0.325:
        parts.append("Strong team OBP creates traffic")
    if safe_float(batter.get("avg_risp"), 0.0) >= 0.275:
        parts.append("RISP split grades above average")
    pitch_avg = safe_float(meta.get("pitch_type_avg"))
    if pitch_avg is not None and pitch_avg >= 0.275 and meta.get("primary_pitch"):
        parts.append(f"Matches up with {pitch_type_label(meta.get('primary_pitch'))}")
    if pitcher_allowed_value(pitcher, "hard_hit_allowed", ("hardhit_allowed", "hardHit"), 39.0) >= 42.0:
        parts.append("Pitcher allows loud contact")
    if pitcher_allowed_value(pitcher, "barrel_allowed", ("barrel",), 8.0) >= 9.5:
        parts.append("Barrel rate allowed is elevated")
    if safe_float(meta.get("rbi_opportunity"), 0.0) >= 0.55:
        parts.append("Power baseline supports run production")
    if quality.get("estimated") and safe_float(quality.get("confidence"), 0.0) < 0.60:
        parts.append("Batter quality inferred from season context")
    return concise_reason(parts)


def build_no_hr_reasoning(row: dict[str, Any]) -> str:
    detail = row.get("detail") or {}
    features = detail.get("features") or {}
    parts = []
    if max(safe_float(features.get("away_pitcher_hr_per_pa"), 1.0) or 1.0, safe_float(features.get("home_pitcher_hr_per_pa"), 1.0) or 1.0) <= 0.28:
        parts.append("Both starters suppress HR well")
    if max(safe_float(features.get("away_lineup_power"), 1.0) or 1.0, safe_float(features.get("home_lineup_power"), 1.0) or 1.0) <= 0.45:
        parts.append("Lineup power grades below average")
    if safe_float(features.get("park_factor_hand"), 1.0) <= 0.72:
        parts.append("Park context dampens carry")
    if safe_float(features.get("weather_boost"), 1.0) <= 0.45:
        parts.append("Weather suppresses flight")
    if safe_float(features.get("umpire_rating"), 0.5) >= 0.58:
        parts.append("Zone profile leans pitcher-friendly")
    if safe_float(features.get("catcher_abs_score"), 0.5) >= 0.58:
        parts.append("Catcher ABS profile supports strikes")
    return concise_reason(parts)


def load_score_calibration(path: Path, env_var: str | None = None) -> dict[str, Any]:
    default_payload = {
        "version": 1,
        "created_at": datetime.now().isoformat(),
        "buckets": [],
    }
    resolved_path = resolve_artifact_path(path, env_var)
    if not resolved_path.exists():
        return default_payload
    try:
        payload = json.loads(resolved_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            buckets = payload.get("buckets")
            payload["buckets"] = buckets if isinstance(buckets, list) else []
            payload.setdefault("version", 1)
            payload.setdefault("created_at", datetime.now().isoformat())
            return payload
    except (OSError, json.JSONDecodeError):
        pass
    return default_payload


def load_prop_ml_model(model_name: str) -> dict[str, Any] | None:
    if model_name in _PROP_MODEL_CACHE:
        return _PROP_MODEL_CACHE[model_name]
    default_path, env_var = PROP_MODEL_PATHS[model_name]
    resolved_path = resolve_artifact_path(default_path, env_var)
    artifact = None
    if resolved_path.exists():
        try:
            payload = _load_pkl(resolved_path)
            if isinstance(payload, dict) and payload.get("model") is not None:
                artifact = payload
        except Exception:
            artifact = None
    _PROP_MODEL_CACHE[model_name] = artifact
    return artifact


def predict_prop_model_probability(
    model_name: str,
    features: dict[str, Any],
    feature_names: list[str],
    fallback_probability: float,
) -> float:
    artifact = load_prop_ml_model(model_name)
    if artifact is None:
        return fallback_probability
    try:
        active_features = artifact.get("feature_names") or feature_names
        row = coerce_feature_row(features, active_features)
        if pd is not None:
            vector = pd.DataFrame([row])[active_features]
        else:
            vector = [[row[name] for name in active_features]]
        probability = float(artifact["model"].predict_proba(vector)[0][1])
        calibrator = artifact.get("calibrator")
        if calibrator is not None:
            probability = float(calibrator.predict([probability])[0])
        return clamp(probability, 0.0, 1.0)
    except Exception:
        return fallback_probability


def load_heuristic_calibrations() -> dict[str, dict[str, Any]]:
    global _HEURISTIC_CALIBRATION_CACHE
    if _HEURISTIC_CALIBRATION_CACHE is None:
        _HEURISTIC_CALIBRATION_CACHE = {
            "hr": load_score_calibration(HR_CALIBRATION_PATH, "DS_HR_CALIBRATION_PATH"),
            "k": load_score_calibration(K_CALIBRATION_PATH, "DS_K_CALIBRATION_PATH"),
            "nrfi": load_score_calibration(NRFI_CALIBRATION_PATH, "DS_NRFI_CALIBRATION_PATH"),
        }
    return _HEURISTIC_CALIBRATION_CACHE


def calibrated_bucket_probability(score_value: float, market: str) -> float | None:
    payload = load_heuristic_calibrations().get(market) or {}
    buckets = payload.get("buckets") or []
    if not buckets:
        return None
    for bucket in buckets:
        low = safe_float(bucket.get("min_score"), safe_float(bucket.get("min")))
        high = safe_float(bucket.get("max_score"), safe_float(bucket.get("max")))
        probability = safe_float(bucket.get("prob"))
        if low is None or high is None or probability is None:
            continue
        if low <= score_value <= high:
            return clamp(probability, 0.0, 1.0)
    return None


def calibrated_probability(score: float | None, market: str) -> float:
    profile = CALIBRATION_CURVES.get(market, CALIBRATION_CURVES["hr"])
    score_value = clamp(safe_float(score, profile["midpoint"]) or profile["midpoint"], 0.0, 100.0)
    calibration_payload = load_heuristic_calibrations().get(market) or {}
    bucket_probability = calibrated_bucket_probability(score_value, market)
    if bucket_probability is not None:
        floor = safe_float(profile.get("floor"), 0.0) or 0.0
        ceiling = safe_float(profile.get("ceiling"), 1.0) or 1.0
        return round(clamp(bucket_probability, floor, ceiling), 4)
    if not (calibration_payload.get("buckets") or []) and market in {"hr", "k", "nrfi"}:
        return round(clamp(score_value / 100.0, 0.0, 1.0), 4)
    logistic = sigmoid((score_value - profile["midpoint"]) * profile["slope"])
    probability = profile["floor"] + (logistic * (profile["ceiling"] - profile["floor"]))
    return round(clamp(probability, profile["floor"], profile["ceiling"]), 4)


def load_prop_calibration_data(path: Path = CALIBRATION_DATA_PATH) -> dict[str, Any]:
    default_payload = {
        "generated_at": datetime.now().isoformat(),
        "buckets": {},
    }
    if not path.exists():
        return default_payload
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload.setdefault("buckets", {})
            return payload
    except (OSError, json.JSONDecodeError):
        pass
    return default_payload


def parse_manual_prop_market(raw_payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    payload = raw_payload or {}
    entries = payload.get("entries")
    if isinstance(entries, list):
        normalized_entries = []
        for item in entries:
            if not isinstance(item, dict):
                continue
            player = str(item.get("player") or item.get("name") or "").strip()
            market = str(item.get("market") or item.get("type") or "").strip().upper()
            if not player or market not in {"HITS", "RBI"}:
                continue
            normalized_entries.append(
                {
                    "player": player,
                    "market": market,
                    "fd_odds": safe_float(item.get("fd_odds")),
                    "dk_odds": safe_float(item.get("dk_odds")),
                    "line": safe_float(item.get("line"), 0.5) or 0.5,
                }
            )
        return normalized_entries

    text = str(payload.get("raw_text") or "").strip()
    if not text:
        return []

    parsed: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 4:
            continue
        player, market, fd_text, dk_text = parts[:4]
        market_name = str(market).upper()
        if market_name not in {"HITS", "RBI"}:
            continue
        parsed.append(
            {
                "player": player,
                "market": market_name,
                "fd_odds": safe_float(fd_text),
                "dk_odds": safe_float(dk_text),
                "line": safe_float(parts[4], 0.5) or 0.5 if len(parts) >= 5 else 0.5,
            }
        )
    return parsed


def load_manual_prop_market(path: Path = MANUAL_PROP_ODDS_PATH) -> dict[tuple[str, int | None, str], dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    market_map: dict[tuple[str, int | None, str], dict[str, Any]] = {}
    for item in parse_manual_prop_market(payload):
        prop_type = "batting_hits" if item["market"] == "HITS" else "batting_rbi"
        player_key = str(item["player"]).strip().lower()
        books = {}
        entries = []
        for book_name, odds_value in (("fanduel", item.get("fd_odds")), ("draftkings", item.get("dk_odds"))):
            odds_float = safe_float(odds_value)
            if odds_float is None:
                continue
            books[book_name] = {"book": book_name, "odds": odds_float}
            entries.append({"book": book_name, "sportsbook": book_name, "odds": odds_float})
        if not books:
            continue
        best_odds = None
        best_books: list[str] = []
        for book_name, odds_info in books.items():
            best_before = best_odds
            best_odds = better_prop_odds(best_odds, odds_info.get("odds"))
            if best_odds != best_before:
                best_books = [book_name]
            elif best_odds == safe_float(odds_info.get("odds")):
                best_books.append(book_name)
        market_map[(player_key, None, prop_type)] = {
            "player": item["player"],
            "prop_type": prop_type,
            "line": item.get("line", 0.5),
            "best_odds": best_odds,
            "best_books": best_books,
            "books": books,
            "entries": entries,
            "source": "manual",
            "manual": True,
        }
    return market_map


def save_prop_calibration_data(payload: dict[str, Any], path: Path = CALIBRATION_DATA_PATH) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def calibrate_prop_probability(model_prob: float, prop_type: str, historical_data: dict[str, Any]) -> float:
    probability = clamp(safe_float(model_prob, 0.0) or 0.0, 0.0, 1.0)
    bucket = int(probability * 20)
    bucket_key = f"{prop_type.lower()}_{bucket}"
    actual_bucket = (historical_data.get("buckets") or {}).get(bucket_key)
    if not actual_bucket:
        return round(probability, 4)
    actual_rate = safe_float(actual_bucket.get("actual_hit_rate"), probability) or probability
    sample_size = safe_float(actual_bucket.get("sample_size"), 0.0) or 0.0
    blend_weight = min(0.5, sample_size / 200.0)
    calibrated = (actual_rate * blend_weight) + (probability * (1.0 - blend_weight))
    return round(clamp(calibrated, 0.0, 1.0), 4)


def update_prop_calibration_data(
    connection: sqlite3.Connection,
    path: Path = CALIBRATION_DATA_PATH,
) -> dict[str, Any]:
    payload = {"generated_at": datetime.now().isoformat(), "buckets": {}}
    rows = connection.execute(
        """
        SELECT p.type, p.prob, r.correct
        FROM predictions p
        JOIN results r ON r.prediction_id = p.id
        WHERE p.type IN ('HITS', 'RBI') AND r.correct IN (0, 1)
        """
    ).fetchall()
    grouped: dict[str, list[float]] = defaultdict(list)
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        prop_type = str(row["type"] or "").lower()
        prob = clamp(safe_float(row["prob"], 0.0) or 0.0, 0.0, 1.0)
        bucket = int(prob * 20)
        key = f"{prop_type}_{bucket}"
        grouped[key].append(float(row["correct"]))
        counts[key] += 1
    for key, values in grouped.items():
        payload["buckets"][key] = {
            "actual_hit_rate": round(sum(values) / max(1, len(values)), 4),
            "sample_size": counts[key],
        }
    save_prop_calibration_data(payload, path)
    return payload


def weather_hit_impact(weather: dict[str, Any] | None) -> float:
    weather = weather or {}
    temperature = safe_float(weather.get("temperatureF"), 72.0) or 72.0
    wind = safe_float(weather.get("windMph"), 8.0) or 8.0
    return clamp(0.48 + ((temperature - 70.0) / 100.0) + (wind / 200.0), 0.35, 0.65)


def pitch_type_label(pitch_type: str | None) -> str:
    labels = {
        "FF": "Four-Seam Fastball",
        "SI": "Sinker",
        "SL": "Slider",
        "CH": "Changeup",
        "CU": "Curveball",
        "FC": "Cutter",
    }
    code = canonical_pitch_code(pitch_type)
    return labels.get(code, str(pitch_type or "Pitch"))


def compute_zone_matchup(batter: dict[str, Any], pitcher: dict[str, Any] | None) -> float:
    avg = safe_float(batter.get("avg25"), 0.250) or 0.250
    hard_hit = safe_float(batter.get("hardHit"), 39.0) or 39.0
    pitcher_hard_hit = pitcher_allowed_value(pitcher, "hard_hit_allowed", ("hardhit_allowed", "hardHit"), 39.0) or 39.0
    return clamp(((avg - 0.200) / 0.150) * 0.6 + ((hard_hit - 25.0) / 35.0) * 0.25 + ((pitcher_hard_hit - 30.0) / 30.0) * 0.15, 0.0, 1.0)


def lineup_pitch_whiff_rate(opponent_lineup_context: dict[str, Any], pitch_type: str | None) -> float | None:
    players = opponent_lineup_context.get("players") or []
    values = []
    for player in players[:6]:
        whiff = batter_pitch_split_stat(player, pitch_type, "whiff")
        if whiff is None:
            continue
        if whiff > 1.0:
            whiff = whiff / 100.0
        values.append(whiff)
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def starter_contact_suppression(pitcher: dict[str, Any] | None) -> float:
    barrel_allowed = pitcher_allowed_value(pitcher, "barrel_allowed", ("barrel",), 8.0) or 8.0
    hard_hit_allowed = pitcher_allowed_value(pitcher, "hard_hit_allowed", ("hardhit_allowed", "hardHit"), 39.0) or 39.0
    hr_per_pa_allowed = pitcher_allowed_value(pitcher, "hr_per_pa_allowed", (), None)
    if hr_per_pa_allowed is None:
        hr9 = safe_float((pitcher or {}).get("hr9"), 1.1) or 1.1
        hr_per_pa_allowed = hr9 / 27.0
    suppression = 0.0
    suppression += clamp((10.0 - barrel_allowed) / 6.0, -1.0, 1.0) * 0.45
    suppression += clamp((42.0 - hard_hit_allowed) / 10.0, -1.0, 1.0) * 0.30
    suppression += clamp((0.040 - hr_per_pa_allowed) / 0.020, -1.0, 1.0) * 0.25
    return round(suppression, 4)


def pitcher_hr_vulnerability_score(pitcher: dict[str, Any] | None) -> float:
    barrel_allowed = pitcher_allowed_value(pitcher, "barrel_allowed", ("barrel",), 8.0) or 8.0
    hard_hit_allowed = pitcher_allowed_value(pitcher, "hard_hit_allowed", ("hardhit_allowed", "hardHit"), 39.0) or 39.0
    hr_per_pa_allowed = pitcher_allowed_value(pitcher, "hr_per_pa_allowed", (), None)
    if hr_per_pa_allowed is None:
        hr9 = safe_float((pitcher or {}).get("hr9"), 1.1) or 1.1
        hr_per_pa_allowed = hr9 / 27.0
    score = 0.0
    score += (hr_per_pa_allowed - 0.030) / 0.020
    score += (barrel_allowed - 8.0) / 4.0
    score += (hard_hit_allowed - 39.0) / 7.0
    return round(score, 4)


def extract_hits_prop_features(
    batter: dict[str, Any],
    pitcher: dict[str, Any],
    team_context: dict[str, Any],
    game_context: dict[str, Any],
    meta: dict[str, Any],
) -> dict[str, float]:
    bvp_history = direct_bvp_sample(batter, pitcher.get("name")) or bvp_or_pitch_mix_row(batter, pitcher, pitcher.get("name"), pitcher.get("hand"))
    quality = meta.get("batter_quality") or batter_quality_profile(batter, pitcher.get("hand"))
    return {
        "raw_model_prob": safe_float(meta.get("raw_model_prob"), 0.5) or 0.5,
        "pitcher_hit_rate": clamp((safe_float(meta.get("pitcher_hit_rate"), safe_float(pitcher.get("hit_rate"), 24.0)) or 24.0) / 40.0, 0.0, 1.0),
        "platoon_advantage": 1.0 if meta.get("platoon_advantage") else 0.0,
        "lineup_spot": clamp((safe_float(meta.get("lineup_spot"), safe_float(batter.get("lineup_spot"), 5.0)) or 5.0) / 9.0, 0.0, 1.0),
        "team_obp": clamp(((safe_float(meta.get("team_obp"), safe_float(team_context.get("obp"), 0.320)) or 0.320) - 0.250) / 0.120, 0.0, 1.0),
        "park_factor": clamp((safe_float(meta.get("park_factor"), safe_float(game_context.get("park_factor"), 100.0)) or 100.0) / 140.0, 0.0, 1.0),
        "form_ops_7d": clamp((safe_float((meta.get("form_7d") or {}).get("ops"), safe_float(batter.get("ops_7d"), 0.720)) or 0.720) / 1.400, 0.0, 1.0),
        "form_barrel_7d": clamp((safe_float((meta.get("form_7d") or {}).get("barrel"), safe_float(batter.get("barrel_7d"), 7.0)) or 7.0) / 30.0, 0.0, 1.0),
        "form_hard_hit_7d": clamp((safe_float((meta.get("form_7d") or {}).get("hard_hit"), safe_float(batter.get("hard_hit_7d"), 39.0)) or 39.0) / 70.0, 0.0, 1.0),
        "bvp_pitch_metric": clamp((safe_float(bvp_history.get("pitch_metric"), 0.250) or 0.250) / 0.450, 0.0, 1.0),
        "bvp_pa": clamp((safe_float(bvp_history.get("pa"), 0.0) or 0.0) / 30.0, 0.0, 1.0),
        "pitch_type_avg": clamp((safe_float(meta.get("pitch_type_avg"), safe_float(batter.get("avg25"), 0.250)) or 0.250) / 0.400, 0.0, 1.0),
        "pitch_type_xwoba": clamp((safe_float(meta.get("pitch_type_xwoba"), quality["value"]) or quality["value"]) / 0.500, 0.0, 1.0),
        "batter_quality_score": clamp((safe_float(quality.get("value"), 0.320) or 0.320) / 0.500, 0.0, 1.0),
        "batter_quality_confidence": clamp((safe_float(quality.get("confidence"), 0.5) or 0.5), 0.0, 1.0),
        "batter_quality_estimated": 1.0 if quality.get("estimated") else 0.0,
        "pitch_type_matchup_confidence": clamp((safe_float(meta.get("pitch_type_matchup_confidence"), 0.35) or 0.35), 0.0, 1.0),
    }


def extract_rbi_prop_features(
    batter: dict[str, Any],
    pitcher: dict[str, Any],
    team_context: dict[str, Any],
    game_context: dict[str, Any],
    meta: dict[str, Any],
) -> dict[str, float]:
    base = extract_hits_prop_features(batter, pitcher, team_context, game_context, meta)
    base.update(
        {
            "pitcher_barrel_allowed": clamp((pitcher_allowed_value(pitcher, "barrel_allowed", ("barrel",), 8.0) or 8.0) / 20.0, 0.0, 1.0),
            "pitcher_hard_hit_allowed": clamp((pitcher_allowed_value(pitcher, "hard_hit_allowed", ("hardhit_allowed", "hardHit"), 39.0) or 39.0) / 70.0, 0.0, 1.0),
        }
    )
    return base


def _norm_pct(v: float) -> float:
    """Convert a rate that may be stored as decimal (0.26) or percentage (26.0) to percentage."""
    return v * 100.0 if v < 1.0 else v


def extract_k_prop_features(
    pitcher: dict[str, Any] | None,
    opponent_info: dict[str, Any],
    opponent_context: dict[str, Any],
    score: float,
    projected_ks: float,
) -> dict[str, float]:
    primary_pitch = infer_primary_pitch_type(pitcher)
    lineup_whiff = lineup_pitch_whiff_rate(opponent_context, primary_pitch)
    return {
        "score": clamp((score or 0.0) / 100.0, 0.0, 1.0),
        "projected_strikeouts": clamp((projected_ks or 0.0) / 12.0, 0.0, 1.0),
        "k9": clamp((safe_float((pitcher or {}).get("k9"), 8.2) or 8.2) / 15.0, 0.0, 1.0),
        "k_pct": clamp((_norm_pct(safe_float((pitcher or {}).get("kPct"), safe_float((pitcher or {}).get("kpct"), 22.0)) or 22.0)) / 40.0, 0.0, 1.0),
        "opponent_k_pct": clamp((_norm_pct(safe_float(opponent_info.get("kPct"), safe_float(opponent_info.get("teamKPct"), 22.0)) or 22.0)) / 40.0, 0.0, 1.0),
        "lineup_top3_woba": clamp((safe_float(opponent_context.get("top3_woba"), 0.320) or 0.320) / 0.450, 0.0, 1.0),
        "lineup_whiff": clamp((lineup_whiff or 0.24) / 0.45, 0.0, 1.0),
        "pitcher_contact_quality": clamp((pitcher_contact_quality_score(pitcher) + 2.0) / 4.0, 0.0, 1.0),
    }


def extract_nrfi_prop_features(
    away_starter: dict[str, Any] | None,
    home_starter: dict[str, Any] | None,
    away_context: dict[str, Any],
    home_context: dict[str, Any],
    park_factor: float,
    score: float,
) -> dict[str, float]:
    return {
        "score": clamp((score or 0.0) / 100.0, 0.0, 1.0),
        "away_top3_woba": clamp((safe_float(away_context.get("top3_woba"), 0.320) or 0.320) / 0.450, 0.0, 1.0),
        "home_top3_woba": clamp((safe_float(home_context.get("top3_woba"), 0.320) or 0.320) / 0.450, 0.0, 1.0),
        "park_factor": clamp((safe_float(park_factor, 100.0) or 100.0) / 140.0, 0.0, 1.0),
        "away_starter_rating": clamp((starter_rating(away_starter) + 3.0) / 6.0, 0.0, 1.0),
        "home_starter_rating": clamp((starter_rating(home_starter) + 3.0) / 6.0, 0.0, 1.0),
        "away_contact_suppression": clamp((starter_contact_suppression(away_starter) + 1.0) / 2.0, 0.0, 1.0),
        "home_contact_suppression": clamp((starter_contact_suppression(home_starter) + 1.0) / 2.0, 0.0, 1.0),
    }


def get_bvp_hits(batter_name: str, pitcher_name: str | None, player: dict[str, Any], pitcher: dict[str, Any] | None) -> float:
    direct = direct_bvp_sample(player, pitcher_name)
    if direct and safe_float(direct.get("pa"), 0.0):
        return clamp(safe_float(direct.get("avg"), safe_float(player.get("avg25"), 0.250)) or 0.250, 0.150, 0.450)
    fallback = bvp_or_pitch_mix_row(player, pitcher, pitcher_name, str((pitcher or {}).get("hand") or ""))
    metric = safe_float(fallback.get("pitch_metric"), safe_float(player.get("avg25"), 0.250)) or 0.250
    if metric > 1:
        metric = metric / 3.0
    return clamp(metric, 0.150, 0.450)


def model_breakdown_rows(features: dict[str, float], weights: dict[str, float], formatter: str = "pct") -> list[dict[str, Any]]:
    rows = []
    for key, weight in weights.items():
        value = features.get(key)
        if value is None:
            continue
        display = f"{value:.3f}" if formatter == "float" else f"{value * 100:.1f}%"
        rows.append({"name": key, "value": display, "weight": round(weight, 2)})
    return rows


def compute_hit_probability(batter: dict[str, Any], pitcher: dict[str, Any], game_context: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    primary_pitch = infer_primary_pitch_type(pitcher)
    quality = batter_quality_profile(batter, pitcher.get("hand"))
    pitch_avg = batter_pitch_split_stat(batter, primary_pitch, "avg")
    pitch_xwoba = batter_pitch_split_stat(batter, primary_pitch, "xwoba")
    fallback_metric = safe_float(pitch_type_metric(batter, primary_pitch)[0], safe_float(batter.get("avg25"), 0.250)) or 0.250
    pitch_metric = pitch_avg if pitch_avg is not None else fallback_metric
    pitch_match_confidence = 0.86 if pitch_avg is not None and pitch_xwoba is not None else (0.62 if pitch_avg is not None or pitch_xwoba is not None else 0.35)
    ops7 = safe_float(batter.get("ops_7d"), safe_float(batter.get("ops7"), safe_float(batter.get("rollingOPS"), safe_float(batter.get("ops25"), 0.720)))) or 0.720
    ops15 = safe_float(batter.get("ops_15d"), safe_float(batter.get("ops15"), ops7)) or ops7
    lineup_spot = int(safe_float(batter.get("lineup_spot"), 5) or 5)
    batter_hand = str(batter.get("bats") or "R").upper()
    pitcher_hand = str(pitcher.get("hand") or "R").upper()
    pitcher_hit_rate = safe_float(pitcher.get("hit_rate"), safe_float(pitcher.get("est_ba_allowed"), 0.240)) or 0.240
    pitcher_hard_hit_allowed = pitcher_allowed_value(pitcher, "hard_hit_allowed", ("hardhit_allowed", "hardHit"), 39.0) or 39.0
    features = {
        "barrel_score": clamp((safe_float(batter.get("barrel"), 7.5) or 7.5) / 25.0, 0.0, 1.0),
        "hard_hit_score": clamp(((safe_float(batter.get("hardHit"), 39.0) or 39.0) - 20.0) / 40.0, 0.0, 1.0),
        "xwoba_score": clamp(((safe_float(quality.get("value"), 0.300) or 0.300) - 0.200) / 0.300, 0.0, 1.0),
        "xwoba_confidence": clamp((safe_float(quality.get("confidence"), 0.5) or 0.5), 0.0, 1.0),
        "pitcher_hit_rate": clamp(pitcher_hit_rate / 0.40, 0.0, 1.0),
        "pitcher_contact_allowed": clamp((pitcher_hard_hit_allowed - 20.0) / 40.0, 0.0, 1.0),
        "platoon_advantage": 1.0 if batter_hand and pitcher_hand and batter_hand != pitcher_hand else 0.85,
        "pitch_type_matchup": clamp((((pitch_metric - 0.200) / 0.150) * 0.6) + (((safe_float(pitch_xwoba, safe_float(quality.get("value"), 0.300)) or 0.300) - 0.260) / 0.140 * 0.4), 0.0, 1.0),
        "pitch_type_matchup_confidence": pitch_match_confidence,
        "zone_matchup": compute_zone_matchup(batter, pitcher),
        "weighted_form": clamp((((ops7 * 0.5) + (ops15 * 0.3) + ((safe_float(batter.get("ops25"), 0.720) or 0.720) * 0.2)) - 0.600) / 0.400, 0.0, 1.0),
        "pa_projection": 1.0 if lineup_spot <= 2 else (0.92 if lineup_spot <= 4 else 0.82),
        "park_hits_factor": clamp((safe_float(game_context.get("park_hits_factor"), 1.0) or 1.0) / 1.2, 0.7, 1.15),
        "weather_impact": weather_hit_impact(game_context.get("weather")),
        "bvp_hit_rate": clamp((get_bvp_hits(str(batter.get("name") or ""), str(pitcher.get("name") or ""), batter, pitcher) - 0.150) / 0.300, 0.0, 1.0),
    }
    weights = {
        "barrel_score": 0.15,
        "hard_hit_score": 0.12,
        "xwoba_score": 0.12,
        "xwoba_confidence": 0.06,
        "pitcher_hit_rate": 0.10,
        "pitcher_contact_allowed": 0.05,
        "platoon_advantage": 0.05,
        "pitch_type_matchup": 0.10,
        "pitch_type_matchup_confidence": 0.04,
        "zone_matchup": 0.08,
        "weighted_form": 0.10,
        "pa_projection": 0.06,
        "park_hits_factor": 0.04,
        "weather_impact": 0.03,
        "bvp_hit_rate": 0.05,
    }
    raw_prob = sum(features[key] * weight for key, weight in weights.items())
    return clamp(raw_prob, 0.15, 0.65), {
        "features": features,
        "weights": weights,
        "primary_pitch": primary_pitch,
        "pitch_type_avg": pitch_avg,
        "pitch_type_xwoba": pitch_xwoba,
        "pitch_type_matchup_confidence": pitch_match_confidence,
        "batter_quality": quality,
        "model_breakdown": model_breakdown_rows(features, weights),
    }


def compute_rbi_probability(
    batter: dict[str, Any],
    pitcher: dict[str, Any],
    game_context: dict[str, Any],
    team_context: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    lineup_spot = int(safe_float(batter.get("lineup_spot"), 5) or 5)
    primary_pitch = infer_primary_pitch_type(pitcher)
    quality = batter_quality_profile(batter, pitcher.get("hand"))
    pitch_avg = batter_pitch_split_stat(batter, primary_pitch, "avg")
    pitch_match_confidence = 0.82 if pitch_avg is not None else 0.35
    projected_tb = safe_float(batter.get("total_bases_projected"), (safe_float(batter.get("slg25"), 0.420) or 0.420) * 90.0) or 37.8
    hr = safe_float(batter.get("hr25"), 12.0) or 12.0
    estimated_rbi = (projected_tb / 4.0) + hr
    team_obp = safe_float(team_context.get("obp"), 0.320) or 0.320
    pitcher_contact_allowed = pitcher_allowed_value(pitcher, "hard_hit_allowed", ("hardhit_allowed", "hardHit"), 39.0) or 39.0
    pitcher_barrel_allowed = pitcher_allowed_value(pitcher, "barrel_allowed", ("barrel",), 8.0) or 8.0
    features = {
        "ops_score": clamp(((safe_float(batter.get("ops25"), 0.720) or 0.720) - 0.600) / 0.400, 0.0, 1.0),
        "barrel_score": clamp((safe_float(batter.get("barrel"), 7.5) or 7.5) / 25.0, 0.0, 1.0),
        "slugging_score": clamp(((safe_float(batter.get("slg25"), 0.420) or 0.420) - 0.300) / 0.300, 0.0, 1.0),
        "rbi_opportunity": clamp((estimated_rbi - 30.0) / 90.0, 0.0, 1.0),
        "rbi_spot_bonus": 1.0 if 3 <= lineup_spot <= 5 else (0.75 if lineup_spot <= 2 else 0.82),
        "team_obp": clamp((team_obp - 0.280) / 0.090, 0.0, 1.0),
        "team_ops": clamp(((safe_float(team_context.get("ops"), 0.720) or 0.720) - 0.650) / 0.200, 0.0, 1.0),
        "avg_risp": clamp(((safe_float(batter.get("avg_risp"), safe_float(batter.get("avg25"), 0.250)) or 0.250) - 0.200) / 0.200, 0.0, 1.0),
        "rbi_per_pa": clamp((safe_float(batter.get("rbi_pa"), 0.12) or 0.12) / 0.25, 0.0, 1.0),
        "pitcher_era": clamp((1.0 / ((safe_float(pitcher.get("era"), 4.0) or 4.0) + 0.5) - 0.10) / 0.30, 0.0, 1.0),
        "pitcher_hr9": clamp(((safe_float(pitcher.get("hr9"), 1.0) or 1.0) - 0.5) / 1.5, 0.0, 1.0),
        "pitcher_contact_allowed": clamp((pitcher_contact_allowed - 20.0) / 40.0, 0.0, 1.0),
        "pitcher_barrel_allowed": clamp((pitcher_barrel_allowed - 4.0) / 12.0, 0.0, 1.0),
        "pitch_type_contact": clamp(((safe_float(pitch_avg, safe_float(batter.get("avg25"), 0.250)) or 0.250) - 0.200) / 0.150, 0.0, 1.0),
        "team_sb_threat": clamp((safe_float(team_context.get("sb_threat"), 0.5) or 0.5), 0.0, 1.0),
        "batter_quality": clamp(((safe_float(quality.get("value"), 0.320) or 0.320) - 0.220) / 0.220, 0.0, 1.0),
        "batter_quality_confidence": clamp((safe_float(quality.get("confidence"), 0.5) or 0.5), 0.0, 1.0),
        "pitch_type_matchup_confidence": pitch_match_confidence,
    }
    weights = {
        "ops_score": 0.15,
        "barrel_score": 0.12,
        "slugging_score": 0.10,
        "rbi_opportunity": 0.10,
        "rbi_spot_bonus": 0.08,
        "team_obp": 0.10,
        "team_ops": 0.08,
        "avg_risp": 0.08,
        "rbi_per_pa": 0.07,
        "pitcher_era": 0.06,
        "pitcher_hr9": 0.04,
        "pitcher_contact_allowed": 0.04,
        "pitcher_barrel_allowed": 0.05,
        "pitch_type_contact": 0.05,
        "team_sb_threat": 0.02,
        "batter_quality": 0.08,
        "batter_quality_confidence": 0.04,
        "pitch_type_matchup_confidence": 0.02,
    }
    raw_prob = sum(features[key] * weight for key, weight in weights.items())
    return clamp(raw_prob, 0.03, 0.45), {
        "features": features,
        "weights": weights,
        "estimated_rbi_base": round(estimated_rbi, 2),
        "primary_pitch": primary_pitch,
        "pitch_type_avg": pitch_avg,
        "pitch_type_matchup_confidence": pitch_match_confidence,
        "batter_quality": quality,
        "model_breakdown": model_breakdown_rows(features, weights),
    }


def apply_correlation_caps(selected_bets: list[dict[str, Any]], bankroll: float) -> list[dict[str, Any]]:
    team_exposure: dict[str, float] = defaultdict(float)
    for bet in selected_bets:
        if bet.get("type") in {"ML", "HITS", "RBI", "HR"}:
            team = normalize_team(bet.get("team"))
            if team:
                team_exposure[team] += safe_float(bet.get("stake_pct"), 0.0) or 0.0

    for bet in selected_bets:
        team = normalize_team(bet.get("team"))
        if not team:
            continue
        exposure = team_exposure.get(team, 0.0)
        if exposure > 0.05:
            reduction = 0.05 / exposure
            bet["stake_pct"] = round((safe_float(bet.get("stake_pct"), 0.0) or 0.0) * reduction, 6)
            bet["stake"] = round(bankroll * (safe_float(bet.get("stake_pct"), 0.0) or 0.0), 2)
            bet["correlation_capped"] = True
    return selected_bets


def diversify_prop_candidates(
    candidates: list[dict[str, Any]],
    top_n: int,
    *,
    max_per_game: int = 2,
    max_per_team: int = 2,
) -> list[dict[str, Any]]:
    if top_n <= 0:
        return []
    selected: list[dict[str, Any]] = []
    game_counts: dict[str, int] = defaultdict(int)
    team_counts: dict[str, int] = defaultdict(int)

    for row in candidates:
        game_key = str(row.get("game_pk") or row.get("game") or "")
        team_key = normalize_team(row.get("team"))
        if game_key and game_counts[game_key] >= max_per_game:
            continue
        if team_key and team_counts[team_key] >= max_per_team:
            continue
        selected.append(row)
        if game_key:
            game_counts[game_key] += 1
        if team_key:
            team_counts[team_key] += 1
        if len(selected) >= top_n:
            return selected

    for row in candidates:
        if row in selected:
            continue
        selected.append(row)
        if len(selected) >= top_n:
            break
    return selected


def strikeout_surface_score(
    pitcher: dict[str, Any] | None,
    opponent_team_info: dict[str, Any],
    opponent_lineup_context: dict[str, Any],
) -> tuple[float, float]:
    pitcher = pitcher or {}
    k9 = safe_float(pitcher.get("k9"), 8.2) or 8.2
    _k_pct_raw = safe_float(pitcher.get("kPct"), safe_float(pitcher.get("kpct"), 22.0)) or 22.0
    k_pct = _k_pct_raw * 100.0 if _k_pct_raw < 1.0 else _k_pct_raw  # normalise decimal→pct
    _opp_k_raw = safe_float(opponent_team_info.get("kPct"), safe_float(opponent_team_info.get("teamKPct"), 22.0)) or 22.0
    opponent_k_pct = _opp_k_raw * 100.0 if _opp_k_raw < 1.0 else _opp_k_raw
    lineup_penalty = (safe_float(opponent_lineup_context.get("top3_woba"), 0.320) or 0.320) - 0.320
    primary_pitch = infer_primary_pitch_type(pitcher)
    lineup_whiff = lineup_pitch_whiff_rate(opponent_lineup_context, primary_pitch)
    projected_ks = round((k9 / 9.0) * (6.0 - (lineup_penalty * 2.0)), 1)
    if lineup_whiff is not None:
        projected_ks += round((lineup_whiff - 0.24) * 3.5, 1)
    score = 56.0
    score += z_score(k9, 8.2, 1.8) * 12.0
    score += z_score(k_pct, 22.0, 5.0) * 11.0
    score += z_score(opponent_k_pct, 22.0, 3.0) * 9.0
    score -= lineup_penalty * 70.0
    if lineup_whiff is not None:
        score += (lineup_whiff - 0.24) * 55.0
    return clamp(score, 5.0, 95.0), max(projected_ks, 2.5)


def nrfi_surface_score(
    away_starter: dict[str, Any] | None,
    home_starter: dict[str, Any] | None,
    away_lineup_context: dict[str, Any],
    home_lineup_context: dict[str, Any],
    park_factor: float,
) -> float:
    away_starter_rating = starter_rating(away_starter)
    home_starter_rating = starter_rating(home_starter)
    top3_woba = (
        (safe_float(away_lineup_context.get("top3_woba"), 0.320) or 0.320)
        + (safe_float(home_lineup_context.get("top3_woba"), 0.320) or 0.320)
    ) / 2.0
    score = 57.0
    score += away_starter_rating * 11.0
    score += home_starter_rating * 11.0
    score -= ((top3_woba - 0.320) * 95.0)
    score -= ((park_factor - 100.0) * 0.20)
    score += starter_contact_suppression(away_starter) * 7.5
    score += starter_contact_suppression(home_starter) * 7.5
    return clamp(score, 5.0, 95.0)


def bvp_rows(
    lineup_players: list[dict[str, Any]],
    pitcher: dict[str, Any] | None,
    pitcher_name: str | None,
    pitcher_hand: str | None,
) -> list[dict[str, Any]]:
    rows = []
    for player in lineup_players[:3]:
        rows.append(bvp_or_pitch_mix_row(player, pitcher, pitcher_name, pitcher_hand))
    return rows


def build_game_model_surfaces(
    game: dict[str, Any],
    teams: dict[str, Any],
    away_context: dict[str, Any],
    home_context: dict[str, Any],
    away_pitcher: dict[str, Any] | None,
    home_pitcher: dict[str, Any] | None,
    park_factor: int,
    indexes: dict[str, Any] | None = None,
    no_hr_artifact: dict[str, Any] | None = None,
) -> dict[str, Any]:
    away = normalize_team(game.get("away"))
    home = normalize_team(game.get("home"))
    away_team_info = teams.get(away, {})
    home_team_info = teams.get(home, {})

    nrfi_score = nrfi_surface_score(away_pitcher, home_pitcher, away_context, home_context, park_factor)
    nrfi_features = extract_nrfi_prop_features(away_pitcher, home_pitcher, away_context, home_context, park_factor, nrfi_score)
    nrfi_prob = predict_prop_model_probability("nrfi", nrfi_features, NRFI_PROP_FEATURE_COLUMNS, calibrated_probability(nrfi_score, "nrfi"))

    strikeout_rows = []
    for side, pitcher, opponent, opponent_info, opponent_context in (
        ("away", away_pitcher, home, home_team_info, home_context),
        ("home", home_pitcher, away, away_team_info, away_context),
    ):
        k_score, projected_ks = strikeout_surface_score(pitcher, opponent_info, opponent_context)
        k_features = extract_k_prop_features(pitcher, opponent_info, opponent_context, k_score, projected_ks)
        # Statcast pitcher metrics for display + model feature
        p_barrel = safe_float((pitcher or {}).get("barrel"), safe_float((pitcher or {}).get("barrelPct"), 8.0)) or 8.0
        p_hard   = safe_float((pitcher or {}).get("hardHit"), safe_float((pitcher or {}).get("hardHitAllowed"), 38.0)) or 38.0
        p_ev     = safe_float((pitcher or {}).get("avgExitVelo"), safe_float((pitcher or {}).get("avgEV"), 88.5)) or 88.5
        k_features["pitcher_sc_barrel_pct"] = clamp(p_barrel / 30.0, 0.0, 1.0)
        k_features["pitcher_sc_ev95_pct"]   = clamp(p_hard  / 65.0, 0.0, 1.0)
        # Lineup Statcast (average of top-3 opponents)
        opp_players = (opponent_context.get("players") or [])[:3]
        lineup_barrel = (sum(safe_float(p.get("barrel"), safe_float(p.get("barrelPct"), 7.5)) or 7.5 for p in opp_players) / max(len(opp_players), 1)) if opp_players else 7.5
        lineup_hard   = (sum(safe_float(p.get("hardHit"), 38.0) or 38.0 for p in opp_players) / max(len(opp_players), 1)) if opp_players else 38.0
        k_features["lineup_sc_barrel_pct"] = clamp(lineup_barrel / 30.0, 0.0, 1.0)
        k_features["lineup_sc_ev95_pct"]   = clamp(lineup_hard  / 65.0, 0.0, 1.0)
        strikeout_rows.append(
            {
                "side": side,
                "pitcher": (pitcher or {}).get("name"),
                "team": away if side == "away" else home,
                "opponent": opponent,
                "game_pk": game.get("gamePk"),
                "game": f"{away}@{home}",
                "score": round(k_score, 1),
                "calibrated_prob": predict_prop_model_probability("k", k_features, K_PROP_FEATURE_COLUMNS, calibrated_probability(k_score, "k")),
                "projected_strikeouts": projected_ks,
                "proj_ks": projected_ks,
                "k9": safe_float((pitcher or {}).get("k9"), 8.2),
                "k_pct": safe_float((pitcher or {}).get("kPct"), safe_float((pitcher or {}).get("kpct"), 22.0)),
                "opp_k_pct": safe_float(opponent_info.get("kPct"), 22.0),
                "barrel_pct": round(p_barrel, 1),
                "avg_ev":     round(p_ev, 1),
                "hard_hit_pct": round(p_hard, 1),
                "model_features": k_features,
            }
        )

    hr_candidates = []
    for team_key, context, pitcher_hand in (
        ("away", away_context, str((home_pitcher or {}).get("hand") or "").upper()),
        ("home", home_context, str((away_pitcher or {}).get("hand") or "").upper()),
    ):
        opposing_pitcher = home_pitcher if team_key == "away" else away_pitcher
        pitcher_vulnerability = pitcher_hr_vulnerability_score(opposing_pitcher)
        for player in (context.get("players") or [])[:3]:
            raw_score = clamp(
                (
                    50.0
                    + (hitter_projection(player, pitcher_hand) * 14.0)
                    + (pitcher_vulnerability * 5.5)
                    + ((park_factor - 100.0) * 0.20)
                ),
                5.0,
                95.0,
            )
            hr_candidates.append(
                {
                    "player": player.get("name"),
                    "team": normalize_team(player.get("team")),
                    "score": round(raw_score, 1),
                    "calibrated_prob": calibrated_probability(raw_score, "hr"),
                    "ops": safe_float(player.get("ops25"), safe_float(player.get("ops"), 0.720)),
                }
            )

    hr_candidates.sort(key=lambda row: row["calibrated_prob"], reverse=True)
    no_hr_prob = None
    no_hr_features = {}
    if indexes is not None:
        no_hr_prob, no_hr_features = predict_no_hr_probability(
            game,
            indexes,
            home_win_prob=None,
            artifact=no_hr_artifact,
        )
    return {
        "nrfi": {
            "score": round(nrfi_score, 1),
            "calibrated_prob": nrfi_prob,
            "away_top3_woba": away_context.get("top3_woba"),
            "home_top3_woba": home_context.get("top3_woba"),
            "model_features": nrfi_features,
        },
        "no_hr": {
            "score": round((safe_float(no_hr_prob, 0.0) or 0.0) * 100.0, 1),
            "probability": no_hr_prob,
            "calibrated_prob": no_hr_prob,
            "model_features": no_hr_features,
        },
        "strikeouts": strikeout_rows,
        "hr_candidates": hr_candidates[:6],
    }


def build_model_only_value_rows(evaluated: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    model_rows = []
    for record in evaluated:
        probability = safe_float(record.get("prob"), 0.0) or 0.0
        if probability <= 0.5:
            continue
        edge = max(0.0, probability - 0.5)
        model_rows.append(
            {
                **record,
                "bookmaker": record.get("bookmaker") or "Model only",
                "market_odds": record.get("market_odds"),
                "fd_odds": record.get("fd_odds"),
                "dk_odds": record.get("dk_odds"),
                "implied_prob": record.get("implied_prob"),
                "no_vig_prob": record.get("no_vig_prob"),
                "edge": record.get("edge") if record.get("edge") is not None else edge,
                "ev_pct": record.get("ev_pct"),
                "kelly_pct": record.get("kelly_pct", 0.0),
                "bet_size": record.get("bet_size", 0.0),
                "confidence": record.get("confidence") or confidence_label(edge, probability),
                "is_value_bet": True,
                "detail": {
                    **(record.get("detail") or {}),
                    "market_status": "model_only_fallback",
                },
            }
        )
    model_rows.sort(
        key=lambda item: (
            safe_float(item.get("edge"), 0.0) or 0.0,
            safe_float(item.get("prob"), 0.0) or 0.0,
        ),
        reverse=True,
    )
    return model_rows[:limit]


def build_export_games(
    data: dict[str, Any],
    indexes: dict[str, Any],
    value_signals: list[dict[str, Any]],
    hr_props: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    teams = indexes["teams"]
    no_hr_artifact = load_no_hr_model()
    value_map: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    hr_map: dict[Any, list[dict[str, Any]]] = defaultdict(list)

    for bet in value_signals:
        value_map[bet.get("game_pk") or bet.get("game")].append(bet)
    for prop in hr_props:
        hr_map[prop.get("game_pk") or prop.get("game")].append(prop)

    export_games = []
    for game in data.get("games") or []:
        away = normalize_team(game.get("away"))
        home = normalize_team(game.get("home"))
        away_pitcher = get_pitcher(game.get("awaySP"), indexes)
        home_pitcher = get_pitcher(game.get("homeSP"), indexes)
        away_hand = str(away_pitcher.get("hand") or "").upper()
        home_hand = str(home_pitcher.get("hand") or "").upper()

        away_lineup_context = lineup_quality_context(game, "away", away, home_hand, indexes)
        home_lineup_context = lineup_quality_context(game, "home", home, away_hand, indexes)
        away_lineup_payload = {
            "status": away_lineup_context["status"],
            "lineup": away_lineup_context["lineup"],
            "bench": away_lineup_context["bench"],
            "players": away_lineup_context["players"],
        }
        home_lineup_payload = {
            "status": home_lineup_context["status"],
            "lineup": home_lineup_context["lineup"],
            "bench": home_lineup_context["bench"],
            "players": home_lineup_context["players"],
        }
        venue = venue_context(game)
        game_key = game.get("gamePk") or f"{away}@{home}"
        game_date = str(game.get("gameDate") or data.get("scheduleDate") or datetime.now().strftime("%Y-%m-%d"))
        away_team_info = teams.get(away, {})
        home_team_info = teams.get(home, {})
        away_bullpen_context = fetch_bullpen_context(away, game_date, away_team_info)
        home_bullpen_context = fetch_bullpen_context(home, game_date, home_team_info)
        model_surfaces = build_game_model_surfaces(
            game=game,
            teams=teams,
            away_context=away_lineup_context,
            home_context=home_lineup_context,
            away_pitcher=away_pitcher,
            home_pitcher=home_pitcher,
            park_factor=venue["parkFactor"],
            indexes=indexes,
            no_hr_artifact=no_hr_artifact,
        )

        selected_hr = sorted(
            hr_map.get(game_key, []) or hr_map.get(f"{away}@{home}", []),
            key=lambda item: safe_float(item.get("edge"), -999.0) or -999.0,
            reverse=True,
        )
        selected_value = sorted(
            value_map.get(game_key, []) or value_map.get(f"{away}@{home}", []),
            key=lambda item: safe_float(item.get("edge"), -999.0) or -999.0,
            reverse=True,
        )

        export_games.append(
            {
                **game,
                **venue,
                "parkFactor": venue["parkFactor"],
                "away": away,
                "home": home,
                # Canonical full-name aliases for UI rendering
                "away_team": game.get("awayName") or game.get("away_team") or away,
                "home_team": game.get("homeName") or game.get("home_team") or home,
                # Full roster export for Scout Intelligence UI
                "away_roster": [
                    p for p in indexes.get("players_by_team", {}).get(away, [])
                ],
                "home_roster": [
                    p for p in indexes.get("players_by_team", {}).get(home, [])
                ],
                "away_pitcher_full": away_pitcher,
                "home_pitcher_full": home_pitcher,
                "away_team_stats": away_team_info,
                "home_team_stats": home_team_info,
                "awaySPObj": away_pitcher,
                "homeSPObj": home_pitcher,
                "value_signals": selected_value,
                "hr_props": selected_hr,
                "lineup_status": {
                    away: get_lineup_status(game, "away", indexes),
                    home: get_lineup_status(game, "home", indexes),
                },
                "lineupConfirmed": away_lineup_payload["status"] == "confirmed" and home_lineup_payload["status"] == "confirmed",
                "projected_lineup": {
                    away: away_lineup_payload["lineup"],
                    home: home_lineup_payload["lineup"],
                },
                "bench_bats": {
                    away: away_lineup_payload["bench"],
                    home: home_lineup_payload["bench"],
                },
                "lineup_quality": {
                    away: {
                        "status": away_lineup_context["status"],
                        "top3_woba": away_lineup_context["top3_woba"],
                        "top5_names": away_lineup_context["names"],
                    },
                    home: {
                        "status": home_lineup_context["status"],
                        "top3_woba": home_lineup_context["top3_woba"],
                        "top5_names": home_lineup_context["names"],
                    },
                },
                "bvp_data": {
                    "batter_vs_pitcher": (
                        bvp_rows(away_lineup_payload["players"], home_pitcher, game.get("homeSP"), home_hand)
                        + bvp_rows(home_lineup_payload["players"], away_pitcher, game.get("awaySP"), away_hand)
                    ),
                },
                "player_form": {
                    "batters": [
                        batter_form_payload(player)
                        for player in (away_lineup_payload["players"][:3] + home_lineup_payload["players"][:3])
                    ],
                    "pitchers": [
                        pitcher_form_payload(away_pitcher, game.get("awaySP")),
                        pitcher_form_payload(home_pitcher, game.get("homeSP")),
                    ],
                },
                "recent_form": {
                    "batters": [
                        batter_form_payload(player)
                        for player in (away_lineup_payload["players"][:3] + home_lineup_payload["players"][:3])
                    ],
                    "pitchers": [
                        pitcher_form_payload(away_pitcher, game.get("awaySP")),
                        pitcher_form_payload(home_pitcher, game.get("homeSP")),
                    ],
                },
                "bullpen_strength": {
                    away: bullpen_strength_payload(away_team_info),
                    home: bullpen_strength_payload(home_team_info),
                },
                "bullpen_context": {
                    away: away_bullpen_context,
                    home: home_bullpen_context,
                },
                "model_surfaces": model_surfaces,
                "no_hr_prob": (model_surfaces.get("no_hr") or {}).get("probability"),
                "calibrated_no_hr_prob": (model_surfaces.get("no_hr") or {}).get("calibrated_prob"),
                "no_hr_reason": build_no_hr_reasoning({
                    "detail": {
                        "features": (model_surfaces.get("no_hr") or {}).get("model_features") or {}
                    }
                }) or (
                    "strong suppression"
                    if (safe_float((model_surfaces.get("no_hr") or {}).get("probability"), 0.0) or 0.0) >= 0.20
                    else "balanced suppression"
                ),
            }
        )

    return export_games


def bullpen_rating(team_info: dict[str, Any]) -> float:
    era = safe_float(team_info.get("bullpenERA7"), safe_float(team_info.get("teamERA"), 4.20))
    fip = safe_float(team_info.get("teamFIP"), era)
    whip = safe_float(team_info.get("teamWHIP"), 1.30)
    ip7 = safe_float(team_info.get("bullpenIP7"), 24.0)

    score = 0.0
    score += -0.38 * z_score(era, 4.20, 0.55)
    score += -0.22 * z_score(fip, 4.15, 0.50)
    score += -0.16 * z_score(whip, 1.30, 0.08)
    score += -0.10 * z_score(ip7, 24.0, 7.0)
    return score


def parse_streak(streak: Any) -> float:
    text = str(streak or "").upper().strip()
    if len(text) < 2:
        return 0.0
    direction = 1.0 if text[0] == "W" else -1.0 if text[0] == "L" else 0.0
    count = safe_float(text[1:], 0.0) or 0.0
    return direction * min(count, 6.0)


def recent_form_rating(team_abbr: str, team_info: dict[str, Any], indexes: dict[str, Any]) -> float:
    players = indexes["players_by_team"].get(team_abbr, [])
    recent_hits = sum(safe_float(player.get("recentHits"), 0.0) or 0.0 for player in players)
    recent_hr = sum(safe_float(player.get("recentHR"), 0.0) or 0.0 for player in players)
    recent_rbi = sum(safe_float(player.get("recentRBI"), 0.0) or 0.0 for player in players)
    notable_count = sum(1 for player in players if player.get("notable"))

    ops7 = safe_float(team_info.get("ops7"), safe_float(team_info.get("recentOps7")))
    woba7 = safe_float(team_info.get("woba7"), safe_float(team_info.get("recentWOBA7")))
    era7 = safe_float(team_info.get("era7"), safe_float(team_info.get("recentEra7")))
    run_diff7 = safe_float(team_info.get("runDiff7"), 0.0)
    streak = parse_streak(team_info.get("strk"))

    score = 0.0
    score += 0.18 * z_score(ops7, 0.710, 0.060)
    score += 0.12 * z_score(woba7, 0.320, 0.035)
    score += -0.12 * z_score(era7, 4.20, 0.80)
    score += 0.10 * z_score(run_diff7, 0.0, 8.0)
    score += 0.03 * clamp(recent_hits / 12.0, 0.0, 2.0)
    score += 0.05 * clamp(recent_hr / 4.0, 0.0, 2.0)
    score += 0.03 * clamp(recent_rbi / 10.0, 0.0, 2.0)
    score += 0.02 * clamp(notable_count / 3.0, 0.0, 2.0)
    score += 0.025 * streak
    return score


def team_strength(team_info: dict[str, Any]) -> float:
    ops = safe_float(team_info.get("ops"), 0.710)
    wrc_plus = safe_float(team_info.get("wrcPlus"), 100.0)
    pct = safe_float(team_info.get("pct"), 0.500)
    run_diff = safe_float(team_info.get("runDiff"), 0.0)

    score = 0.0
    score += 0.34 * z_score(ops, 0.710, 0.040)
    score += 0.20 * z_score(wrc_plus, 100.0, 15.0)
    score += 0.22 * z_score(pct, 0.500, 0.080)
    score += 0.16 * z_score(run_diff, 0.0, 45.0)
    return score


def team_split_strength(team_info: dict[str, Any], pitcher_hand: str | None) -> float:
    hand = (pitcher_hand or "").upper()
    if hand == "L":
        ops = safe_float(team_info.get("opsVsLHP"))
    elif hand == "R":
        ops = safe_float(team_info.get("opsVsRHP"))
    else:
        ops = None
    return 0.28 * z_score(ops, 0.710, 0.045)


def get_pitcher(name: str | None, indexes: dict[str, Any]) -> dict[str, Any]:
    if not name:
        return {}
    key = str(name).strip().lower()
    result = indexes["pitchers_by_name"].get(key, {})
    if result:
        return result
    # Accent-stripped fallback (e.g. "Eury Pérez" → "eury perez")
    import unicodedata
    stripped = unicodedata.normalize("NFD", key)
    stripped = "".join(c for c in stripped if unicodedata.category(c) != "Mn")
    if stripped != key:
        result = indexes["pitchers_by_name"].get(stripped, {})
        if result:
            return result
    # Last-name-only fallback
    parts = key.split()
    if len(parts) >= 2:
        last = parts[-1]
        for k, v in indexes["pitchers_by_name"].items():
            if k.split()[-1] == last if k.split() else False:
                return v
    return {}


def load_trained_model(path: Path | None = None) -> dict[str, Any] | None:
    resolved_path = resolve_artifact_path(path or MODEL_PATH, "DS_ML_MODEL_PATH")
    if not resolved_path.exists():
        return None
    try:
        # Models are saved via joblib; _load_pkl tries joblib first, then pickle.
        # (Plain pickle.load fails on joblib artifacts → silently fell back to the
        #  naive 0.5±starter formula, leaving the trained model unused.)
        artifact = _load_pkl(resolved_path)
        if isinstance(artifact, dict) and artifact.get("model") is not None:
            return artifact
    except Exception:
        return None
    return None


_RECENT_WR_CACHE: dict[str, float] | None = None


def recent_winrates(window: int = 15) -> dict[str, float]:
    """Per-team recent win rate (0-1) over the last `window` completed games.
    Matches the historical_games home/away_recent_strength definition (rolling win
    rate). The live path served recent_form_rating()'s z-score (~0-centered) instead,
    a scale mismatch vs training. Cached per process; read-only DB query."""
    global _RECENT_WR_CACHE
    if _RECENT_WR_CACHE is not None:
        return _RECENT_WR_CACHE
    from collections import defaultdict, deque
    rates: dict[str, float] = {}
    try:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute(
            "SELECT home_team, away_team, result_home_win FROM historical_games "
            "WHERE result_home_win IS NOT NULL ORDER BY date, game_pk"
        ).fetchall()
        conn.close()
        hist: dict[str, Any] = defaultdict(lambda: deque(maxlen=window))
        for h, a, res in rows:
            H = normalize_team(h); A = normalize_team(a)
            if H: hist[H].append(int(res))
            if A: hist[A].append(1 - int(res))
        rates = {t: (sum(d) / len(d) if d else 0.5) for t, d in hist.items()}
    except Exception as exc:
        logger.warning("recent_winrates() failed (%s) — recent_strength falls back to 0.5", exc)
    _RECENT_WR_CACHE = rates
    return rates


def team_winrate(team_info: dict[str, Any]) -> float:
    """Win rate (0-1). Matches the historical_games home/away_team_strength definition
    (rolling win rate, avg ~0.50). team_strength() returns a z-score AND the live team
    object lacks ops/wrcPlus/pct (only w/l), so the feature was 0.0 for every team —
    a train/serve skew that flattened the moneyline. Use w/l, fall back to pct then 0.5."""
    info = team_info or {}
    w = safe_float(info.get("w"))
    l = safe_float(info.get("l"))
    if w is not None and l is not None and (w + l) > 0:
        return clamp(w / (w + l), 0.0, 1.0)
    pct = safe_float(info.get("pct"))
    return clamp(pct, 0.0, 1.0) if pct is not None else 0.5


def build_model(indexes: dict[str, Any], trained_artifact: dict[str, Any] | None = None):
    def model(game: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        home = normalize_team(game.get("home"))
        away = normalize_team(game.get("away"))
        teams = indexes["teams"]

        home_team = teams.get(home, {})
        away_team = teams.get(away, {})

        home_sp = get_pitcher(game.get("homeSP"), indexes)
        away_sp = get_pitcher(game.get("awaySP"), indexes)

        away_hand = str(away_sp.get("hand") or "").upper()
        home_hand = str(home_sp.get("hand") or "").upper()

        home_lineup_context = lineup_quality_context(game, "home", home, away_hand, indexes)
        away_lineup_context = lineup_quality_context(game, "away", away, home_hand, indexes)
        home_lineup_score = home_lineup_context["score"]
        away_lineup_score = away_lineup_context["score"]
        home_lineup_names = home_lineup_context["names"]
        away_lineup_names = away_lineup_context["names"]
        home_split_score = team_split_strength(home_team, away_hand)
        away_split_score = team_split_strength(away_team, home_hand)
        home_team_score = team_strength(home_team)
        away_team_score = team_strength(away_team)
        # Train/serve fix: feed actual win rate (0-1) — the scale the model trained on —
        # instead of team_strength()'s z-score (which was 0.0 live for every team).
        home_team_wr = team_winrate(home_team)
        away_team_wr = team_winrate(away_team)
        home_starter_score = starter_rating(home_sp)
        away_starter_score = starter_rating(away_sp)
        home_bullpen_score = bullpen_rating(home_team)
        away_bullpen_score = bullpen_rating(away_team)
        home_bullpen_fatigue = bullpen_fatigue_from_game(game, home)
        away_bullpen_fatigue = bullpen_fatigue_from_game(game, away)
        home_recent_score = recent_form_rating(home, home_team, indexes)
        away_recent_score = recent_form_rating(away, away_team, indexes)
        # Train/serve fix: feed recent WIN RATE (0-1, matches training) into the feature
        # instead of recent_form_rating()'s z-score.
        _rwr = recent_winrates()
        home_recent_wr = _rwr.get(home, 0.5)
        away_recent_wr = _rwr.get(away, 0.5)
        umpire_rating = extract_umpire_rating(game)
        catcher_abs_score = extract_catcher_abs_score(game, parse_game_season(game))
        home_pitcher_contact = pitcher_contact_quality_score(home_sp)
        away_pitcher_contact = pitcher_contact_quality_score(away_sp)
        home_pitch_matchup = lineup_pitch_matchup_score(game, "home", home, away_sp, indexes, stat="xwoba")
        away_pitch_matchup = lineup_pitch_matchup_score(game, "away", away, home_sp, indexes, stat="xwoba")

        home_total = 0.0
        away_total = 0.0

        home_total += 0.78 * (home_team_wr - 0.5)
        away_total += 0.78 * (away_team_wr - 0.5)
        home_total += 0.96 * home_starter_score
        away_total += 0.96 * away_starter_score
        home_total += 0.72 * home_lineup_score
        away_total += 0.72 * away_lineup_score
        home_total += 0.22 * home_pitch_matchup
        away_total += 0.22 * away_pitch_matchup
        home_total += 0.52 * home_bullpen_score
        away_total += 0.52 * away_bullpen_score
        home_total -= 0.10 * away_pitcher_contact
        away_total -= 0.10 * home_pitcher_contact
        home_total -= 0.08 * home_bullpen_fatigue
        away_total -= 0.08 * away_bullpen_fatigue
        home_total += 0.30 * home_recent_score
        away_total += 0.30 * away_recent_score
        home_total += 0.36 * home_split_score
        away_total += 0.36 * away_split_score
        home_total += 0.08 * (umpire_rating - 0.5)
        away_total -= 0.08 * (umpire_rating - 0.5)

        home_field = 0.18
        matchup_score = home_total - away_total + home_field
        features = build_ml_feature_vector(
            home_team_strength=home_team_wr,
            away_team_strength=away_team_wr,
            home_starter_strength=home_starter_score,
            away_starter_strength=away_starter_score,
            home_pitcher_contact_quality=home_pitcher_contact,
            away_pitcher_contact_quality=away_pitcher_contact,
            home_lineup_strength=home_lineup_score,
            away_lineup_strength=away_lineup_score,
            home_pitch_matchup=home_pitch_matchup,
            away_pitch_matchup=away_pitch_matchup,
            home_bullpen_strength=home_bullpen_score,
            away_bullpen_strength=away_bullpen_score,
            home_bullpen_fatigue=home_bullpen_fatigue,
            away_bullpen_fatigue=away_bullpen_fatigue,
            home_recent_strength=home_recent_wr,
            away_recent_strength=away_recent_wr,
            home_split_strength=home_split_score,
            away_split_strength=away_split_score,
            home_pitcher_barrel_allowed=pitcher_allowed_feature_value(home_sp, "barrel_allowed"),
            away_pitcher_barrel_allowed=pitcher_allowed_feature_value(away_sp, "barrel_allowed"),
            home_pitcher_hard_hit_allowed=pitcher_allowed_feature_value(home_sp, "hard_hit_allowed"),
            away_pitcher_hard_hit_allowed=pitcher_allowed_feature_value(away_sp, "hard_hit_allowed"),
            home_pitcher_avg_ev_allowed=pitcher_allowed_feature_value(home_sp, "avg_ev_allowed"),
            away_pitcher_avg_ev_allowed=pitcher_allowed_feature_value(away_sp, "avg_ev_allowed"),
            home_pitcher_hr_per_pa=pitcher_hr_per_pa(home_sp),
            away_pitcher_hr_per_pa=pitcher_hr_per_pa(away_sp),
            home_pitcher_whiff_rate_allowed=pitcher_allowed_feature_value(home_sp, "whiff_rate_allowed"),
            away_pitcher_whiff_rate_allowed=pitcher_allowed_feature_value(away_sp, "whiff_rate_allowed"),
            home_field_advantage=home_field,
            umpire_rating=umpire_rating,
            catcher_abs_score=catcher_abs_score,
        )
        features["home_top3_lineup_woba"] = round(home_lineup_context["top3_woba"], 6)
        features["away_top3_lineup_woba"] = round(away_lineup_context["top3_woba"], 6)

        if trained_artifact:
            try:
                feature_names = trained_artifact.get("feature_names") or ML_FEATURE_COLUMNS
                if pd is not None:
                    vector = feature_frame_from_rows([features], feature_names, ML_NEUTRAL_DEFAULTS)
                else:
                    vector = [[features.get(name, 0.0) for name in feature_names]]
                probability = float(trained_artifact["model"].predict_proba(vector)[0][1])
            except Exception:
                probability = clamp(0.5 + (0.02 * (home_starter_score - away_starter_score)), 0.05, 0.95)
        else:
            probability = clamp(0.5 + (0.02 * (home_starter_score - away_starter_score)), 0.05, 0.95)

        details = {
            "features": features,
            "home_components": {
                "team": round(home_team_wr, 4),
                "starter": round(home_starter_score, 4),
                "pitcher_contact": round(home_pitcher_contact, 4),
                "lineup": round(home_lineup_score, 4),
                "pitch_matchup": round(home_pitch_matchup, 4),
                "bullpen": round(home_bullpen_score, 4),
                "bullpen_fatigue": round(home_bullpen_fatigue, 4),
                "recent": round(home_recent_score, 4),
                "split": round(home_split_score, 4),
            },
            "away_components": {
                "team": round(away_team_wr, 4),
                "starter": round(away_starter_score, 4),
                "pitcher_contact": round(away_pitcher_contact, 4),
                "lineup": round(away_lineup_score, 4),
                "pitch_matchup": round(away_pitch_matchup, 4),
                "bullpen": round(away_bullpen_score, 4),
                "bullpen_fatigue": round(away_bullpen_fatigue, 4),
                "recent": round(away_recent_score, 4),
                "split": round(away_split_score, 4),
            },
            "home_top5": home_lineup_names,
            "away_top5": away_lineup_names,
            "home_top3_lineup_woba": round(home_lineup_context["top3_woba"], 4),
            "away_top3_lineup_woba": round(away_lineup_context["top3_woba"], 4),
            "home_field": home_field,
            "umpire_rating": round(umpire_rating, 4),
            "model_type": "trained_logistic" if trained_artifact else "deterministic_scoring",
        }
        return round(probability, 4), details

    return model


def should_include_event(event: dict[str, Any], target_date: str) -> bool:
    commence = str(event.get("commence_time") or "")
    if not commence:
        return True
    try:
        when = datetime.fromisoformat(commence.replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return True
    return when.strftime("%Y-%m-%d") == target_date


def best_line(lines: dict[str, Any], side: str) -> float | None:
    best = None
    for book_data in lines.values():
        price = safe_float(book_data.get(f"{side}_odds"))
        if price is None:
            continue
        if best is None or price > best:
            best = price
    return best


def parse_odds_events(events: list[dict[str, Any]], target_date: str) -> dict[tuple[str, str], dict[str, Any]]:
    parsed: dict[tuple[str, str], dict[str, Any]] = {}
    for event in events:
        if not should_include_event(event, target_date):
            continue

        away = normalize_team(event.get("away_team"))
        home = normalize_team(event.get("home_team"))
        if not away or not home:
            continue

        books: dict[str, dict[str, Any]] = {}
        for bookmaker in event.get("bookmakers") or []:
            key = bookmaker.get("key")
            if key not in BOOKMAKERS:
                continue

            h2h_market = next(
                (market for market in bookmaker.get("markets") or [] if market.get("key") == "h2h"),
                None,
            )
            if not h2h_market:
                continue

            away_odds = None
            home_odds = None
            for outcome in h2h_market.get("outcomes") or []:
                outcome_team = normalize_team(outcome.get("name"))
                price = safe_float(outcome.get("price"))
                if outcome_team == away:
                    away_odds = price
                elif outcome_team == home:
                    home_odds = price

            if away_odds is None or home_odds is None:
                continue

            vig_free = remove_vig(away_odds, home_odds)
            books[key] = {
                "away_odds": away_odds,
                "home_odds": home_odds,
                "away_implied": vig_free["away_implied"],
                "home_implied": vig_free["home_implied"],
                "away_no_vig": vig_free["away_no_vig"],
                "home_no_vig": vig_free["home_no_vig"],
                "hold": vig_free["hold"],
            }

        if not books:
            continue

        parsed[(away, home)] = {
            "away": away,
            "home": home,
            "commence_time": event.get("commence_time"),
            "books": books,
            "away_best_odds": best_line(books, "away"),
            "home_best_odds": best_line(books, "home"),
            "raw": event,
        }
    return parsed


def fetch_odds(date_str: str, odds_file: Path | None) -> tuple[dict[tuple[str, str], dict[str, Any]], str]:
    if odds_file:
        raw = json.loads(odds_file.read_text(encoding="utf-8"))
        events = raw.get("data") if isinstance(raw, dict) else raw
        if not isinstance(events, list):
            raise ValueError(f"Odds file {odds_file} must contain a list or {{\"data\": [...]}} payload")
        return parse_odds_events(events, date_str), f"file:{odds_file.name}"

    if load_dotenv:
        load_dotenv()

    try:
        lookup, source = fetch_game_moneyline_odds(target_date=date_str, bookmakers=BOOKMAKERS)
    except Exception as exc:
        return {}, f"fetch_failed:{exc}"

    return lookup, source


def resolve_hr_market_source(args: argparse.Namespace) -> str:
    primary_source = args.hr_odds_file or DEFAULT_HR_ODDS_PATH
    try:
        if primary_source and Path(primary_source).exists():
            payload = json.loads(Path(primary_source).read_text(encoding="utf-8"))
            return str(payload.get("source") or "none")
    except (OSError, json.JSONDecodeError):
        pass
    return "none"


def ensure_schema(connection: sqlite3.Connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            game TEXT,
            game_pk INTEGER,
            type TEXT,
            title TEXT,
            subtitle TEXT,
            team TEXT,
            opponent TEXT,
            side TEXT,
            prob REAL,
            score REAL,
            fair_odds REAL,
            market_odds REAL,
            fd_odds REAL,
            dk_odds REAL,
            away_odds REAL,
            home_odds REAL,
            implied_prob REAL,
            no_vig_prob REAL,
            edge_pct REAL,
            ev_pct REAL,
            confidence TEXT,
            bookmaker TEXT,
            kelly_pct REAL,
            bet_size REAL,
            is_value_bet INTEGER DEFAULT 0,
            engine TEXT,
            detail TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS market_odds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            game_pk INTEGER,
            game TEXT NOT NULL,
            away_team TEXT NOT NULL,
            home_team TEXT NOT NULL,
            away_fd_odds REAL,
            home_fd_odds REAL,
            away_dk_odds REAL,
            home_dk_odds REAL,
            away_best_odds REAL,
            home_best_odds REAL,
            away_best_no_vig REAL,
            home_best_no_vig REAL,
            source TEXT,
            raw_json TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS market_odds_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            game_pk INTEGER,
            game TEXT NOT NULL,
            away_team TEXT NOT NULL,
            home_team TEXT NOT NULL,
            away_best_odds REAL,
            home_best_odds REAL,
            away_best_no_vig REAL,
            home_best_no_vig REAL,
            source TEXT,
            captured_at TEXT DEFAULT (datetime('now'))
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS bets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            game_pk INTEGER,
            game TEXT NOT NULL,
            team TEXT NOT NULL,
            opponent TEXT,
            side TEXT,
            type TEXT NOT NULL,
            prediction_id INTEGER,
            rank INTEGER,
            selected INTEGER DEFAULT 0,
            placed_at TEXT DEFAULT (datetime('now')),
            commence_time TEXT,
            sportsbook TEXT,
            bet_odds REAL,
            closing_odds REAL,
            fair_odds REAL,
            model_prob REAL,
            market_prob REAL,
            no_vig_prob REAL,
            edge_pct REAL,
            ev_pct REAL,
            kelly_pct REAL,
            stake_pct REAL,
            stake_amount REAL,
            bankroll_before REAL,
            bankroll_after REAL,
            pnl REAL,
            result TEXT,
            settled INTEGER DEFAULT 0,
            clv_american REAL,
            clv_pct REAL,
            engine TEXT,
            detail TEXT,
            created_at TEXT DEFAULT (datetime('now')),
            UNIQUE(date, game, team, type, engine)
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS bankroll_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            snapshot_at TEXT DEFAULT (datetime('now')),
            date TEXT,
            bankroll REAL,
            settled_bets INTEGER,
            total_pnl REAL,
            roi_pct REAL,
            win_rate REAL,
            avg_edge_pct REAL,
            avg_clv_pct REAL,
            engine TEXT
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS historical_games (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_pk INTEGER,
            date TEXT NOT NULL,
            home_team TEXT,
            away_team TEXT,
            result_home_win INTEGER,
            hr_count INTEGER,
            no_hr INTEGER,
            closing_odds_home REAL,
            closing_odds_away REAL,
            closing_implied_home REAL,
            closing_implied_away REAL,
            model_prob_home REAL,
            away_pitcher_hr_per_pa REAL,
            home_pitcher_hr_per_pa REAL,
            away_pitcher_barrel_allowed REAL,
            home_pitcher_barrel_allowed REAL,
            away_pitcher_hard_hit_allowed REAL,
            home_pitcher_hard_hit_allowed REAL,
            away_pitcher_avg_ev_allowed REAL,
            home_pitcher_avg_ev_allowed REAL,
            away_pitcher_whiff_rate_allowed REAL,
            home_pitcher_whiff_rate_allowed REAL,
            away_lineup_power REAL,
            home_lineup_power REAL,
            away_pitch_type_avg REAL,
            home_pitch_type_avg REAL,
            away_pitch_type_xwoba REAL,
            home_pitch_type_xwoba REAL,
            away_pitch_matchup REAL,
            home_pitch_matchup REAL,
            away_pitcher_flyball_rate REAL,
            home_pitcher_flyball_rate REAL,
            away_pitcher_kpct REAL,
            home_pitcher_kpct REAL,
            away_team_kpct REAL,
            home_team_kpct REAL,
            away_team_hr_per_pa REAL,
            home_team_hr_per_pa REAL,
            away_team_hr_allowed_per_pa REAL,
            home_team_hr_allowed_per_pa REAL,
            away_pitcher_recent_hr9 REAL,
            home_pitcher_recent_hr9 REAL,
            away_team_lhb_count REAL,
            home_team_lhb_count REAL,
            away_team_rhb_count REAL,
            home_team_rhb_count REAL,
            away_batter_ops_vs_hand REAL,
            home_batter_ops_vs_hand REAL,
            away_batter_ops_vs_hand_pa REAL,
            home_batter_ops_vs_hand_pa REAL,
            away_pitcher_hr9_vs_hand REAL,
            home_pitcher_hr9_vs_hand REAL,
            away_pitcher_hr9_vs_hand_bf REAL,
            home_pitcher_hr9_vs_hand_bf REAL,
            away_starter_days_rest REAL,
            home_starter_days_rest REAL,
            away_starter_last_pitch_count REAL,
            home_starter_last_pitch_count REAL,
            away_starter_innings_last_30d REAL,
            home_starter_innings_last_30d REAL,
            away_bullpen_era REAL,
            home_bullpen_era REAL,
            away_bullpen_fip REAL,
            home_bullpen_fip REAL,
            away_bullpen_k9 REAL,
            home_bullpen_k9 REAL,
            away_bullpen_hr9 REAL,
            home_bullpen_hr9 REAL,
            away_bullpen_whip REAL,
            home_bullpen_whip REAL,
            away_bullpen_barrel_allowed REAL,
            home_bullpen_barrel_allowed REAL,
            away_missing_top_power_bat_1 INTEGER,
            home_missing_top_power_bat_1 INTEGER,
            away_missing_top_power_bat_count INTEGER,
            home_missing_top_power_bat_count INTEGER,
            away_missing_primary_starter_flag INTEGER,
            home_missing_primary_starter_flag INTEGER,
            away_lineup_power_rolling REAL,
            home_lineup_power_rolling REAL,
            umpire_hr_rate REAL,
            catcher_hr_suppression REAL,
            wind_speed_out REAL,
            temperature_f REAL,
            humidity REAL,
            precipitation REAL,
            game_temperature REAL,
            park_factor_hand REAL,
            weather_boost REAL,
            bullpen_fatigue_away REAL,
            bullpen_fatigue_home REAL,
            total_runs_line REAL,
            home_win_prob REAL,
            is_night_game REAL,
            is_dome REAL,
            is_playoff REAL,
            home_team_strength REAL,
            away_team_strength REAL,
            home_starter_strength REAL,
            away_starter_strength REAL,
            home_pitcher_contact_quality REAL,
            away_pitcher_contact_quality REAL,
            home_lineup_strength REAL,
            away_lineup_strength REAL,
            home_bullpen_strength REAL,
            away_bullpen_strength REAL,
            home_bullpen_fatigue REAL,
            away_bullpen_fatigue REAL,
            home_recent_strength REAL,
            away_recent_strength REAL,
            home_split_strength REAL,
            away_split_strength REAL,
            home_field_advantage REAL,
            umpire_rating REAL,
            catcher_abs_score REAL,
            is_abs REAL,
            engine TEXT,
            created_at TEXT DEFAULT (datetime('now')),
            UNIQUE(game_pk, date, engine)
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS clv_summary (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            avg_clv REAL,
            positive_clv_rate REAL,
            rolling_7_day_clv REAL,
            engine TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER,
            correct INTEGER,
            actual_value TEXT,
            live_status TEXT,
            graded_at TEXT,
            FOREIGN KEY(prediction_id) REFERENCES predictions(id)
        )
        """
    )

    add_columns_if_missing(
        connection,
        "predictions",
        {
            "game": "TEXT",
            "title": "TEXT",
            "subtitle": "TEXT",
            "team": "TEXT",
            "opponent": "TEXT",
            "side": "TEXT",
            "fair_odds": "REAL",
            "market_odds": "REAL",
            "fd_odds": "REAL",
            "dk_odds": "REAL",
            "away_odds": "REAL",
            "home_odds": "REAL",
            "implied_prob": "REAL",
            "no_vig_prob": "REAL",
            "edge_pct": "REAL",
            "ev_pct": "REAL",
            "confidence": "TEXT",
            "bookmaker": "TEXT",
            "kelly_pct": "REAL",
            "bet_size": "REAL",
            "is_value_bet": "INTEGER DEFAULT 0",
            "engine": "TEXT",
            "detail": "TEXT",
            "created_at": "TEXT",
        },
    )

    add_columns_if_missing(
        connection,
        "results",
        {
            "actual_value": "TEXT",
            "live_status": "TEXT",
            "graded_at": "TEXT",
        },
    )

    connection.execute("CREATE INDEX IF NOT EXISTS idx_predictions_date ON predictions(date)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_predictions_game_pk ON predictions(game_pk)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_market_odds_date ON market_odds(date)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_market_odds_snapshots_date ON market_odds_snapshots(date)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_bets_date ON bets(date)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_bets_game_pk ON bets(game_pk)")
    connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_results_prediction_unique ON results(prediction_id)")
    add_columns_if_missing(connection, "historical_games", {
        "umpire_rating": "REAL",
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
        "home_pitch_matchup": "REAL",
        "away_pitch_matchup": "REAL",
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
        "catcher_abs_score": "REAL",
        "is_abs": "REAL",
    })
    connection.execute("CREATE INDEX IF NOT EXISTS idx_historical_games_date ON historical_games(date)")
    connection.commit()


def add_columns_if_missing(connection: sqlite3.Connection, table: str, columns: dict[str, str]):
    existing = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
    for name, sql_type in columns.items():
        if name not in existing:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")


def select_best_book(
    model_prob: float,
    market: dict[str, Any] | None,
    side: str,
    bankroll: float,
    kelly_fraction_value: float,
) -> dict[str, Any]:
    default = {
        "bookmaker": None,
        "odds": None,
        "implied_prob": None,
        "no_vig_prob": None,
        "edge": None,
        "ev_pct": None,
        "kelly_pct": 0.0,
        "bet_size": 0.0,
        "away_odds": None,
        "home_odds": None,
        "fd_odds": None,
        "dk_odds": None,
    }
    if not market:
        return default

    best_choice = None
    for bookmaker, prices in market.get("books", {}).items():
        offered_odds = prices.get(f"{side}_odds")
        no_vig_prob = prices.get(f"{side}_no_vig")
        implied_prob = prices.get(f"{side}_implied")
        if offered_odds is None or no_vig_prob is None:
            continue

        edge = model_prob - no_vig_prob
        ev_pct = expected_value(model_prob, offered_odds)
        kelly_pct = fractional_kelly(model_prob, offered_odds, kelly_fraction_value)
        bet_size = bankroll * kelly_pct

        choice = {
            "bookmaker": bookmaker,
            "odds": offered_odds,
            "implied_prob": implied_prob,
            "no_vig_prob": no_vig_prob,
            "edge": edge,
            "ev_pct": ev_pct,
            "kelly_pct": kelly_pct,
            "bet_size": bet_size,
            "away_odds": prices.get("away_odds"),
            "home_odds": prices.get("home_odds"),
            "fd_odds": market.get("books", {}).get("fanduel", {}).get(f"{side}_odds"),
            "dk_odds": market.get("books", {}).get("draftkings", {}).get(f"{side}_odds"),
        }

        if best_choice is None:
            best_choice = choice
            continue

        current_edge = choice["edge"] if choice["edge"] is not None else -999
        best_edge = best_choice["edge"] if best_choice["edge"] is not None else -999
        current_ev = choice["ev_pct"] if choice["ev_pct"] is not None else -999
        best_ev = best_choice["ev_pct"] if best_choice["ev_pct"] is not None else -999
        if (current_edge, current_ev, choice["odds"] or -999) > (best_edge, best_ev, best_choice["odds"] or -999):
            best_choice = choice

    return best_choice or default


_CONF_BUCKET_MIN_N = 30  # below this per-bucket count, observed rates are noise — use the prior


def _observed_confidence_buckets(db_path: Path | None = None) -> dict[str, dict[str, float]] | None:
    """Observed ML hit-rate by edge bucket, from graded predictions — but ONLY returned for
    buckets with a meaningful sample (n>=_CONF_BUCKET_MIN_N). Returns None when there isn't
    enough graded history anywhere, so callers fall back to the threshold prior. This keeps
    'HIGH confidence' meaning *historically validated*, never a small-sample mirage."""
    path = db_path or DB_PATH
    try:
        conn = sqlite3.connect(path)
        rows = conn.execute(
            "SELECT p.edge_pct, r.correct FROM predictions p JOIN results r ON r.prediction_id=p.id "
            "WHERE p.type='ML' AND r.correct IS NOT NULL AND p.edge_pct IS NOT NULL"
        ).fetchall()
        conn.close()
    except Exception:
        return None
    agg: dict[str, list[int]] = {"high": [0, 0], "medium": [0, 0]}
    for edge_pct, correct in rows:
        e = float(edge_pct or 0.0)
        if e >= 0.08:
            tier = "high"
        elif e >= 0.05:
            tier = "medium"
        else:
            continue
        agg[tier][0] += int(correct)
        agg[tier][1] += 1
    out: dict[str, dict[str, float]] = {}
    for tier, (wins, n) in agg.items():
        if n >= _CONF_BUCKET_MIN_N:
            out[tier] = {"rate": wins / n, "n": n}
    return out or None


def confidence_label(edge: float | None, probability: float) -> str:
    """Confidence tier. Prior is threshold-based (edge + model prob); when enough graded
    history exists for a bucket, it is DEMOTED if the observed hit-rate doesn't support the
    tier (a bet must clear ~52.4% — the -110 break-even — to earn HIGH). Never promoted on
    thin data. Conservative by construction."""
    if edge is None:
        return "LOW"
    # Threshold prior
    if edge >= 0.08 and probability >= 0.57:
        prior = "HIGH"
    elif edge >= 0.05 and probability >= 0.54:
        prior = "MEDIUM"
    else:
        prior = "LOW"
    # Honest demotion using observed rates, only where the sample is large enough.
    observed = _observed_confidence_buckets()
    if observed:
        if prior == "HIGH":
            hi = observed.get("high")
            if hi and hi["rate"] < 0.524:  # didn't beat the -110 break-even historically
                return "MEDIUM"
        if prior in ("HIGH", "MEDIUM"):
            md = observed.get("medium")
            if md and md["rate"] < 0.50:
                return "LOW"
    return prior


def evaluate_games(
    games: list[dict[str, Any]],
    model,
    odds_lookup: dict[tuple[str, str], dict[str, Any]],
    bankroll: float,
    kelly_fraction_value: float,
    min_edge: float,
    min_probability: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    evaluated: list[dict[str, Any]] = []
    value_signals: list[dict[str, Any]] = []

    for game in games:
        game_pk = game.get("gamePk")
        away = normalize_team(game.get("away"))
        home = normalize_team(game.get("home"))
        if not away or not home:
            continue

        home_prob, model_details = model(game)
        away_prob = round(1.0 - home_prob, 4)
        market = odds_lookup.get((away, home))

        home_market = select_best_book(home_prob, market, "home", bankroll, kelly_fraction_value)
        away_market = select_best_book(away_prob, market, "away", bankroll, kelly_fraction_value)

        for side, team, opponent, probability, market_info in (
            ("away", away, home, away_prob, away_market),
            ("home", home, away, home_prob, home_market),
        ):
            fair_odds = prob_to_american(probability)
            edge = market_info["edge"]
            is_value_bet = bool(
                edge is not None
                and market_info["ev_pct"] is not None
                and edge > min_edge
                and probability > min_probability
                and market_info["ev_pct"] > 0
            )

            record = {
                "date": game.get("gameDate"),
                "game_pk": game_pk,
                "game": f"{away}@{home}",
                "away": away,
                "home": home,
                "team": team,
                "opponent": opponent,
                "side": side,
                "prob": probability,
                "score": round(probability * 100.0, 2),
                "fair_odds": fair_odds,
                "market_odds": market_info["odds"],
                "fd_odds": market_info["fd_odds"],
                "dk_odds": market_info["dk_odds"],
                "away_odds": market_info["away_odds"],
                "home_odds": market_info["home_odds"],
                "implied_prob": market_info["implied_prob"],
                "no_vig_prob": market_info["no_vig_prob"],
                "edge": edge,
                "ev_pct": market_info["ev_pct"],
                "bookmaker": market_info["bookmaker"],
                "kelly_pct": market_info["kelly_pct"],
                "bet_size": market_info["bet_size"],
                "confidence": confidence_label(edge, probability),
                "is_value_bet": is_value_bet,
                "title": f"{team} ML",
                "subtitle": f"{away} @ {home}",
                "detail": {
                    "model": model_details,
                    "market_books": market.get("books") if market else {},
                    "commence_time": market.get("commence_time") if market else game.get("gameTime"),
                    "status": game.get("status"),
                    "home_score": game.get("homeScore"),
                    "away_score": game.get("awayScore"),
                },
            }
            record["reasoning"] = build_value_reasoning(record)
            record["detail"]["reasoning"] = record["reasoning"]
            record["drivers"] = build_pick_drivers(record)
            evaluated.append(record)
            if is_value_bet:
                value_signals.append(record)

    value_signals.sort(
        key=lambda item: (
            item["edge"] if item["edge"] is not None else -999,
            item["ev_pct"] if item["ev_pct"] is not None else -999,
            item["prob"],
        ),
        reverse=True,
    )
    return evaluated, value_signals


def persist_market_odds(
    connection: sqlite3.Connection,
    date_str: str,
    games: list[dict[str, Any]],
    odds_lookup: dict[tuple[str, str], dict[str, Any]],
    source: str,
):
    connection.execute("DELETE FROM market_odds WHERE date = ?", (date_str,))

    game_pk_by_matchup = {
        (normalize_team(game.get("away")), normalize_team(game.get("home"))): game.get("gamePk")
        for game in games
    }

    for (away, home), market in odds_lookup.items():
        fd = market.get("books", {}).get("fanduel", {})
        dk = market.get("books", {}).get("draftkings", {})
        best_no_vig = remove_vig(market.get("away_best_odds"), market.get("home_best_odds"))

        connection.execute(
            """
            INSERT INTO market_odds (
                date, game_pk, game, away_team, home_team,
                away_fd_odds, home_fd_odds, away_dk_odds, home_dk_odds,
                away_best_odds, home_best_odds, away_best_no_vig, home_best_no_vig,
                source, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                date_str,
                game_pk_by_matchup.get((away, home)),
                f"{away}@{home}",
                away,
                home,
                fd.get("away_odds"),
                fd.get("home_odds"),
                dk.get("away_odds"),
                dk.get("home_odds"),
                market.get("away_best_odds"),
                market.get("home_best_odds"),
                best_no_vig.get("away_no_vig"),
                best_no_vig.get("home_no_vig"),
                source,
                json.dumps(market.get("raw"), ensure_ascii=True),
            ),
        )

        connection.execute(
            """
            INSERT INTO market_odds_snapshots (
                date, game_pk, game, away_team, home_team,
                away_best_odds, home_best_odds, away_best_no_vig, home_best_no_vig, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                date_str,
                game_pk_by_matchup.get((away, home)),
                f"{away}@{home}",
                away,
                home,
                market.get("away_best_odds"),
                market.get("home_best_odds"),
                best_no_vig.get("away_no_vig"),
                best_no_vig.get("home_no_vig"),
                source,
            ),
        )


def persist_predictions(connection: sqlite3.Connection, date_str: str, records: list[dict[str, Any]]):
    connection.execute(
        "DELETE FROM predictions WHERE date = ? AND type = 'ML' AND (engine = ? OR engine IS NULL)",
        (date_str, ENGINE_NAME),
    )

    for record in records:
        connection.execute(
            """
            INSERT INTO predictions (
                date, game, game_pk, type, title, subtitle, team, opponent, side,
                prob, score, fair_odds, market_odds, fd_odds, dk_odds, away_odds, home_odds,
                implied_prob, no_vig_prob, edge_pct, ev_pct, confidence, bookmaker,
                kelly_pct, bet_size, is_value_bet, engine, detail
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                date_str,
                record["game"],
                record["game_pk"],
                "ML",
                record["title"],
                record["subtitle"],
                record["team"],
                record["opponent"],
                record["side"],
                record["prob"],
                record["score"],
                record["fair_odds"],
                record["market_odds"],
                record["fd_odds"],
                record["dk_odds"],
                record["away_odds"],
                record["home_odds"],
                record["implied_prob"],
                record["no_vig_prob"],
                record["edge"],
                record["ev_pct"],
                record["confidence"],
                record["bookmaker"],
                record["kelly_pct"],
                record["bet_size"],
                1 if record["is_value_bet"] else 0,
                ENGINE_NAME,
                json.dumps(record["detail"], ensure_ascii=True),
            ),
        )


def select_top_bets(
    value_signals: list[dict[str, Any]],
    top_n: int,
    bankroll: float,
    max_bet_pct: float,
    confidence_mult: float,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for rank, record in enumerate(value_signals[:top_n], start=1):
        bet = dict(record)
        base_kelly = safe_float(bet.get("kelly_pct"), 0.0) or 0.0
        stake_pct = clamp(base_kelly * confidence_mult, 0.0, max_bet_pct)
        bet["kelly_pct_capped"] = stake_pct
        bet["confidence_multiplier"] = confidence_mult
        bet["bet_size"] = bankroll * stake_pct
        bet["rank"] = rank
        bet["selected"] = True
        selected.append(bet)
    return selected


def refresh_prediction_ids(connection: sqlite3.Connection, date_str: str, records: list[dict[str, Any]]):
    rows = connection.execute(
        """
        SELECT id, game, team, type
        FROM predictions
        WHERE date = ? AND type = 'ML' AND engine = ?
        """,
        (date_str, ENGINE_NAME),
    ).fetchall()
    row_map = {(row[1], row[2], row[3]): row[0] for row in rows}
    for record in records:
        record["prediction_id"] = row_map.get((record["game"], record["team"], "ML"))


def persist_auxiliary_prop_predictions(
    connection: sqlite3.Connection,
    date_str: str,
    data: dict[str, Any],
    indexes: dict[str, Any],
    hit_props: list[dict[str, Any]],
    rbi_props: list[dict[str, Any]],
    hr_props: list[dict[str, Any]] | None = None,
) -> None:
    connection.execute(
        "DELETE FROM predictions WHERE date = ? AND type IN ('HITS', 'RBI', 'K', 'NRFI', 'HR') AND (engine = ? OR engine IS NULL)",
        (date_str, ENGINE_NAME),
    )

    def insert_prediction(row: dict[str, Any]) -> None:
        connection.execute(
            """
            INSERT INTO predictions (
                date, game, game_pk, type, title, subtitle, team, opponent, side,
                prob, score, fair_odds, market_odds, implied_prob, edge_pct, ev_pct,
                confidence, bookmaker, kelly_pct, bet_size, is_value_bet, engine, detail
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                date_str,
                row.get("game"),
                row.get("game_pk"),
                row.get("type"),
                row.get("title"),
                row.get("subtitle"),
                row.get("team"),
                row.get("opponent"),
                row.get("side"),
                row.get("prob"),
                row.get("score"),
                row.get("fair_odds"),
                row.get("market_odds"),
                row.get("implied_prob"),
                row.get("edge"),
                row.get("ev_pct"),
                row.get("confidence"),
                row.get("bookmaker"),
                row.get("kelly_pct"),
                row.get("bet_size"),
                0,
                ENGINE_NAME,
                json.dumps(row.get("detail") or {}, ensure_ascii=True),
            ),
        )

    for prop in hit_props:
        insert_prediction(
            {
                "type": "HITS",
                "game": prop.get("game"),
                "game_pk": prop.get("game_pk"),
                "title": prop.get("title"),
                "subtitle": f"Model {fmt_pct(prop.get('model_prob'))}",
                "team": prop.get("team"),
                "opponent": prop.get("opponent"),
                "side": "over",
                "prob": prop.get("model_prob"),
                "score": int(round((safe_float(prop.get("model_prob"), 0.0) or 0.0) * 100)),
                "market_odds": prop.get("best_odds"),
                "implied_prob": prop.get("implied_prob"),
                "edge": prop.get("edge"),
                "ev_pct": prop.get("ev_pct"),
                "confidence": "MODEL",
                "bookmaker": prop.get("best_book"),
                "kelly_pct": prop.get("stake_pct"),
                "bet_size": prop.get("stake"),
                "detail": prop.get("detail"),
            }
        )

    for prop in rbi_props:
        insert_prediction(
            {
                "type": "RBI",
                "game": prop.get("game"),
                "game_pk": prop.get("game_pk"),
                "title": prop.get("title"),
                "subtitle": f"Model {fmt_pct(prop.get('model_prob'))}",
                "team": prop.get("team"),
                "opponent": prop.get("opponent"),
                "side": "over",
                "prob": prop.get("model_prob"),
                "score": int(round((safe_float(prop.get("model_prob"), 0.0) or 0.0) * 100)),
                "market_odds": prop.get("best_odds"),
                "implied_prob": prop.get("implied_prob"),
                "edge": prop.get("edge"),
                "ev_pct": prop.get("ev_pct"),
                "confidence": "MODEL",
                "bookmaker": prop.get("best_book"),
                "kelly_pct": prop.get("stake_pct"),
                "bet_size": prop.get("stake"),
                "detail": prop.get("detail"),
            }
        )

    teams = indexes["teams"]
    for game in data.get("games") or []:
        away = normalize_team(game.get("away"))
        home = normalize_team(game.get("home"))
        away_pitcher = get_pitcher(game.get("awaySP"), indexes)
        home_pitcher = get_pitcher(game.get("homeSP"), indexes)
        away_context = lineup_quality_context(game, "away", away, str(home_pitcher.get("hand") or "").upper(), indexes)
        home_context = lineup_quality_context(game, "home", home, str(away_pitcher.get("hand") or "").upper(), indexes)
        surfaces = build_game_model_surfaces(
            game=game,
            teams=teams,
            away_context=away_context,
            home_context=home_context,
            away_pitcher=away_pitcher,
            home_pitcher=home_pitcher,
            park_factor=safe_float(game.get("parkFactor"), 100.0) or 100.0,
        )
        nrfi = surfaces.get("nrfi") or {}
        insert_prediction(
            {
                "type": "NRFI",
                "game": f"{away}@{home}",
                "game_pk": game.get("gamePk"),
                "title": f"NRFI {away}@{home}",
                "subtitle": f"Model {fmt_pct(nrfi.get('calibrated_prob'))}",
                "team": home,
                "opponent": away,
                "side": "nrfi",
                "prob": nrfi.get("calibrated_prob"),
                "score": int(round((safe_float(nrfi.get("score"), 0.0) or 0.0))),
                "confidence": "MODEL",
                "detail": nrfi,
            }
        )
        for row in surfaces.get("strikeouts") or []:
            insert_prediction(
                {
                    "type": "K",
                    "game": f"{away}@{home}",
                    "game_pk": game.get("gamePk"),
                    "title": f"{row.get('pitcher')} Strikeouts",
                    "subtitle": f"Proj {row.get('projected_strikeouts')} K",
                    "team": away if row.get("side") == "away" else home,
                    "opponent": row.get("opponent"),
                    "side": "over",
                    "prob": row.get("calibrated_prob"),
                    "score": int(round((safe_float(row.get("score"), 0.0) or 0.0))),
                    "confidence": "MODEL",
                    "detail": row,
                }
            )

    # HR props — save with full model_features JSON so grader can rebuild hr_dataset
    for prop in (hr_props or []):
        insert_prediction(
            {
                "type": "HR",
                "game": prop.get("game"),
                "game_pk": prop.get("game_pk"),
                "title": f"{prop.get('player')} to Hit HR",
                "subtitle": f"Model {fmt_pct(prop.get('model_prob'))}",
                "team": prop.get("team"),
                "opponent": prop.get("opponent"),
                "side": "over",
                "prob": prop.get("model_prob"),
                "score": int(round(clamp(
                    ((safe_float((prop.get("detail") or {}).get("batter_power_score"), 0.0) or 0.0) + 1.5) / 3.0 * 100,
                    0, 100
                ))),
                "implied_prob": prop.get("implied_prob"),
                "edge": prop.get("edge"),
                "bookmaker": prop.get("best_book") or prop.get("sportsbook"),
                "confidence": "MODEL",
                # detail as dict so grader can extract model_features
                "detail": prop.get("detail") or {},
            }
        )


def upsert_bets(
    connection: sqlite3.Connection,
    date_str: str,
    selected_bets: list[dict[str, Any]],
    bankroll: float,
):
    connection.execute(
        "UPDATE bets SET selected = 0 WHERE date = ? AND type = 'ML' AND engine = ?",
        (date_str, ENGINE_NAME),
    )

    for bet in selected_bets:
        commence_time = bet.get("detail", {}).get("commence_time")
        detail_json = json.dumps(bet.get("detail", {}), ensure_ascii=True)
        connection.execute(
            """
            INSERT INTO bets (
                date, game_pk, game, team, opponent, side, type, prediction_id,
                rank, selected, commence_time, sportsbook, bet_odds, closing_odds,
                fair_odds, model_prob, market_prob, no_vig_prob, edge_pct, ev_pct,
                kelly_pct, stake_pct, stake_amount, bankroll_before, engine, detail
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(date, game, team, type, engine) DO UPDATE SET
                prediction_id = excluded.prediction_id,
                rank = excluded.rank,
                selected = 1,
                commence_time = COALESCE(bets.commence_time, excluded.commence_time),
                sportsbook = excluded.sportsbook,
                fair_odds = excluded.fair_odds,
                model_prob = excluded.model_prob,
                market_prob = excluded.market_prob,
                no_vig_prob = excluded.no_vig_prob,
                edge_pct = excluded.edge_pct,
                ev_pct = excluded.ev_pct,
                kelly_pct = excluded.kelly_pct,
                stake_pct = excluded.stake_pct,
                stake_amount = excluded.stake_amount,
                bankroll_before = excluded.bankroll_before,
                detail = excluded.detail,
                closing_odds = CASE
                    WHEN bets.settled = 1 AND bets.closing_odds IS NOT NULL THEN bets.closing_odds
                    ELSE excluded.closing_odds
                END
            """,
            (
                date_str,
                bet["game_pk"],
                bet["game"],
                bet["team"],
                bet["opponent"],
                bet["side"],
                "ML",
                bet.get("prediction_id"),
                bet["rank"],
                commence_time,
                bet.get("bookmaker"),
                bet.get("market_odds"),
                bet.get("market_odds"),
                bet.get("fair_odds"),
                bet.get("prob"),
                bet.get("implied_prob"),
                bet.get("no_vig_prob"),
                bet.get("edge"),
                bet.get("ev_pct"),
                bet.get("kelly_pct_capped"),
                bet.get("kelly_pct_capped"),
                bet.get("bet_size"),
                bankroll,
                ENGINE_NAME,
                detail_json,
            ),
        )


def apply_correlated_hr_stake_caps(
    connection: sqlite3.Connection,
    date_str: str,
    selected_bets: list[dict[str, Any]],
    hr_props_payload: dict[str, Any],
) -> dict[str, Any]:
    selected_teams = {normalize_team(bet.get("team")) for bet in selected_bets if bet.get("team")}
    if not selected_teams:
        return hr_props_payload

    team_counts: dict[str, int] = defaultdict(int)
    for prop in hr_props_payload.get("selected_props", []) or []:
        team = normalize_team(prop.get("team"))
        if team not in selected_teams:
            continue

        team_counts[team] += 1
        reduction_multiplier = 0.60 if team_counts[team] == 1 else max(0.40, 0.60 - (0.10 * (team_counts[team] - 1)))
        original_stake = safe_float(prop.get("stake"), 0.0) or 0.0
        original_stake_pct = safe_float(prop.get("stake_pct"), safe_float(prop.get("stake_pct"), 0.0)) or 0.0
        adjusted_stake = round(original_stake * reduction_multiplier, 2)
        adjusted_stake_pct = round(original_stake_pct * reduction_multiplier, 6)

        prop["stake"] = adjusted_stake
        prop["stake_pct"] = adjusted_stake_pct
        prop["correlation_adjustment"] = {
            "applied": True,
            "reason": f"{team} ML also selected",
            "original_stake": original_stake,
            "original_stake_pct": original_stake_pct,
            "multiplier": reduction_multiplier,
        }
        detail = prop.get("detail") or {}
        if isinstance(detail, dict):
            detail.setdefault("risk_management", {})
            detail["risk_management"]["correlation_cap"] = prop["correlation_adjustment"]
            prop["detail"] = detail

        detail_json = json.dumps(prop.get("detail") or {}, ensure_ascii=True)
        connection.execute(
            """
            UPDATE hr_bets
            SET stake = ?, stake_pct = ?, detail = ?
            WHERE date = ? AND player = ? AND engine = ?
              AND ((game_pk IS NULL AND ? IS NULL) OR game_pk = ?)
            """,
            (
                adjusted_stake,
                adjusted_stake_pct,
                detail_json,
                date_str,
                prop.get("player"),
                "hr_props_engine_v1",
                prop.get("game_pk"),
                prop.get("game_pk"),
            ),
        )

    return hr_props_payload


def build_batter_prop_market_view(
    odds_sources: list[Any] | None = None,
    prop_types: tuple[str, ...] = ("batting_hits", "batting_RBI"),
    disagreement_threshold: float = 40.0,
) -> dict[tuple[str, int | None, str], dict[str, Any]]:
    odds_inputs = [source for source in (odds_sources or [DEFAULT_HR_ODDS_PATH]) if source]
    _, market_map = scan_hr_prop_market(odds_inputs, spread_threshold=disagreement_threshold)
    filtered = {}
    allowed = {prop.lower() for prop in prop_types}
    for (player_key, game_pk), market in market_map.items():
        prop_type = str(market.get("prop_type") or "").lower()
        if prop_type in allowed:
            filtered[(player_key, game_pk, prop_type)] = market
    for key, market in load_manual_prop_market().items():
        if key[2].lower() not in allowed:
            continue
        existing = filtered.get(key)
        if not existing:
            filtered[key] = market
            continue
        merged_books = dict(existing.get("books") or {})
        merged_entries = list(existing.get("entries") or [])
        for book_name, odds_info in (market.get("books") or {}).items():
            merged_books[book_name] = odds_info
        merged_entries.extend(market.get("entries") or [])
        best_odds = better_prop_odds(existing.get("best_odds"), market.get("best_odds"))
        best_books = list(dict.fromkeys([*(existing.get("best_books") or []), *(market.get("best_books") or [])]))
        filtered[key] = {
            **existing,
            "line": market.get("line") or existing.get("line") or 0.5,
            "best_odds": best_odds,
            "best_books": best_books,
            "books": merged_books,
            "entries": merged_entries,
            "manual": True,
        }
    return filtered


def prop_market_for_player(
    market_map: dict[tuple[str, int | None, str], dict[str, Any]],
    player_name: str,
    game_pk: int | None,
    prop_type: str,
) -> dict[str, Any] | None:
    player_key = str(player_name or "").strip().lower()
    return (
        market_map.get((player_key, game_pk, prop_type))
        or market_map.get((player_key, None, prop_type))
    )


def build_prop_candidate(
    *,
    prop_type: str,
    game: dict[str, Any],
    batter: dict[str, Any],
    pitcher: dict[str, Any],
    team_context: dict[str, Any],
    market: dict[str, Any] | None,
    bankroll: float,
    kelly_fraction: float,
    max_bet_pct: float,
    calibration_data: dict[str, Any],
) -> dict[str, Any] | None:
    market = market or {}
    model_only = not bool(market)
    line = safe_float(market.get("line"), 0.5)
    offered_odds = safe_float(market.get("best_odds"))
    implied_prob = american_to_implied(offered_odds) if offered_odds is not None else None
    if not model_only and implied_prob is None:
        return None

    lineup_spot = int(safe_float(batter.get("lineup_spot"), 5) or 5)
    batter = {**batter, "lineup_spot": lineup_spot}
    batter_quality = batter_quality_profile(batter, pitcher.get("hand"))
    game_context = {
        "park_hits_factor": 1.0 + ((safe_float(game.get("parkFactor"), 100.0) or 100.0) - 100.0) / 250.0,
        "park_factor": safe_float(game.get("parkFactor"), 100.0) or 100.0,
        "weather": game.get("weather") or {},
    }
    if prop_type == "batting_hits":
        model_prob_raw, meta = compute_hit_probability(batter, pitcher, game_context)
        meta["raw_model_prob"] = model_prob_raw
        model_features = extract_hits_prop_features(batter, pitcher, team_context, game_context, meta)
        has_prop_model = load_prop_ml_model("hits") is not None
        model_probability = predict_prop_model_probability("hits", model_features, HITS_PROP_FEATURE_COLUMNS, model_prob_raw)
        calibrated = model_probability if has_prop_model else calibrate_prop_probability(model_probability, "hits", calibration_data)
        title = f"{batter.get('name')} Over {line:.1f} Hits"
        prop_label = "HITS"
        context_rows = {
            "pitcher_hit_rate": round((safe_float(pitcher.get("hit_rate"), 0.240) or 0.240) * 100, 1),
            "platoon_advantage": str(batter.get("bats") or "").upper() != str(pitcher.get("hand") or "").upper(),
            "pitch_matchup": meta.get("primary_pitch"),
            "team_obp": safe_float(team_context.get("obp"), 0.320),
        }
    else:
        model_prob_raw, meta = compute_rbi_probability(batter, pitcher, game_context, team_context)
        meta["raw_model_prob"] = model_prob_raw
        model_features = extract_rbi_prop_features(batter, pitcher, team_context, game_context, meta)
        has_prop_model = load_prop_ml_model("rbi") is not None
        model_probability = predict_prop_model_probability("rbi", model_features, RBI_PROP_FEATURE_COLUMNS, model_prob_raw)
        calibrated = model_probability if has_prop_model else calibrate_prop_probability(model_probability, "rbi", calibration_data)
        title = f"{batter.get('name')} Over {line:.1f} RBI"
        prop_label = "RBI"
        context_rows = {
            "pitcher_hit_rate": round((safe_float(pitcher.get("hit_rate"), 0.240) or 0.240) * 100, 1),
            "platoon_advantage": str(batter.get("bats") or "").upper() != str(pitcher.get("hand") or "").upper(),
            "pitch_matchup": meta.get("primary_pitch") or infer_primary_pitch_type(pitcher),
            "team_obp": safe_float(team_context.get("obp"), 0.320),
        }

    edge = (calibrated - implied_prob) if implied_prob is not None else None
    ev_pct = expected_value(calibrated, offered_odds) if offered_odds is not None else None
    stake_pct = fractional_kelly(calibrated, offered_odds, kelly_fraction, cap=max_bet_pct) if offered_odds is not None else 0.0
    fd_odds = safe_float(((market.get("books") or {}).get("fanduel") or {}).get("odds"))
    dk_odds = safe_float(((market.get("books") or {}).get("draftkings") or {}).get("odds"))
    detail = {
        "model_breakdown": meta.get("model_breakdown"),
        "pitcher_hit_rate": context_rows["pitcher_hit_rate"],
        "platoon_advantage": context_rows["platoon_advantage"],
        "pitch_matchup": context_rows["pitch_matchup"],
        "form_7d": {
            "ops": safe_float(batter.get("ops_7d"), safe_float(batter.get("ops7"), safe_float(batter.get("rollingOPS"), safe_float(batter.get("ops25"), 0.720)))),
            "barrel": safe_float(batter.get("barrel_7d"), safe_float(batter.get("barrel"), 7.0)),
            "hard_hit": safe_float(batter.get("hard_hit_7d"), safe_float(batter.get("hardHit"), 39.0)),
        },
        "bvp_history": direct_bvp_sample(batter, pitcher.get("name")) or bvp_or_pitch_mix_row(batter, pitcher, pitcher.get("name"), pitcher.get("hand")),
        "lineup_spot": lineup_spot,
        "team_obp": context_rows["team_obp"],
        "park_factor": game_context["park_factor"],
        "calibrated_prob": calibrated,
        "raw_model_prob": model_prob_raw,
        "batter_quality": batter_quality,
        "pitch_type_avg": meta.get("pitch_type_avg"),
        "pitch_type_xwoba": meta.get("pitch_type_xwoba"),
        "pitch_type_matchup_confidence": meta.get("pitch_type_matchup_confidence"),
        "pitcher_barrel_allowed": pitcher_allowed_value(pitcher, "barrel_allowed", ("barrel",), 8.0),
        "pitcher_hard_hit_allowed": pitcher_allowed_value(pitcher, "hard_hit_allowed", ("hardhit_allowed", "hardHit"), 39.0),
        "model_features": model_features,
        "model_source": "ml" if has_prop_model else "heuristic",
        "model_only": model_only,
        "fd_odds": fd_odds,
        "dk_odds": dk_odds,
    }
    reasoning = (
        build_hits_reasoning(batter, pitcher, meta, game_context)
        if prop_type == "batting_hits"
        else build_rbi_reasoning(batter, pitcher, meta, team_context)
    )
    detail["reasoning"] = reasoning
    return {
        "type": prop_label,
        "prop_type": prop_type,
        "player": batter.get("name"),
        "team": normalize_team(batter.get("team")),
        "opponent": normalize_team(game.get("home") if normalize_team(batter.get("team")) == normalize_team(game.get("away")) else game.get("away")),
        "game": f"{normalize_team(game.get('away'))}@{normalize_team(game.get('home'))}",
        "game_pk": game.get("gamePk"),
        "sportsbook": ", ".join(market.get("best_books") or []),
        "best_book": ", ".join(market.get("best_books") or []) if not model_only else "Model only",
        "best_odds": offered_odds,
        "fd_odds": fd_odds,
        "dk_odds": dk_odds,
        "market_odds": offered_odds,
        "implied_prob": implied_prob,
        "model_prob": calibrated,
        "raw_prob": model_prob_raw,
        "edge": edge,
        "ev_pct": ev_pct,
        "stake_pct": stake_pct,
        "stake": round(bankroll * stake_pct, 2),
        "line": line,
        "books": market.get("entries") or [],
        "books_checked": len(market.get("books") or []),
        "model_only": model_only,
        "lineup_spot": lineup_spot,
        "team_obp": context_rows["team_obp"],
        "pitcher_hit_rate": context_rows["pitcher_hit_rate"],
        "platoon_advantage": context_rows["platoon_advantage"],
        "pitch_matchup": context_rows["pitch_matchup"],
        "form_7d": detail["form_7d"],
        "score": round(clamp(calibrated * 100.0, 0.0, 100.0)),
        "detail": detail,
        "title": title,
        "reasoning": reasoning,
    }


def generate_batter_props(
    data: dict[str, Any],
    indexes: dict[str, Any],
    bankroll: float,
    odds_sources: list[Any] | None,
    calibration_data: dict[str, Any],
    edge_threshold: float = 0.02,
    kelly_fraction: float = 0.12,
    max_bet_pct: float = 0.015,
    top_n: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    market_map = build_batter_prop_market_view(odds_sources)
    hit_candidates: list[dict[str, Any]] = []
    rbi_candidates: list[dict[str, Any]] = []
    teams = indexes["teams"]
    for game in data.get("games") or []:
        away = normalize_team(game.get("away"))
        home = normalize_team(game.get("home"))
        away_pitcher = indexes["pitchers_by_name"].get(str(game.get("awaySP") or "").strip().lower(), {})
        home_pitcher = indexes["pitchers_by_name"].get(str(game.get("homeSP") or "").strip().lower(), {})
        projected = game.get("projected_lineup") or {}
        for team_key, team, pitcher in (("away", away, home_pitcher), ("home", home, away_pitcher)):
            lineup = projected.get(team) or []
            team_info = teams.get(team, {})
            for slot in lineup[:6]:
                batter = indexes["players_by_name"].get(str(slot.get("name") or "").strip().lower())
                if not batter:
                    continue
                batter = {**batter, "lineup_spot": slot.get("spot"), "team": team}
                hit_market = prop_market_for_player(market_map, str(batter.get("name") or ""), game.get("gamePk"), "batting_hits")
                candidate = build_prop_candidate(
                    prop_type="batting_hits",
                    game=game,
                    batter=batter,
                    pitcher=pitcher or {},
                    team_context=team_info,
                    market=hit_market,
                    bankroll=bankroll,
                    kelly_fraction=kelly_fraction,
                    max_bet_pct=max_bet_pct,
                    calibration_data=calibration_data,
                )
                if candidate:
                    if candidate.get("model_only") or (safe_float(candidate.get("edge"), 0.0) is not None and candidate["edge"] >= edge_threshold):
                        hit_candidates.append(candidate)

                rbi_market = prop_market_for_player(market_map, str(batter.get("name") or ""), game.get("gamePk"), "batting_rbi")
                if not rbi_market:
                    rbi_market = prop_market_for_player(market_map, str(batter.get("name") or ""), game.get("gamePk"), "batting_RBI")
                candidate = build_prop_candidate(
                    prop_type="batting_RBI",
                    game=game,
                    batter=batter,
                    pitcher=pitcher or {},
                    team_context=team_info,
                    market=rbi_market,
                    bankroll=bankroll,
                    kelly_fraction=kelly_fraction,
                    max_bet_pct=max_bet_pct,
                    calibration_data=calibration_data,
                )
                if candidate:
                    if candidate.get("model_only") or (safe_float(candidate.get("edge"), 0.0) is not None and candidate["edge"] >= edge_threshold):
                        rbi_candidates.append(candidate)

    hit_candidates.sort(
        key=lambda row: (
            1 if not row.get("model_only") else 0,
            safe_float(((row.get("detail") or {}).get("batter_quality") or {}).get("confidence"), 0.0) or 0.0,
            safe_float(((row.get("detail") or {}).get("batter_quality") or {}).get("sample_pa"), 0.0) or 0.0,
            safe_float(row.get("edge"), -1.0) if row.get("edge") is not None else -1.0,
            safe_float(row.get("model_prob"), 0.0) or 0.0,
        ),
        reverse=True,
    )
    rbi_candidates.sort(
        key=lambda row: (
            1 if not row.get("model_only") else 0,
            safe_float(((row.get("detail") or {}).get("batter_quality") or {}).get("confidence"), 0.0) or 0.0,
            safe_float(((row.get("detail") or {}).get("batter_quality") or {}).get("sample_pa"), 0.0) or 0.0,
            safe_float(row.get("edge"), -1.0) if row.get("edge") is not None else -1.0,
            safe_float(row.get("model_prob"), 0.0) or 0.0,
        ),
        reverse=True,
    )
    diversified_hits = diversify_prop_candidates(hit_candidates, top_n, max_per_game=2, max_per_team=2)
    diversified_rbi = diversify_prop_candidates(rbi_candidates, top_n, max_per_game=2, max_per_team=2)
    selected = apply_correlation_caps(diversified_hits + diversified_rbi, bankroll)
    hit_selected = [row for row in selected if row.get("type") == "HITS"]
    rbi_selected = [row for row in selected if row.get("type") == "RBI"]
    return hit_selected, rbi_selected


def update_clv_summary(connection: sqlite3.Connection):
    rows = connection.execute(
        """
        SELECT date, clv_pct
        FROM bets
        WHERE engine = ? AND selected = 1 AND clv_pct IS NOT NULL
        ORDER BY date
        """,
        (ENGINE_NAME,),
    ).fetchall()

    by_date: dict[str, list[float]] = defaultdict(list)
    for date_str, clv_pct in rows:
        by_date[str(date_str)].append(float(clv_pct))

    connection.execute("DELETE FROM clv_summary WHERE engine = ?", (ENGINE_NAME,))
    ordered_dates = sorted(by_date.keys())
    rolling_values: list[tuple[str, float]] = []
    for idx, date_str in enumerate(ordered_dates):
        daily = by_date[date_str]
        avg_clv = sum(daily) / len(daily)
        pos_rate = sum(1 for value in daily if value > 0) / len(daily)
        trailing = ordered_dates[max(0, idx - 6): idx + 1]
        trailing_vals = [value for dt in trailing for value in by_date[dt]]
        rolling = (sum(trailing_vals) / len(trailing_vals)) if trailing_vals else None
        connection.execute(
            """
            INSERT INTO clv_summary (date, avg_clv, positive_clv_rate, rolling_7_day_clv, engine)
            VALUES (?, ?, ?, ?, ?)
            """,
            (date_str, avg_clv, pos_rate, rolling, ENGINE_NAME),
        )
        rolling_values.append((date_str, rolling if rolling is not None else avg_clv))


def confidence_multiplier(connection: sqlite3.Connection) -> float:
    row = connection.execute(
        """
        SELECT avg_clv, rolling_7_day_clv
        FROM clv_summary
        WHERE engine = ?
        ORDER BY date DESC, id DESC
        LIMIT 1
        """,
        (ENGINE_NAME,),
    ).fetchone()
    if not row:
        return 1.0
    avg_clv = safe_float(row[0], 0.0) or 0.0
    rolling_clv = safe_float(row[1], avg_clv) or avg_clv
    if avg_clv < 0 or rolling_clv < 0:
        return 0.5
    if avg_clv > 0.01 and rolling_clv > 0.01:
        return 1.1
    return 1.0


def update_closing_lines(connection: sqlite3.Connection, date_str: str):
    rows = connection.execute(
        """
        SELECT b.id, b.game, b.team, b.side, b.bet_odds, b.commence_time, p.market_odds
        FROM bets b
        LEFT JOIN predictions p
          ON p.id = b.prediction_id
        WHERE b.date = ? AND b.type = 'ML' AND b.engine = ?
        """,
        (date_str, ENGINE_NAME),
    ).fetchall()

    now_utc = datetime.now(UTC)
    for row in rows:
        bet_id, _, _, _, bet_odds, commence_time, prediction_market_odds = row
        closing_odds = safe_float(prediction_market_odds)
        if closing_odds is None:
            continue

        should_update = False
        if commence_time:
            try:
                commence = datetime.fromisoformat(str(commence_time).replace("Z", "+00:00"))
                if commence <= now_utc:
                    should_update = True
            except ValueError:
                should_update = True
        else:
            should_update = True

        if not should_update:
            continue

        bet_odds_float = safe_float(bet_odds)
        clv_american = None
        clv_pct = None
        if bet_odds_float is not None:
            clv_american = closing_odds - bet_odds_float
            bet_implied = american_to_implied(bet_odds_float)
            close_implied = american_to_implied(closing_odds)
            if bet_implied is not None and close_implied is not None:
                clv_pct = bet_implied - close_implied

        connection.execute(
            """
            UPDATE bets
            SET closing_odds = ?, clv_american = ?, clv_pct = ?
            WHERE id = ?
            """,
            (closing_odds, clv_american, clv_pct, bet_id),
        )


def settle_bets_and_bankroll(connection: sqlite3.Connection, initial_bankroll: float) -> dict[str, Any]:
    rows = connection.execute(
        """
        SELECT
            b.id, b.date, b.bet_odds, b.stake_amount, b.edge_pct, b.clv_pct,
            r.correct, r.live_status
        FROM bets b
        LEFT JOIN results r ON r.prediction_id = b.prediction_id
        WHERE b.type = 'ML' AND b.engine = ? AND b.selected = 1
        ORDER BY b.date, b.rank, b.id
        """,
        (ENGINE_NAME,),
    ).fetchall()

    bankroll = initial_bankroll
    settled_count = 0
    wins = 0
    total_pnl = 0.0
    edge_values: list[float] = []
    clv_values: list[float] = []

    for row in rows:
        bet_id, date_str, bet_odds, stake_amount, edge_pct, clv_pct, correct, live_status = row
        stake = safe_float(stake_amount, 0.0) or 0.0
        settled = correct in (0, 1)
        bankroll_before = bankroll
        pnl = None
        result_label = "PENDING"
        bankroll_after = None

        if settled:
            won = int(correct) == 1
            pnl = profit_for_stake(stake, bet_odds, won)
            bankroll += pnl
            bankroll_after = bankroll
            result_label = "WIN" if won else "LOSS"
            settled_count += 1
            wins += 1 if won else 0
            total_pnl += pnl
            if edge_pct is not None:
                edge_values.append(float(edge_pct))
            if clv_pct is not None:
                clv_values.append(float(clv_pct))

        connection.execute(
            """
            UPDATE bets
            SET bankroll_before = ?, bankroll_after = ?, pnl = ?, result = ?, settled = ?
            WHERE id = ?
            """,
            (bankroll_before, bankroll_after, pnl, result_label if settled else live_status or result_label, 1 if settled else 0, bet_id),
        )

    total_staked = connection.execute(
        "SELECT COALESCE(SUM(stake_amount), 0) FROM bets WHERE engine = ? AND selected = 1 AND settled = 1",
        (ENGINE_NAME,),
    ).fetchone()[0]
    roi_pct = (total_pnl / total_staked) if total_staked else None
    win_rate = (wins / settled_count) if settled_count else None
    avg_edge_pct = (sum(edge_values) / len(edge_values)) if edge_values else None
    avg_clv_pct = (sum(clv_values) / len(clv_values)) if clv_values else None
    positive_clv_rate = (sum(1 for value in clv_values if value > 0) / len(clv_values)) if clv_values else None

    connection.execute("DELETE FROM bankroll_history WHERE engine = ?", (ENGINE_NAME,))
    connection.execute(
        """
        INSERT INTO bankroll_history (
            date, bankroll, settled_bets, total_pnl, roi_pct, win_rate, avg_edge_pct, avg_clv_pct, engine
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().strftime("%Y-%m-%d"),
            bankroll,
            settled_count,
            total_pnl,
            roi_pct,
            win_rate,
            avg_edge_pct,
            avg_clv_pct,
            ENGINE_NAME,
        ),
    )

    update_clv_summary(connection)

    return {
        "current_bankroll": bankroll,
        "settled_bets": settled_count,
        "wins": wins,
        "total_pnl": total_pnl,
        "roi_pct": roi_pct,
        "win_rate": win_rate,
        "avg_edge_pct": avg_edge_pct,
        "avg_clv_pct": avg_clv_pct,
        "positive_clv_rate": positive_clv_rate,
        "total_staked": total_staked,
    }


def fetch_game_hr_count(game_pk: Any) -> dict[str, Any]:
    game_pk_int = int(safe_float(game_pk, 0.0) or 0)
    if game_pk_int <= 0:
        return {"hr_count": None, "away_hr": None, "home_hr": None}
    if game_pk_int in GAME_HR_COUNT_CACHE:
        return GAME_HR_COUNT_CACHE[game_pk_int]
    fallback = {"hr_count": None, "away_hr": None, "home_hr": None}
    if statsapi is None:
        GAME_HR_COUNT_CACHE[game_pk_int] = fallback
        return fallback
    try:
        box = statsapi.boxscore_data(game_pk_int)
        away_stats = (((box.get("away") or {}).get("teamStats") or {}).get("batting") or {})
        home_stats = (((box.get("home") or {}).get("teamStats") or {}).get("batting") or {})
        away_hr = int(safe_float(away_stats.get("homeRuns"), 0.0) or 0)
        home_hr = int(safe_float(home_stats.get("homeRuns"), 0.0) or 0)
        payload = {"hr_count": away_hr + home_hr, "away_hr": away_hr, "home_hr": home_hr}
        GAME_HR_COUNT_CACHE[game_pk_int] = payload
        return payload
    except Exception:
        GAME_HR_COUNT_CACHE[game_pk_int] = fallback
        return fallback


def persist_historical_games(connection: sqlite3.Connection, records: list[dict[str, Any]]):
    for record in records:
        if record.get("side") != "home":
            continue
        detail = record.get("detail") or {}
        features = detail.get("model", {}).get("features", {})
        no_hr_features = detail.get("no_hr_model", {}).get("features", {})
        if not features:
            continue
        status = str(detail.get("status") or "").lower()
        if status not in {"final", "game over"}:
            continue

        home_score = safe_float(detail.get("home_score"))
        away_score = safe_float(detail.get("away_score"))
        if home_score is None or away_score is None:
            continue
        hr_totals = fetch_game_hr_count(record.get("game_pk"))
        hr_count = hr_totals.get("hr_count")
        season = parse_game_season({"date": record.get("date")})

        columns = [
            "game_pk", "date", "home_team", "away_team", "result_home_win", "hr_count", "no_hr",
            "closing_odds_home", "closing_odds_away", "closing_implied_home", "closing_implied_away",
            "away_pitcher_hr_per_pa", "home_pitcher_hr_per_pa", "away_pitcher_barrel_allowed", "home_pitcher_barrel_allowed",
            "away_pitcher_hard_hit_allowed", "home_pitcher_hard_hit_allowed", "away_pitcher_avg_ev_allowed", "home_pitcher_avg_ev_allowed",
            "away_pitcher_whiff_rate_allowed", "home_pitcher_whiff_rate_allowed",
            "away_lineup_power", "home_lineup_power", "away_pitch_type_avg", "home_pitch_type_avg",
            "away_pitch_type_xwoba", "home_pitch_type_xwoba", "away_pitch_matchup", "home_pitch_matchup",
            "away_pitcher_flyball_rate", "home_pitcher_flyball_rate", "away_pitcher_kpct", "home_pitcher_kpct",
            "away_team_kpct", "home_team_kpct", "away_team_hr_per_pa", "home_team_hr_per_pa",
            "away_team_hr_allowed_per_pa", "home_team_hr_allowed_per_pa",
            "away_pitcher_recent_hr9", "home_pitcher_recent_hr9", "away_lineup_power_rolling", "home_lineup_power_rolling",
            "away_team_lhb_count", "home_team_lhb_count", "away_team_rhb_count", "home_team_rhb_count",
            "away_batter_ops_vs_hand", "home_batter_ops_vs_hand", "away_batter_ops_vs_hand_pa", "home_batter_ops_vs_hand_pa",
            "away_pitcher_hr9_vs_hand", "home_pitcher_hr9_vs_hand", "away_pitcher_hr9_vs_hand_bf", "home_pitcher_hr9_vs_hand_bf",
            "away_starter_days_rest", "home_starter_days_rest", "away_starter_last_pitch_count", "home_starter_last_pitch_count",
            "away_starter_innings_last_30d", "home_starter_innings_last_30d",
            "away_bullpen_era", "home_bullpen_era", "away_bullpen_fip", "home_bullpen_fip",
            "away_bullpen_k9", "home_bullpen_k9", "away_bullpen_hr9", "home_bullpen_hr9",
            "away_bullpen_whip", "home_bullpen_whip", "away_bullpen_barrel_allowed", "home_bullpen_barrel_allowed",
            "away_missing_top_power_bat_1", "home_missing_top_power_bat_1", "away_missing_top_power_bat_count", "home_missing_top_power_bat_count",
            "away_missing_primary_starter_flag", "home_missing_primary_starter_flag",
            "umpire_hr_rate", "catcher_hr_suppression", "wind_speed_out", "temperature_f", "humidity",
            "precipitation", "game_temperature",
            "park_factor_hand", "weather_boost", "bullpen_fatigue_away", "bullpen_fatigue_home",
            "total_runs_line", "home_win_prob", "is_night_game", "is_dome", "is_playoff",
            "model_prob_home", "home_team_strength", "away_team_strength",
            "home_starter_strength", "away_starter_strength", "home_pitcher_contact_quality", "away_pitcher_contact_quality",
            "home_lineup_strength", "away_lineup_strength", "home_bullpen_strength", "away_bullpen_strength",
            "home_bullpen_fatigue", "away_bullpen_fatigue", "home_recent_strength", "away_recent_strength",
            "home_split_strength", "away_split_strength", "home_field_advantage", "umpire_rating",
            "catcher_abs_score", "is_abs", "engine",
        ]
        values = [
            record.get("game_pk"),
            record.get("date"),
            record.get("home"),
            record.get("away"),
            1 if home_score > away_score else 0,
            hr_count,
            (1 if hr_count == 0 else 0) if hr_count is not None else None,
            record.get("market_odds"),
            record.get("away_odds"),
            record.get("no_vig_prob"),
            1.0 - (record.get("no_vig_prob") or 0.5) if record.get("no_vig_prob") is not None else None,
            no_hr_features.get("away_pitcher_hr_per_pa"),
            no_hr_features.get("home_pitcher_hr_per_pa"),
            no_hr_features.get("away_pitcher_barrel_allowed"),
            no_hr_features.get("home_pitcher_barrel_allowed"),
            no_hr_features.get("away_pitcher_hard_hit_allowed"),
            no_hr_features.get("home_pitcher_hard_hit_allowed"),
            no_hr_features.get("away_pitcher_avg_ev_allowed"),
            no_hr_features.get("home_pitcher_avg_ev_allowed"),
            no_hr_features.get("away_pitcher_whiff_rate_allowed"),
            no_hr_features.get("home_pitcher_whiff_rate_allowed"),
            no_hr_features.get("away_lineup_power"),
            no_hr_features.get("home_lineup_power"),
            no_hr_features.get("away_pitch_type_avg"),
            no_hr_features.get("home_pitch_type_avg"),
            no_hr_features.get("away_pitch_type_xwoba"),
            no_hr_features.get("home_pitch_type_xwoba"),
            no_hr_features.get("away_pitch_matchup"),
            no_hr_features.get("home_pitch_matchup"),
            no_hr_features.get("away_pitcher_flyball_rate"),
            no_hr_features.get("home_pitcher_flyball_rate"),
            no_hr_features.get("away_pitcher_kpct"),
            no_hr_features.get("home_pitcher_kpct"),
            no_hr_features.get("away_team_kpct"),
            no_hr_features.get("home_team_kpct"),
            no_hr_features.get("away_team_hr_per_pa"),
            no_hr_features.get("home_team_hr_per_pa"),
            no_hr_features.get("away_team_hr_allowed_per_pa"),
            no_hr_features.get("home_team_hr_allowed_per_pa"),
            no_hr_features.get("away_pitcher_recent_hr9"),
            no_hr_features.get("home_pitcher_recent_hr9"),
            no_hr_features.get("away_team_lhb_count"),
            no_hr_features.get("home_team_lhb_count"),
            no_hr_features.get("away_team_rhb_count"),
            no_hr_features.get("home_team_rhb_count"),
            no_hr_features.get("away_batter_ops_vs_hand"),
            no_hr_features.get("home_batter_ops_vs_hand"),
            no_hr_features.get("away_batter_ops_vs_hand_pa"),
            no_hr_features.get("home_batter_ops_vs_hand_pa"),
            no_hr_features.get("away_pitcher_hr9_vs_hand"),
            no_hr_features.get("home_pitcher_hr9_vs_hand"),
            no_hr_features.get("away_pitcher_hr9_vs_hand_bf"),
            no_hr_features.get("home_pitcher_hr9_vs_hand_bf"),
            no_hr_features.get("away_starter_days_rest"),
            no_hr_features.get("home_starter_days_rest"),
            no_hr_features.get("away_starter_last_pitch_count"),
            no_hr_features.get("home_starter_last_pitch_count"),
            no_hr_features.get("away_starter_innings_last_30d"),
            no_hr_features.get("home_starter_innings_last_30d"),
            no_hr_features.get("away_bullpen_era"),
            no_hr_features.get("home_bullpen_era"),
            no_hr_features.get("away_bullpen_fip"),
            no_hr_features.get("home_bullpen_fip"),
            no_hr_features.get("away_bullpen_k9"),
            no_hr_features.get("home_bullpen_k9"),
            no_hr_features.get("away_bullpen_hr9"),
            no_hr_features.get("home_bullpen_hr9"),
            no_hr_features.get("away_bullpen_whip"),
            no_hr_features.get("home_bullpen_whip"),
            no_hr_features.get("away_bullpen_barrel_allowed"),
            no_hr_features.get("home_bullpen_barrel_allowed"),
            no_hr_features.get("away_missing_top_power_bat_1"),
            no_hr_features.get("home_missing_top_power_bat_1"),
            no_hr_features.get("away_missing_top_power_bat_count"),
            no_hr_features.get("home_missing_top_power_bat_count"),
            no_hr_features.get("away_missing_primary_starter_flag"),
            no_hr_features.get("home_missing_primary_starter_flag"),
            no_hr_features.get("away_lineup_power_rolling"),
            no_hr_features.get("home_lineup_power_rolling"),
            no_hr_features.get("umpire_hr_rate"),
            no_hr_features.get("catcher_hr_suppression"),
            no_hr_features.get("wind_speed_out"),
            no_hr_features.get("temperature_f"),
            no_hr_features.get("humidity"),
            no_hr_features.get("precipitation"),
            no_hr_features.get("game_temperature"),
            no_hr_features.get("park_factor_hand"),
            no_hr_features.get("weather_boost"),
            no_hr_features.get("bullpen_fatigue_away"),
            no_hr_features.get("bullpen_fatigue_home"),
            no_hr_features.get("total_runs_line"),
            no_hr_features.get("home_win_prob", record.get("prob")),
            no_hr_features.get("is_night_game"),
            no_hr_features.get("is_dome"),
            no_hr_features.get("is_playoff"),
            record.get("prob"),
            features.get("home_team_strength"),
            features.get("away_team_strength"),
            features.get("home_starter_strength"),
            features.get("away_starter_strength"),
            features.get("home_pitcher_contact_quality"),
            features.get("away_pitcher_contact_quality"),
            features.get("home_lineup_strength"),
            features.get("away_lineup_strength"),
            features.get("home_bullpen_strength"),
            features.get("away_bullpen_strength"),
            features.get("home_bullpen_fatigue"),
            features.get("away_bullpen_fatigue"),
            features.get("home_recent_strength"),
            features.get("away_recent_strength"),
            features.get("home_split_strength"),
            features.get("away_split_strength"),
            features.get("home_field_advantage"),
            no_hr_features.get("umpire_rating", features.get("umpire_rating", 0.5)),
            no_hr_features.get("catcher_abs_score", 0.5 if season >= 2026 else 0.5),
            no_hr_features.get("is_abs", 1.0 if season >= 2026 else 0.0),
            ENGINE_NAME,
        ]
        placeholders = ", ".join("?" for _ in columns)
        connection.execute(
            f"INSERT OR REPLACE INTO historical_games ({', '.join(columns)}) VALUES ({placeholders})",
            values,
        )


def export_value_signals(
    path: Path,
    date_str: str,
    source: str,
    data: dict[str, Any],
    indexes: dict[str, Any],
    all_records: list[dict[str, Any]],
    value_signals: list[dict[str, Any]],
    selected_bets: list[dict[str, Any]],
    performance: dict[str, Any],
    hr_props_payload: dict[str, Any],
    hit_props: list[dict[str, Any]],
    rbi_props: list[dict[str, Any]],
    calibration_data: dict[str, Any],
):
    hr_source = hr_props_payload.get("odds_source") or "none"
    unified_live_source = source if source == hr_source and source not in {"none", "missing_api_key", "httpx_not_installed"} else None
    exported_value_rows = value_signals or build_model_only_value_rows(all_records, limit=max(5, len(selected_bets) or 5))
    if selected_bets:
        exported_selected_bets = selected_bets
    else:
        exported_selected_bets = []
        for rank, record in enumerate(exported_value_rows[: min(5, len(exported_value_rows))], start=1):
            exported_selected_bets.append(
                {
                    **record,
                    "rank": rank,
                    "kelly_pct_capped": safe_float(record.get("kelly_pct"), 0.0) or 0.0,
                    "bet_size": safe_float(record.get("bet_size"), 0.0) or 0.0,
                }
            )
    exported_hr_props = hr_props_payload.get("selected_props", []) or hr_props_payload.get("display_props", []) or []
    export_games = build_export_games(data, indexes, exported_selected_bets, exported_hr_props)

    # ── Collect model K props from per-game model_surfaces ──────────────────
    model_k_props: list[dict[str, Any]] = []
    for g in export_games:
        for row in (g.get("model_surfaces") or {}).get("strikeouts") or []:
            if row.get("pitcher") and row.get("score", 0) > 0:
                model_k_props.append(row)
    # Sort by score descending
    model_k_props.sort(key=lambda r: r.get("score", 0), reverse=True)

    payload = {
        "engine": ENGINE_NAME,
        "generated_at": datetime.now().isoformat(),
        "date": date_str,
        "odds_source": source,
        "value_odds_source": source,
        "hr_odds_source": hr_source,
        "live_odds_source": unified_live_source,
        "counts": {
            "evaluated_sides": len(all_records),
            "value_signals": len(value_signals),
            "selected_bets": len(selected_bets),
            "exported_value_signals": len(exported_value_rows),
            "exported_hr_props": len(exported_hr_props),
            "games": len(export_games),
            "hit_props": len(hit_props),
            "rbi_props": len(rbi_props),
        },
        "performance": performance,
        "hr_props_performance": hr_props_payload.get("performance", {}),
        "market_debug": hr_props_payload.get("market_debug", {}),
        "prop_calibration": calibration_data,
        "games": export_games,
        # Full player/pitcher/team data for Scout Intelligence UI
        "players": data.get("players") or [],
        "pitchers": data.get("pitchers") or [],
        "teams": indexes.get("teams") or {},
        "value_signals": [
            {
                "id": record.get("id"),
                "game": record["game"],
                "game_pk": record.get("game_pk"),
                "team": record["team"],
                "opponent": record["opponent"],
                "bookmaker": record["bookmaker"],
                "market_odds": record["market_odds"],
                "fair_odds": record["fair_odds"],
                "fd_odds": record["fd_odds"],
                "dk_odds": record["dk_odds"],
                "prob": record["prob"],
                "model_prob": record["prob"],
                "implied_prob": record["implied_prob"],
                "no_vig_prob": record["no_vig_prob"],
                "edge_pct": record["edge"],
                "edge": record["edge"],
                "ev_pct": record["ev_pct"],
                "kelly_pct": record["kelly_pct"],
                "bet_size": record["bet_size"],
                "confidence": record["confidence"],
                "title": record.get("title"),
                "subtitle": record.get("subtitle"),
                "reasoning": record.get("reasoning"),
                "detail": record.get("detail"),
            }
            for record in exported_value_rows
        ],
        "selected_bets": [
            {
                "rank": record["rank"],
                "game": record["game"],
                "team": record["team"],
                "opponent": record["opponent"],
                "bookmaker": record["bookmaker"],
                "market_odds": record["market_odds"],
                "fair_odds": record["fair_odds"],
                "prob": record["prob"],
                "model_prob": record["prob"],
                "no_vig_prob": record["no_vig_prob"],
                "edge_pct": record["edge"],
                "edge": record["edge"],
                "ev_pct": record["ev_pct"],
                "stake_pct": record["kelly_pct_capped"],
                "bet_size": record["bet_size"],
                "confidence": record["confidence"],
                "reasoning": record.get("reasoning"),
                "detail": record.get("detail"),
            }
            for record in exported_selected_bets
        ],
        "hr_props": [
            {
                "rank": record.get("rank"),
                "player": record.get("player"),
                "team": record.get("team"),
                "opponent": record.get("opponent"),
                "game": record.get("game"),
                "pitcher": record.get("pitcher"),
                "sportsbook": record.get("sportsbook"),
                "best_odds": record.get("best_odds") or record.get("odds"),
                "avg_odds": record.get("avg_odds"),
                "worst_odds": record.get("worst_odds"),
                "market_odds": record.get("best_odds") or record.get("odds"),
                "implied_prob": record.get("implied_prob"),
                "model_prob": record.get("model_prob"),
                # score: batter power score normalized to 0-100 (-1.5→0, 0→50, +1.5→100)
                "score": int(round(clamp(
                    ((safe_float((record.get("detail") or {}).get("batter_power_score"), 0.0) or 0.0) + 1.5) / 3.0 * 100,
                    0, 100
                ))),
                "edge": record.get("edge"),
                "stake": record.get("stake"),
                "stake_pct": record.get("stake_pct"),
                "market_spread": record.get("market_spread"),
                "books": record.get("books", []),
                "best_book": record.get("sportsbook"),
                "is_disagreement_opportunity": record.get("is_disagreement_opportunity"),
                "is_outlier_value": record.get("is_outlier_value"),
                "ops_analysis": (record.get("detail") or {}).get("ops_analysis"),
                "correlation_adjustment": record.get("correlation_adjustment"),
                "reasoning": record.get("reasoning") or build_hr_reasoning(record),
                "detail": record.get("detail"),
            }
            for record in exported_hr_props
        ],
        "hit_props": hit_props,
        "rbi_props": rbi_props,
        # Model-generated K props (from build_game_model_surfaces strikeout rows)
        "k_props": model_k_props,
        # All evaluated ML signals (both sides of every game), not just value signals.
        # Used by the frontend to show the full ML board with CLV signals highlighted.
        "all_ml_signals": [
            {
                "game": r["game"],
                "game_pk": r.get("game_pk"),
                "team": r["team"],
                "opponent": r["opponent"],
                "side": r["side"],
                "prob": r["prob"],
                "score": r["score"],
                "fair_odds": r["fair_odds"],
                "market_odds": r["market_odds"],
                "fd_odds": r["fd_odds"],
                "dk_odds": r["dk_odds"],
                "implied_prob": r["implied_prob"],
                "no_vig_prob": r["no_vig_prob"],
                "edge": r["edge"],
                "edge_pct": r["edge"],
                "ev_pct": r["ev_pct"],
                "bookmaker": r["bookmaker"],
                "confidence": r["confidence"],
                "is_value_bet": r["is_value_bet"],
                "title": r.get("title"),
                "subtitle": r.get("subtitle"),
                "reasoning": r.get("reasoning"),
                "drivers": r.get("drivers") or [],
            }
            for r in all_records
        ],
    }

    # ── Augment with free live odds data (K props, consensus lines, TB props) ─
    # Merges free_odds_cache.json into the export so the frontend can display
    # DraftKings/FanDuel K props and consensus lines without a paid API key.
    if FREE_ODDS_CACHE_PATH.exists():
        try:
            free_cache = json.loads(FREE_ODDS_CACHE_PATH.read_text(encoding="utf-8"))
            if free_cache.get("date") == date_str:
                # K props — merge free odds into model rows (enrich, don't replace)
                free_k = free_cache.get("k_props", [])
                existing_k = payload.get("k_props", [])
                if free_k:
                    # Build model lookup by pitcher name
                    model_map = {(r.get("pitcher") or "").lower(): r for r in existing_k}
                    # Enrich model rows with sportsbook odds; add unmatched free rows
                    for fp in free_k:
                        pname = (fp.get("player") or fp.get("pitcher") or "").lower()
                        if pname in model_map:
                            # Attach sportsbook odds to the model row
                            model_map[pname]["odds"]      = fp.get("odds")
                            model_map[pname]["sportsbook"] = fp.get("sportsbook") or fp.get("book")
                            model_map[pname]["line"]       = fp.get("line") or fp.get("point")
                        else:
                            # Add sportsbook-only row with no model score
                            model_map[pname] = {**fp, "pitcher": pname, "score": 0, "calibrated_prob": None}
                    payload["k_props"] = sorted(
                        model_map.values(),
                        key=lambda r: r.get("score", 0),
                        reverse=True,
                    )

                # Total bases props (new surface, pure free)
                if free_cache.get("total_bases_props"):
                    payload["total_bases_props"] = free_cache["total_bases_props"]

                # Consensus game lines — exposed for CLV calculation in frontend
                if free_cache.get("consensus"):
                    payload["consensus_lines"] = free_cache["consensus"]

                # Free HR props supplement (best-odds line shopping)
                free_hr = free_cache.get("hr_props", [])
                if free_hr:
                    payload.setdefault("hr_free_props", free_hr)

                # Hits / RBI from free source if model didn't generate any
                if not hit_props and free_cache.get("hits_props"):
                    payload["hit_props"] = free_cache["hits_props"]
                if not rbi_props and free_cache.get("rbi_props"):
                    payload["rbi_props"] = free_cache["rbi_props"]

                payload["free_odds_sources"] = free_cache.get("summary", {})
        except Exception as exc:
            logger.debug("Could not merge free odds cache: %s", exc)

    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def fmt_pct(value: float | None) -> str:
    if value is None:
        return "--"
    return f"{value * 100:.2f}%"


def fmt_odds(value: float | None) -> str:
    if value is None:
        return "--"
    rounded = int(round(value))
    return f"+{rounded}" if rounded > 0 else str(rounded)


def print_summary(
    date_str: str,
    odds_source: str,
    evaluated: list[dict[str, Any]],
    value_signals: list[dict[str, Any]],
    selected_bets: list[dict[str, Any]],
    performance: dict[str, Any],
    hr_props_payload: dict[str, Any],
    hit_props: list[dict[str, Any]],
    rbi_props: list[dict[str, Any]],
    show_all: bool,
    min_edge: float = 0.05,
    min_prob: float = 0.54,
):
    print(f"Diamond Savant Decision-Grade Betting Engine")
    print(f"Date: {date_str}")
    print(f"Evaluated sides: {len(evaluated)}")
    print(f"Odds source: {odds_source}")
    print()

    if not selected_bets:
        print("No qualifying value signals found.")
        print(f"Filters: edge > {min_edge*100:.0f}%, model probability > {min_prob*100:.0f}%, EV > 0, top 5 max")
    else:
        print("🔥 BEST BETS TODAY")
        for bet in selected_bets:
            print(f"{bet['rank']}. {bet['game']} | {bet['team']} ML")
            print(
                f"   Edge {fmt_pct(bet['edge'])} | Odds {fmt_odds(bet['market_odds'])} | "
                f"Bet Size {fmt_pct(bet['kelly_pct_capped'])} (${bet['bet_size']:.2f})"
            )
            print(
                f"   Model {fmt_pct(bet['prob'])} | Market {fmt_pct(bet['no_vig_prob'])} | "
                f"Book {bet['bookmaker'] or '--'} | {bet['confidence']}"
            )

    print()
    print("Performance")
    print(
        f"ROI {fmt_pct(performance.get('roi_pct'))} | Win Rate {fmt_pct(performance.get('win_rate'))} | "
        f"Avg Edge {fmt_pct(performance.get('avg_edge_pct'))} | Avg CLV {fmt_pct(performance.get('avg_clv_pct'))}"
    )
    print(
        f"Bankroll ${performance.get('current_bankroll', 0.0):.2f} | "
        f"P/L ${performance.get('total_pnl', 0.0):.2f} | Settled Bets {performance.get('settled_bets', 0)}"
    )

    hr_selected = hr_props_payload.get("selected_props", [])
    if hr_selected:
        print()
        print("🔥 TOP HR PLAYS")
        for prop in hr_selected:
            print(
                f"{prop.get('rank')}. {prop['player']} | Best Odds {fmt_odds(prop.get('best_odds') or prop.get('odds'))} "
                f"({prop.get('sportsbook') or '--'})"
            )
            print(
                f"   Market Avg {fmt_odds(prop.get('avg_odds'))} | Model {fmt_pct(prop.get('model_prob'))} | "
                f"Implied {fmt_pct(prop.get('implied_prob'))} | Edge {fmt_pct(prop.get('edge'))}"
            )
            print(
                f"   Market Spread +{int(round(prop.get('market_spread') or 0))} | Bet ${prop.get('stake', 0.0):.2f}"
                f"{' ⚡' if prop.get('is_disagreement_opportunity') else ''}"
            )

    if hit_props:
        print()
        print("🎯 TOP HIT PROPS")
        for prop in hit_props[:5]:
            print(
                f"- {prop['player']} Over {prop.get('line', 0.5):.1f} Hits | {fmt_odds(prop.get('best_odds'))} "
                f"| model {fmt_pct(prop.get('model_prob'))} | edge {fmt_pct(prop.get('edge'))}"
            )

    if rbi_props:
        print()
        print("💥 TOP RBI PROPS")
        for prop in rbi_props[:5]:
            print(
                f"- {prop['player']} Over {prop.get('line', 0.5):.1f} RBI | {fmt_odds(prop.get('best_odds'))} "
                f"| model {fmt_pct(prop.get('model_prob'))} | edge {fmt_pct(prop.get('edge'))}"
            )

    if show_all:
        print()
        print("All Evaluations")
        for record in evaluated:
            print(
                f"- {record['team']} ML {fmt_odds(record['market_odds'])} | model {fmt_pct(record['prob'])} | "
                f"edge {fmt_pct(record['edge'])} | value={record['is_value_bet']}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diamond Savant MLB value betting engine")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Path to ds_player_data.js")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite database path")
    parser.add_argument("--export-json", type=Path, default=EXPORT_PATH, help="Where to write the value-signals JSON export")
    parser.add_argument("--date", type=str, default=None, help="Override schedule date YYYY-MM-DD")
    parser.add_argument("--bankroll", type=float, default=1000.0, help="Starting bankroll used for Kelly bet sizing and bankroll simulation")
    parser.add_argument("--kelly-fraction", type=float, default=0.25, help="Fractional Kelly multiplier")
    parser.add_argument("--min-edge", type=float, default=0.05, help="Minimum edge threshold (conservative 5%% edge floor vs the no-vig market)")
    parser.add_argument("--min-prob", type=float, default=0.54, help="Minimum model win probability")
    parser.add_argument("--top-n", type=int, default=5, help="Maximum number of bets to select")
    parser.add_argument("--max-bet-pct", type=float, default=0.05, help="Maximum stake as a fraction of bankroll")
    parser.add_argument("--odds-file", type=Path, default=None, help="Optional local Odds API JSON payload")
    parser.add_argument("--hr-odds-file", type=Path, default=DEFAULT_HR_ODDS_PATH, help="Optional local HR prop odds JSON payload")
    parser.add_argument("--hr-odds-source", action="append", default=[], help="Additional HR prop odds source file or JSON string; can be passed multiple times")
    parser.add_argument("--hr-edge", type=float, default=0.025, help="Minimum HR prop edge threshold")
    parser.add_argument("--hr-top-n", type=int, default=5, help="Maximum number of HR props to select")
    parser.add_argument("--show-all", action="store_true", help="Print all evaluated sides, not just value signals")
    parser.add_argument("--skip-odds", action="store_true", help="Skip live odds fetch (use cached / model-only)")
    parser.add_argument(
        "--game", type=str, default=None,
        help="Run predictions for a single game only. Accepts AWAY@HOME (e.g. NYM@ATL) or a numeric gamePk.",
    )
    parser.add_argument(
        "--refresh", action="store_true",
        help="Force fresh odds and lineup fetch for the target game, bypassing any in-memory cache.",
    )
    return parser.parse_args()


FREE_ODDS_CACHE_PATH = BASE_DIR / "storage/manual_odds/free_odds_cache.json"


def refresh_free_odds_cache(date_str: str) -> Path | None:
    """
    Fetch all free live odds (ESPN, ActionNetwork, Bovada, DraftKings, FanDuel)
    and write them to a cache file in the format odds_ingest.py expects.
    Returns the cache path on success, None on failure.

    The output format is the standard `hr_prop_odds.json` multi-book format:
    {
        "source": "free_public",
        "timestamp": "...",
        "books": [
            {"book": "draftkings", "props": [{player, team, odds, prop_type, line}, ...]},
            {"book": "fanduel",    "props": [...]},
            ...
        ]
    }
    """
    try:
        from free_odds_ingest import get_all_free_odds
    except ImportError:
        logger.warning("free_odds_ingest not available — skipping free odds cache")
        return None

    try:
        data = get_all_free_odds(date_str)
    except Exception as exc:
        logger.warning("Free odds fetch failed: %s", exc)
        return None

    if not data.get("props") and not data.get("game_lines"):
        logger.info("Free odds returned 0 rows for %s — skipping cache write", date_str)
        return None

    # Group props by sportsbook for the multi-book format
    from collections import defaultdict
    book_props: dict[str, list[dict]] = defaultdict(list)

    for row in data.get("props", []):
        player = row.get("player") or ""
        if not player:
            continue
        book = str(row.get("sportsbook") or row.get("source") or "free").lower()
        book_props[book].append({
            "player": player,
            "team": row.get("team", ""),
            "opponent": row.get("opponent", ""),
            "game_pk": row.get("game_pk"),
            "prop_type": row.get("prop_type", "player_home_run_over"),
            "line": float(row.get("line") or 0.5),
            "odds": int(row.get("odds") or -200),
            "source": "free_public",
        })

    # Also inject HR props with best_books info
    for hr_row in data.get("hr_props", []):
        for book_entry in hr_row.get("all_books", []):
            book = str(book_entry.get("sportsbook") or "free").lower()
            player = hr_row.get("player") or ""
            if not player:
                continue
            odds_val = book_entry.get("odds")
            if odds_val is None:
                continue
            book_props[book].append({
                "player": player,
                "team": hr_row.get("team", ""),
                "opponent": hr_row.get("opponent", ""),
                "game_pk": hr_row.get("game_pk"),
                "prop_type": "player_home_run_over",
                "line": 0.5,
                "odds": int(odds_val),
                "source": "free_public",
            })

    books_list = [
        {"book": book, "props": props}
        for book, props in book_props.items()
        if props
    ]

    payload = {
        "source": "free_public",
        "date": date_str,
        "timestamp": datetime.now(UTC).isoformat(),
        "consensus": data.get("consensus", {}),
        "summary": data.get("summary", {}),
        "books": books_list,
        # Also include flat arrays for direct consumption
        "hr_props": data.get("hr_props", []),
        "hits_props": data.get("hits_props", []),
        "rbi_props": data.get("rbi_props", []),
        "k_props": data.get("k_props", []),
        "total_bases_props": data.get("total_bases_props", []),
        "game_lines": data.get("game_lines", []),
    }

    try:
        FREE_ODDS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        FREE_ODDS_CACHE_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        hr_count = len(data.get("hr_props", []))
        k_count = len(data.get("k_props", []))
        gl_count = len(data.get("game_lines", []))
        logger.info(
            "Free odds cached: %d game lines | %d HR props | %d K props → %s",
            gl_count, hr_count, k_count, FREE_ODDS_CACHE_PATH
        )
        return FREE_ODDS_CACHE_PATH
    except Exception as exc:
        logger.warning("Failed to write free odds cache: %s", exc)
        return None


def resolve_hr_sources(args: argparse.Namespace) -> list[Any]:
    sources: list[Any] = []
    if args.hr_odds_file and args.hr_odds_file.exists():
        sources.append(args.hr_odds_file)
    for source in args.hr_odds_source:
        path = Path(source)
        sources.append(path if path.exists() else source)
    # Always append the free odds cache if it exists and is recent (< 10 min)
    if FREE_ODDS_CACHE_PATH.exists():
        age = (datetime.now(UTC).timestamp() -
               FREE_ODDS_CACHE_PATH.stat().st_mtime)
        if age < 600:  # 10 minutes
            sources.append(FREE_ODDS_CACHE_PATH)
            logger.debug("Appended free odds cache (age %.0fs)", age)
    return sources


def main():
    args = parse_args()
    data = load_data(args.data)
    indexes = build_indexes(data)
    games = data.get("games") or []

    if not games:
        print("No games found in data payload.")
        return

    # ── Single-game filter (--game flag) ────────────────────────────────────
    if args.game:
        game_filter = args.game.strip()
        if game_filter.isdigit():
            # Numeric gamePk
            pk = int(game_filter)
            games = [g for g in games if str(g.get("gamePk", "")) == str(pk)]
        else:
            # AWAY@HOME abbreviation match (case-insensitive)
            parts = game_filter.upper().split("@")
            if len(parts) == 2:
                away_f, home_f = parts
                from odds_ingest import normalize_team as _nt
                games = [
                    g for g in games
                    if (
                        (_nt(g.get("away", "")) or "").upper() == away_f
                        and (_nt(g.get("home", "")) or "").upper() == home_f
                    ) or (
                        (g.get("away", "") or "").upper() == away_f
                        and (g.get("home", "") or "").upper() == home_f
                    )
                ]
        if not games:
            print(f"No game found matching --game '{args.game}'. Check team abbreviations or gamePk.")
            return
        game_labels = ", ".join(f"{g.get('away')}@{g.get('home')}" for g in games)
        print(f"[--game] Filtered to {len(games)} game(s): {game_labels}")

    schedule_date = args.date or data.get("scheduleDate") or datetime.now().strftime("%Y-%m-%d")
    for game in games:
        game["gameDate"] = schedule_date

    # ── --refresh: skip_odds=False even if --skip-odds was set; clear free cache ──
    if args.refresh:
        args.skip_odds = False
        logger.info("[--refresh] Forcing fresh odds and lineup fetch.")

    # ── Refresh free live odds cache (ESPN, ActionNetwork, Bovada, DK, FD) ──
    # Runs before paid-API calls so free data is available as fallback tier.
    # Safe to skip — main pipeline continues even if this fails.
    if not args.skip_odds:
        refresh_free_odds_cache(schedule_date)

    odds_lookup, odds_source = fetch_odds(schedule_date, args.odds_file)
    trained_artifact = load_trained_model()
    model = build_model(indexes, trained_artifact=trained_artifact)

    evaluated, value_signals = evaluate_games(
        games=games,
        model=model,
        odds_lookup=odds_lookup,
        bankroll=max(args.bankroll, 0.0),
        kelly_fraction_value=clamp(args.kelly_fraction, 0.0, 1.0),
        min_edge=args.min_edge,
        min_probability=args.min_prob,
    )

    connection = sqlite3.connect(args.db)
    connection.row_factory = sqlite3.Row
    try:
        ensure_schema(connection)
        settle_bets_and_bankroll(connection, max(args.bankroll, 0.0))
        confidence_mult = confidence_multiplier(connection)
        persist_market_odds(connection, schedule_date, games, odds_lookup, odds_source)
        persist_predictions(connection, schedule_date, evaluated)
        persist_historical_games(connection, evaluated)
        refresh_prediction_ids(connection, schedule_date, evaluated)
        refresh_prediction_ids(connection, schedule_date, value_signals)
        selected_bets = select_top_bets(
            value_signals=value_signals,
            top_n=max(args.top_n, 0),
            bankroll=max(args.bankroll, 0.0),
            max_bet_pct=clamp(args.max_bet_pct, 0.0, 1.0),
            confidence_mult=confidence_mult,
        )
        refresh_prediction_ids(connection, schedule_date, selected_bets)
        upsert_bets(connection, schedule_date, selected_bets, max(args.bankroll, 0.0))
        update_closing_lines(connection, schedule_date)
        performance = settle_bets_and_bankroll(connection, max(args.bankroll, 0.0))
        performance["confidence_multiplier"] = confidence_mult
        performance["model_type"] = "trained_logistic" if trained_artifact else "deterministic_scoring"
        hr_props_payload = run_hr_props_engine(
            connection=connection,
            data=data,
            bankroll=max(args.bankroll, 0.0),
            odds_sources=resolve_hr_sources(args),
            edge_threshold=args.hr_edge,
            top_n=max(args.hr_top_n, 0),
        )
        hr_props_payload["odds_source"] = resolve_hr_market_source(args)
        hr_props_payload = apply_correlated_hr_stake_caps(
            connection=connection,
            date_str=schedule_date,
            selected_bets=selected_bets,
            hr_props_payload=hr_props_payload,
        )
        calibration_data = update_prop_calibration_data(connection)
        hit_props, rbi_props = generate_batter_props(
            data=data,
            indexes=indexes,
            bankroll=max(args.bankroll, 0.0),
            odds_sources=resolve_hr_sources(args),
            calibration_data=calibration_data,
            top_n=8,
        )
        persist_auxiliary_prop_predictions(
            connection,
            schedule_date,
            data,
            indexes,
            hit_props,
            rbi_props,
            hr_props=hr_props_payload.get("selected_props") or [],
        )
        connection.commit()
    finally:
        connection.close()

    export_value_signals(
        args.export_json,
        schedule_date,
        odds_source,
        data,
        indexes,
        evaluated,
        value_signals,
        selected_bets,
        performance,
        hr_props_payload,
        hit_props,
        rbi_props,
        calibration_data,
    )
    print_summary(schedule_date, odds_source, evaluated, value_signals, selected_bets, performance, hr_props_payload, hit_props, rbi_props, args.show_all, args.min_edge, args.min_prob)
    print()
    print(f"SQLite updated: {args.db}")
    print(f"JSON export: {args.export_json}")


if __name__ == "__main__":
    main()
