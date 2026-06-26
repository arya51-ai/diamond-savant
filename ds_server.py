"""
Diamond Savant — Local FastAPI Backend
=======================================
Run:  uvicorn ds_server:app --reload --port 8000
Open: http://localhost:8000

Provides live MLB data, prediction persistence, automatic result grading,
and live in-game scores — all features impossible in the browser-only HTML.

Requirements: pip install fastapi uvicorn[standard] httpx aiosqlite pybaseball MLB-StatsAPI python-dotenv
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import httpx
import statsapi
from dotenv import load_dotenv
from fastapi import BackgroundTasks, Body, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from odds_ingest import is_valid_bettable_prop
from paths import (
    DB_PATH,
    EXPORT_JSON_PATH,
    FRONTEND_EXPORT_DIR,
    FRONTEND_STATIC_DIR,
    FRONTEND_HTML_DIR,
    PLAYER_DATA_JS_PATH,
    LOG_DIR,
    MANUAL_PROP_ODDS_PATH,
    RETRAIN_LOG_PATH,
    ULTIMATE_HTML_PATH,
    DASHBOARD_HTML_PATH,
)
from utils import create_jwt, decode_jwt, hash_password, normalize_username, utc_now_iso, verify_password

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
load_dotenv()  # reads .env file for ODDS_API_KEY etc.

BASE_DIR   = Path(__file__).parent
DATA_JS    = PLAYER_DATA_JS_PATH
HTML_FILE  = ULTIMATE_HTML_PATH
STATIC_DIR = FRONTEND_STATIC_DIR
STATIC_INDEX_FILE = STATIC_DIR / "index.html"
DASHBOARD_FILE = DASHBOARD_HTML_PATH
EXPORT_JSON = EXPORT_JSON_PATH
MANUAL_PROP_ODDS_FILE = MANUAL_PROP_ODDS_PATH
RETRAIN_LOG = RETRAIN_LOG_PATH
VERSION_FILE = BASE_DIR / "VERSION"

ODDS_API_KEY = os.getenv("ODDS_API_KEY", "")
SGO_API_KEY  = os.getenv("SPORTSGAMEODDS_API_KEY", "")
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "")
JWT_SECRET = os.getenv("JWT_SECRET", "diamond-savant-dev-secret")
REQUIRE_AUTH = os.getenv("DS_REQUIRE_AUTH", "").strip().lower() in {"1", "true", "yes", "on"}
LOG_LEVEL    = os.getenv("DS_LOG_LEVEL", "INFO")

logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s [DS] %(levelname)s %(message)s")
log = logging.getLogger("diamond_savant")
REPUTABLE_HR_BOOKS = {"draftkings", "fanduel"}
WEATHER_TTL_SECONDS = 15 * 60

# In-memory caches  { cache_key: (data, expires_at) }
_cache: dict[str, tuple[Any, float]] = {}


def app_version() -> str:
    try:
        return VERSION_FILE.read_text(encoding="utf-8").strip() or "0.0.0"
    except OSError:
        return "0.0.0"


# ─────────────────────────────────────────────
# Database setup
# ─────────────────────────────────────────────
def init_db():
    """Create SQLite tables if they don't exist."""
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            date        TEXT    NOT NULL,       -- YYYY-MM-DD
            game        TEXT    NOT NULL,       -- e.g. 'NYY@BOS'
            game_pk     INTEGER,
            type        TEXT    NOT NULL,       -- ML | TOTAL | HR | K | NRFI | HITS | RBI
            title       TEXT    NOT NULL,
            subtitle    TEXT,
            prob        REAL,                  -- model probability 0-1
            score       REAL,
            confidence  TEXT,
            fd_odds     REAL,
            dk_odds     REAL,
            edge_pct    REAL,
            team        TEXT,
            opponent    TEXT,
            side        TEXT,
            fair_odds   REAL,
            market_odds REAL,
            away_odds   REAL,
            home_odds   REAL,
            implied_prob REAL,
            no_vig_prob REAL,
            ev_pct      REAL,
            bookmaker   TEXT,
            kelly_pct   REAL,
            bet_size    REAL,
            is_value_bet INTEGER DEFAULT 0,
            engine      TEXT,
            detail      TEXT,
            created_at  TEXT    DEFAULT (datetime('now'))
        )
    """)
    con.execute("""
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
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS results (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER REFERENCES predictions(id),
            correct       INTEGER,             -- 1=win 0=loss NULL=pending
            actual_value  TEXT,               -- e.g. "Homer in 3rd inning"
            live_status   TEXT,               -- 'in_progress' | 'final' | 'pending'
            graded_at     TEXT,
            UNIQUE(prediction_id)
        )
    """)
    con.execute("""
        CREATE INDEX IF NOT EXISTS idx_pred_date ON predictions(date)
    """)
    con.execute("""
        CREATE INDEX IF NOT EXISTS idx_pred_game_pk ON predictions(game_pk)
    """)
    con.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_results_prediction_unique ON results(prediction_id)
    """)
    con.execute("""
        CREATE INDEX IF NOT EXISTS idx_market_odds_date ON market_odds(date)
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS players (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            player_id TEXT,
            name TEXT NOT NULL,
            normalized_name TEXT,
            team TEXT,
            bats TEXT,
            throws TEXT,
            raw_json TEXT NOT NULL,
            fetch_date TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS teams (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            team TEXT NOT NULL,
            raw_json TEXT NOT NULL,
            fetch_date TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS games (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_pk INTEGER,
            date TEXT,
            away TEXT,
            home TEXT,
            away_sp TEXT,
            home_sp TEXT,
            status TEXT,
            raw_json TEXT NOT NULL,
            fetch_date TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS standings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            team TEXT NOT NULL,
            raw_json TEXT NOT NULL,
            fetch_date TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            normalized_username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)
    con.execute("""
        CREATE INDEX IF NOT EXISTS idx_players_name ON players(normalized_name)
    """)
    con.execute("""
        CREATE INDEX IF NOT EXISTS idx_players_team ON players(team)
    """)
    con.execute("""
        CREATE INDEX IF NOT EXISTS idx_teams_team ON teams(team)
    """)
    con.execute("""
        CREATE INDEX IF NOT EXISTS idx_games_date ON games(date)
    """)
    con.execute("""
        CREATE INDEX IF NOT EXISTS idx_games_game_pk ON games(game_pk)
    """)
    con.execute("""
        CREATE INDEX IF NOT EXISTS idx_standings_team ON standings(team)
    """)
    _add_columns_if_missing(con, "predictions", {
        "user_id": "INTEGER",
        "team": "TEXT",
        "opponent": "TEXT",
        "side": "TEXT",
        "fair_odds": "REAL",
        "market_odds": "REAL",
        "away_odds": "REAL",
        "home_odds": "REAL",
        "implied_prob": "REAL",
        "no_vig_prob": "REAL",
        "ev_pct": "REAL",
        "bookmaker": "TEXT",
        "kelly_pct": "REAL",
        "bet_size": "REAL",
        "is_value_bet": "INTEGER DEFAULT 0",
        "engine": "TEXT",
    })
    for table_name in ("bets", "hr_bets", "bankroll_history"):
        exists = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone() is not None
        if exists:
            _add_columns_if_missing(con, table_name, {"user_id": "INTEGER"})
    con.commit()
    con.close()
    log.info(f"Database ready at {DB_PATH}")


def _add_columns_if_missing(con: sqlite3.Connection, table: str, columns: dict[str, str]):
    existing = {row[1] for row in con.execute(f"PRAGMA table_info({table})")}
    for name, definition in columns.items():
        if name not in existing:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


# ─────────────────────────────────────────────
# Cache helpers
# ─────────────────────────────────────────────
def cache_get(key: str) -> Any | None:
    entry = _cache.get(key)
    if entry and time.time() < entry[1]:
        return entry[0]
    return None

def cache_set(key: str, data: Any, ttl_seconds: int):
    _cache[key] = (data, time.time() + ttl_seconds)


def load_export_snapshot() -> dict[str, Any]:
    cached = cache_get("export_snapshot")
    if cached is not None:
        return cached
    if not EXPORT_JSON.exists():
        return {}
    try:
        payload = json.loads(EXPORT_JSON.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    # Flag if the export is from a prior day so the UI can warn users
    today = date.today().isoformat()
    snap_date = payload.get("date") or payload.get("scheduleDate") or ""
    if snap_date and snap_date < today:
        payload["_stale"] = True
        payload["_stale_date"] = snap_date
    cache_set("export_snapshot", payload, 15)
    return payload


def load_model_info() -> dict[str, Any]:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        exists = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='model_metadata'"
        ).fetchone() is not None
        if not exists:
            return {"models": []}
        rows = con.execute(
            """
            SELECT model_name, version, created_at, training_rows, accuracy, auc, log_loss, file_path
            FROM model_metadata
            WHERE is_active = 1
            ORDER BY model_name
            """
        ).fetchall()
        return {
            "models": [dict(row) for row in rows],
        }
    finally:
        con.close()


def load_manual_prop_odds_payload() -> dict[str, Any]:
    if not MANUAL_PROP_ODDS_FILE.exists():
        return {"raw_text": "", "entries": [], "updated_at": None}
    try:
        payload = json.loads(MANUAL_PROP_ODDS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"raw_text": "", "entries": [], "updated_at": None}
    if not isinstance(payload, dict):
        return {"raw_text": "", "entries": [], "updated_at": None}
    payload.setdefault("raw_text", "")
    payload.setdefault("entries", [])
    payload.setdefault("updated_at", None)
    return payload


def save_manual_prop_odds_payload(raw_text: str) -> dict[str, Any]:
    lines = [line.rstrip() for line in str(raw_text or "").splitlines()]
    entries = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = [part.strip() for part in stripped.split("|")]
        if len(parts) < 4:
            continue
        player, market, fd_odds, dk_odds = parts[:4]
        market = market.upper()
        if market not in {"HITS", "RBI"}:
            continue
        line_value = 0.5
        if len(parts) >= 5:
            try:
                line_value = float(parts[4])
            except ValueError:
                line_value = 0.5
        entries.append(
            {
                "player": player,
                "market": market,
                "fd_odds": fd_odds,
                "dk_odds": dk_odds,
                "line": line_value,
            }
        )
    payload = {
        "raw_text": "\n".join(lines).strip(),
        "entries": entries,
        "updated_at": utc_now_iso(),
    }
    MANUAL_PROP_ODDS_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    cache_set("manual_prop_odds", payload, 5)
    return payload


def recent_retrain_timestamp() -> str | None:
    if not RETRAIN_LOG.exists():
        return None
    try:
        return datetime.utcfromtimestamp(RETRAIN_LOG.stat().st_mtime).isoformat()
    except OSError:
        return None


def active_warnings_snapshot(con: sqlite3.Connection) -> list[str]:
    warnings: list[str] = []
    if not DATA_JS.exists():
        warnings.append("Player snapshot file is missing.")
    if not EXPORT_JSON.exists():
        warnings.append("Prediction export file is missing.")
    if not MANUAL_PROP_ODDS_FILE.exists():
        warnings.append("Manual prop odds file has not been created yet.")

    model_info = load_model_info().get("models", [])
    active_model_names = {row.get("model_name") for row in model_info}
    for required_model in ("ml", "no_hr", "prop_calibration"):
        if required_model not in active_model_names:
            warnings.append(f"Active model metadata missing for {required_model}.")

    for table_name, threshold in (("historical_games", 100), ("bets", 20), ("hr_bets", 20)):
        exists = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone() is not None
        if not exists:
            warnings.append(f"Table {table_name} is missing.")
            continue
        row_count = int(con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0] or 0)
        if row_count < threshold:
            warnings.append(f"Table {table_name} only has {row_count} rows.")
    return warnings


def health_payload() -> dict[str, Any]:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        row_counts = {}
        for table_name in ("historical_games", "bets", "hr_bets", "predictions"):
            exists = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                (table_name,),
            ).fetchone() is not None
            row_counts[table_name] = int(con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0] or 0) if exists else 0
        # Grading coverage
        total_preds  = row_counts.get("predictions", 0)
        graded_count = int(con.execute(
            "SELECT COUNT(*) FROM results WHERE correct IS NOT NULL"
        ).fetchone()[0] or 0) if con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='results'"
        ).fetchone() else 0
        last_graded_at = None
        try:
            _lg = BASE_DIR / "storage" / "logs" / "last_graded.txt"
            if _lg.exists():
                last_graded_at = _lg.read_text().strip()
        except Exception:
            pass

        # CLV coverage
        bets_total     = row_counts.get("bets", 0)
        bets_with_clv  = int(con.execute(
            "SELECT COUNT(*) FROM bets WHERE clv_pct IS NOT NULL"
        ).fetchone()[0] or 0) if con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bets'"
        ).fetchone() else 0

        payload = {
            "status": "ok",
            "version": app_version(),
            "server": "Diamond Savant FastAPI",
            "odds_key": bool(ODDS_API_KEY),
            "sgo_key": bool(SGO_API_KEY),
            "db": str(DB_PATH),
            "timestamp": utc_now_iso(),
            "models": load_model_info().get("models", []),
            "last_retraining_run": recent_retrain_timestamp(),
            "row_counts": row_counts,
            "warnings": active_warnings_snapshot(con),
            "manual_prop_odds_updated_at": load_manual_prop_odds_payload().get("updated_at"),
            "grading": {
                "total_predictions": total_preds,
                "graded": graded_count,
                "graded_pct": round(graded_count / total_preds * 100, 1) if total_preds else 0,
                "last_graded_at": last_graded_at,
            },
            "clv": {
                "total_bets": bets_total,
                "bets_with_clv": bets_with_clv,
                "clv_coverage_pct": round(bets_with_clv / bets_total * 100, 1) if bets_total else 0,
            },
        }
        return payload
    finally:
        con.close()


def weather_cache_key(lat: float, lon: float) -> str:
    return f"weather:{round(lat, 3)}:{round(lon, 3)}"


async def fetch_open_meteo_weather(lat: float, lon: float) -> dict[str, Any]:
    key = weather_cache_key(lat, lon)
    cached = cache_get(key)
    if cached is not None:
        return cached

    async with httpx.AsyncClient(timeout=8.0) as client:
        if WEATHER_API_KEY:
            response = await client.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={
                    "appid": WEATHER_API_KEY,
                    "lat": lat,
                    "lon": lon,
                    "units": "imperial",
                },
            )
            response.raise_for_status()
            payload = response.json()
            normalized = {
                "source": "openweathermap",
                "lat": lat,
                "lon": lon,
                "current": {
                    "temperature_f": (payload.get("main") or {}).get("temp"),
                    "wind_speed_10m": (payload.get("wind") or {}).get("speed"),
                    "wind_direction_10m": (payload.get("wind") or {}).get("deg"),
                    "precipitation_probability": None,
                },
                "summary": ((payload.get("weather") or [{}])[0] or {}).get("description") or "Live weather",
                "fetched_at": time.time(),
            }
        else:
            response = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,wind_speed_10m,wind_direction_10m,precipitation_probability,weathercode",
                    "temperature_unit": "fahrenheit",
                    "wind_speed_unit": "mph",
                    "timezone": "auto",
                },
            )
            response.raise_for_status()
            payload = response.json()
            current = payload.get("current", {})
            normalized = {
                "source": "open-meteo",
                "lat": lat,
                "lon": lon,
                "current": {
                    "temperature_2m": current.get("temperature_2m"),
                    "temperature_f": current.get("temperature_2m"),
                    "wind_speed_10m": current.get("wind_speed_10m"),
                    "wind_direction_10m": current.get("wind_direction_10m"),
                    "precipitation_probability": current.get("precipitation_probability"),
                    "weathercode": current.get("weathercode"),
                },
                "summary": f"{current.get('temperature_2m', '--')}F · wind {current.get('wind_speed_10m', '--')} mph",
                "fetched_at": time.time(),
            }
    cache_set(key, normalized, WEATHER_TTL_SECONDS)
    return normalized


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
}


def normalize_team_abbr(name: str | None) -> str:
    if not name:
        return ""
    text = str(name).strip()
    if text in TEAM_ALIASES:
        return TEAM_ALIASES[text]
    upper = text.upper()
    if upper in TEAM_ALIASES.values():
        return upper
    return upper[:3]


def normalize_player_name(name: str | None) -> str:
    if not name:
        return ""
    return " ".join(str(name).replace(".", " ").split()).strip().lower()


def load_core_data() -> dict[str, Any]:
    cached = cache_get("core_data")
    if cached:
        return cached
    if not DATA_JS.exists():
        return {
            "games": [],
            "teams": {},
            "players": [],
            "standings": {},
            "notables": [],
            "fetchDate": None,
            "scheduleDate": None,
        }

    raw = DATA_JS.read_text(encoding="utf-8")
    start = raw.find("=")
    end = raw.rfind("};")
    if start == -1 or end == -1:
        log.warning("Could not locate JSON wrapper in ds_player_data.js")
        return {
            "games": [],
            "teams": {},
            "players": [],
            "standings": {},
            "notables": [],
            "fetchDate": None,
            "scheduleDate": None,
        }

    try:
        parsed = json.loads(raw[start + 1 : end + 1].strip())
    except json.JSONDecodeError as exc:
        log.warning(f"Could not parse ds_player_data.js: {exc}")
        return {
            "games": [],
            "teams": {},
            "players": [],
            "standings": {},
            "notables": [],
            "fetchDate": None,
            "scheduleDate": None,
        }

    cache_set("core_data", parsed, 60)
    return parsed


def persist_core_data(core_data: dict[str, Any]):
    fetch_date = core_data.get("fetchDate") or core_data.get("scheduleDate") or datetime.utcnow().isoformat()
    con = sqlite3.connect(DB_PATH)
    try:
        con.execute("DELETE FROM players WHERE fetch_date = ?", (fetch_date,))
        con.execute("DELETE FROM teams WHERE fetch_date = ?", (fetch_date,))
        con.execute("DELETE FROM games WHERE fetch_date = ?", (fetch_date,))
        con.execute("DELETE FROM standings WHERE fetch_date = ?", (fetch_date,))

        for player in core_data.get("players") or []:
            con.execute(
                """
                INSERT INTO players (player_id, name, normalized_name, team, bats, throws, raw_json, fetch_date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    player.get("playerId") or player.get("mlbId") or player.get("savantId"),
                    player.get("name") or "",
                    normalize_player_name(player.get("name")),
                    normalize_team_abbr(player.get("team")),
                    player.get("bats"),
                    player.get("throws") or player.get("hand"),
                    json.dumps(player, ensure_ascii=True),
                    fetch_date,
                ),
            )

        for team, payload in (core_data.get("teams") or {}).items():
            con.execute(
                "INSERT INTO teams (team, raw_json, fetch_date) VALUES (?, ?, ?)",
                (normalize_team_abbr(team), json.dumps(payload, ensure_ascii=True), fetch_date),
            )

        for game in core_data.get("games") or []:
            con.execute(
                """
                INSERT INTO games (game_pk, date, away, home, away_sp, home_sp, status, raw_json, fetch_date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    game.get("gamePk"),
                    core_data.get("scheduleDate") or fetch_date,
                    normalize_team_abbr(game.get("away") or game.get("awayAbbr")),
                    normalize_team_abbr(game.get("home") or game.get("homeAbbr")),
                    game.get("awaySP"),
                    game.get("homeSP"),
                    game.get("status"),
                    json.dumps(game, ensure_ascii=True),
                    fetch_date,
                ),
            )

        for team, payload in (core_data.get("standings") or {}).items():
            con.execute(
                "INSERT INTO standings (team, raw_json, fetch_date) VALUES (?, ?, ?)",
                (normalize_team_abbr(team), json.dumps(payload, ensure_ascii=True), fetch_date),
            )

        con.commit()
    finally:
        con.close()


def safe_json_loads(value: Any) -> Any:
    if isinstance(value, str) and value.strip():
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, (dict, list)) else None


def resolve_date_param(value: Any) -> str:
    if isinstance(value, str) and value.strip():
        return value
    return datetime.today().strftime("%Y-%m-%d")


class AuthPayload(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=8, max_length=128)


class ManualOddsPayload(BaseModel):
    raw_text: str = ""


def fetch_user_by_username(username: str) -> sqlite3.Row | None:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        return con.execute(
            "SELECT * FROM users WHERE normalized_username = ?",
            (normalize_username(username),),
        ).fetchone()
    finally:
        con.close()


def create_user(username: str, password: str) -> dict[str, Any]:
    normalized = normalize_username(username)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        con.execute(
            """
            INSERT INTO users (username, normalized_username, password_hash)
            VALUES (?, ?, ?)
            """,
            (username.strip(), normalized, hash_password(password)),
        )
        con.commit()
        row = con.execute(
            "SELECT id, username, created_at FROM users WHERE normalized_username = ?",
            (normalized,),
        ).fetchone()
        return dict(row) if row else {"username": username.strip()}
    finally:
        con.close()


def build_auth_token(user: dict[str, Any]) -> str:
    return create_jwt(
        {
            "sub": str(user.get("id")),
            "username": user.get("username"),
        },
        JWT_SECRET,
        expires_in_hours=24,
    )


def read_bearer_token(authorization: str | None) -> str | None:
    header = str(authorization or "").strip()
    if not header.lower().startswith("bearer "):
        return None
    return header.split(" ", 1)[1].strip() or None


async def get_current_user(
    authorization: str | None = Header(default=None),
) -> dict[str, Any] | None:
    token = read_bearer_token(authorization)
    if not token:
        if REQUIRE_AUTH:
            raise HTTPException(status_code=401, detail="Missing bearer token")
        return None
    try:
        payload = decode_jwt(token, JWT_SECRET)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(status_code=401, detail="Missing subject")
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute(
            "SELECT id, username, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    finally:
        con.close()
    if not row:
        raise HTTPException(status_code=401, detail="User not found")
    return dict(row)


def hr_prop_is_displayable(prop: dict[str, Any]) -> bool:
    if not isinstance(prop, dict):
        return False
    if not is_valid_bettable_prop(prop):
        return False

    books = prop.get("all_books") or prop.get("books") or []
    if isinstance(books, list) and books:
        reputable_count = 0
        for book in books:
            if isinstance(book, str):
                book_name = book.strip().lower()
                if book_name in REPUTABLE_HR_BOOKS:
                    reputable_count += 1
                continue
            book_name = str(book.get("sportsbook") or book.get("book") or "").strip().lower()
            if book_name in REPUTABLE_HR_BOOKS and is_valid_bettable_prop(book):
                reputable_count += 1
        if reputable_count >= 1:
            return True

    book_name = str(prop.get("best_book") or prop.get("sportsbook") or "").strip().lower()
    return book_name in REPUTABLE_HR_BOOKS


# ─────────────────────────────────────────────
# MLB data helpers
# ─────────────────────────────────────────────
def fetch_schedule_sync(date_str: str) -> list[dict]:
    """Fetch today's schedule with probable pitchers + live status."""
    cached = cache_get(f"sched_{date_str}")
    if cached:
        return cached

    try:
        raw = statsapi.schedule(date=date_str, sportId=1)
    except Exception as e:
        log.warning(f"Schedule fetch failed: {e}")
        return []

    games = []
    for g in raw:
        games.append({
            "gamePk":     g.get("game_id"),
            "away":       g.get("away_name", ""),
            "home":       g.get("home_name", ""),
            "awayAbbr":   g.get("away_abbreviation", ""),
            "homeAbbr":   g.get("home_abbreviation", ""),
            "time":       g.get("game_datetime", ""),
            "status":     g.get("status", ""),
            "awaySP":     g.get("away_probable_pitcher", "TBD"),
            "homeSP":     g.get("home_probable_pitcher", "TBD"),
            "venue":      g.get("venue_name", ""),
            # Linescore — populated once game starts
            "awayScore":  g.get("away_score"),
            "homeScore":  g.get("home_score"),
            "inning":     g.get("current_inning"),
            "inningHalf": g.get("inning_state"),  # "Top" / "Bottom" / "Middle"
        })

    cache_set(f"sched_{date_str}", games, 120)  # 2-min TTL
    return games


async def fetch_live_game(game_pk: int) -> dict:
    """
    Pull real-time linescore + play-by-play from MLB's live feed.
    This is CORS-blocked in the browser — only possible server-side.
    """
    cached = cache_get(f"live_{game_pk}")
    if cached:
        return cached

    url = f"https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live"
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            r = await client.get(url)
            r.raise_for_status()
            data = r.json()
    except Exception as e:
        log.warning(f"Live feed failed for {game_pk}: {e}")
        return {}

    linescore = data.get("liveData", {}).get("linescore", {})
    plays     = data.get("liveData", {}).get("plays", {})
    boxscore  = data.get("liveData", {}).get("boxscore", {})

    # Extract scoring plays for HR detection
    scoring_plays_idx = plays.get("scoringPlays", [])
    all_plays         = plays.get("allPlays", [])
    scoring_plays = [all_plays[i] for i in scoring_plays_idx if i < len(all_plays)]

    home_runs = []
    for play in scoring_plays:
        result = play.get("result", {})
        if "home run" in result.get("description", "").lower():
            batter = play.get("matchup", {}).get("batter", {}).get("fullName", "")
            inning = play.get("about", {}).get("inning", "?")
            home_runs.append({"batter": batter, "inning": inning, "desc": result.get("description", "")})

    # Current batter info (useful for "your signal is up NOW" alert)
    current_play = plays.get("currentPlay", {})
    current_batter = current_play.get("matchup", {}).get("batter", {}).get("fullName", "")

    result = {
        "gamePk":        game_pk,
        "status":        data.get("gameData", {}).get("status", {}).get("detailedState", ""),
        "inning":        linescore.get("currentInning"),
        "inningHalf":    linescore.get("inningHalf", ""),
        "awayScore":     linescore.get("teams", {}).get("away", {}).get("runs"),
        "homeScore":     linescore.get("teams", {}).get("home", {}).get("runs"),
        "awayHits":      linescore.get("teams", {}).get("away", {}).get("hits"),
        "homeHits":      linescore.get("teams", {}).get("home", {}).get("hits"),
        "outs":          linescore.get("outs"),
        "balls":         linescore.get("balls"),
        "strikes":       linescore.get("strikes"),
        "homeRuns":      home_runs,          # list of HRs in this game
        "currentBatter": current_batter,
        "fetchedAt":     time.time(),
    }

    # Short TTL — live games update every pitch
    status = result["status"].lower()
    ttl = 30 if "progress" in status or "live" in status else 300
    cache_set(f"live_{game_pk}", result, ttl)
    return result


async def fetch_odds_proxy(date_str: str) -> dict:
    """Proxy live odds — SGO primary (1,000 req/hr), The Odds API fallback (500 req/mo).
    Cache TTL: 3,600 s (1 hour) to conserve Odds API quota.
    """
    cache_key = f"odds_{date_str}"
    cached = cache_get(cache_key)
    if cached:
        return cached

    # ── Tier 1: SportsGameOdds (primary — generous quota) ────────────────────
    if SGO_API_KEY:
        try:
            from odds_ingest import fetch_sportsgameodds_events, parse_moneyline_sgo_payload
            events = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: fetch_sportsgameodds_events(SGO_API_KEY, ("fanduel", "draftkings"))
            )
            parsed = parse_moneyline_sgo_payload(events, target_date=date_str)
            if parsed:
                # Normalize to The Odds API-compatible format for frontend reuse
                data = []
                for (away, home), info in parsed.items():
                    books_list = []
                    for book_name, book_data in info.get("books", {}).items():
                        books_list.append({
                            "key": book_name, "title": book_name.title(),
                            "markets": [{"key": "h2h", "outcomes": [
                                {"name": away, "price": book_data.get("away_odds")},
                                {"name": home, "price": book_data.get("home_odds")},
                            ]}],
                        })
                    data.append({
                        "away_team": away, "home_team": home,
                        "commence_time": info.get("commence_time", ""),
                        "bookmakers": books_list,
                    })
                result = {"data": data, "source": "sportsgameodds", "remaining": "unlimited"}
                cache_set(cache_key, result, 3600)  # 1-hour TTL
                return result
        except Exception as e:
            log.warning(f"SGO odds fetch failed, falling back to Odds API: {e}")

    # ── Tier 2: The Odds API (fallback — preserve 500 req/mo quota) ──────────
    if not ODDS_API_KEY:
        return {"error": "No odds API keys configured", "data": []}
    url = (
        f"https://api.the-odds-api.com/v4/sports/baseball_mlb/odds/"
        f"?apiKey={ODDS_API_KEY}&regions=us&markets=h2h,totals"
        f"&oddsFormat=american&bookmakers=fanduel,draftkings"
    )
    try:
        async with httpx.AsyncClient(timeout=10, verify=False) as client:
            r = await client.get(url)
            remaining = r.headers.get("x-requests-remaining", "?")
            data = r.json()
            result = {"data": data, "source": "odds_api", "remaining": remaining}
            cache_set(cache_key, result, 3600)  # 1-hour TTL — conserve monthly quota
            return result
    except Exception as e:
        log.error(f"Odds API failed: {e}")
        return {"error": str(e), "data": []}


# ─────────────────────────────────────────────
# Prediction grading
# ─────────────────────────────────────────────
async def grade_predictions(date_str: str):
    """
    Called automatically after each live-scores poll.
    Checks each pending prediction against real game results.
    """
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        # Get all ungraded predictions for this date
        preds = con.execute("""
            SELECT p.* FROM predictions p
            LEFT JOIN results r ON r.prediction_id = p.id
            WHERE p.date = ? AND (r.correct IS NULL OR r.live_status = 'in_progress')
            ORDER BY p.id
        """, (date_str,)).fetchall()

        if not preds:
            return

        # Get live data for each unique gamePk
        game_pks = list({p["game_pk"] for p in preds if p["game_pk"]})
        live_data: dict[int, dict] = {}
        for pk in game_pks:
            try:
                data = await fetch_live_game(pk)
                if data:
                    live_data[pk] = data
            except Exception as e:
                log.warning(f"Grade: live feed error for {pk}: {e}")

        for pred in preds:
            pk    = pred["game_pk"]
            ptype = pred["type"].upper()
            title = pred["title"]
            live  = live_data.get(pk, {})
            if not live:
                continue

            status     = live.get("status", "")
            is_final   = "final" in status.lower() or "game over" in status.lower()
            in_progress= "progress" in status.lower() or "live" in status.lower()

            correct      = None
            actual_value = None
            live_status  = "in_progress" if in_progress else ("final" if is_final else "pending")

            away_score = live.get("awayScore") or 0
            home_score = live.get("homeScore") or 0
            total_runs = (away_score or 0) + (home_score or 0)

            if ptype == "HR":
                # Match by MLB player ID stored at prediction time, fall back to name
                player_mlb_id = pred["detail"] and json.loads(pred["detail"] or "{}").get("mlb_id") if pred["detail"] else None
                hrs = live.get("homeRuns", [])
                hr_batters     = [h["batter"] for h in hrs]
                hr_batter_ids  = [h.get("batterId") for h in hrs]

                if player_mlb_id and hr_batter_ids:
                    hit_hr = player_mlb_id in [str(x) for x in hr_batter_ids if x]
                else:
                    # Fallback: exact last-name match (safer than substring)
                    player_name = title.split(" HR")[0].strip()
                    last_name   = player_name.split()[-1].lower() if player_name else ""
                    hit_hr = any(
                        last_name and last_name == h.lower().split()[-1]
                        for h in hr_batters
                    )
                if hit_hr:
                    correct      = 1
                    actual_value = f"Homered ({', '.join(hr_batters)})"
                elif is_final:
                    correct      = 0
                    actual_value = f"No HR (HRs: {', '.join(hr_batters) or 'none'})"

            elif ptype == "NRFI":
                # No run first inning — grade once we're past inning 1
                inning     = live.get("inning") or 0
                inning_top = live.get("inningState", "").lower() in ("bottom", "end", "middle")
                # Safe to grade: we're in inning 2+ or the game ended
                past_first = (inning > 1) or (inning == 1 and inning_top) or is_final
                if past_first:
                    # inningScores is a list of {inning, home, away} if the feed includes it
                    inning_scores = live.get("inningScores", [])
                    if inning_scores:
                        first = next((s for s in inning_scores if s.get("inning") == 1), None)
                        if first:
                            runs_1st = (first.get("home") or 0) + (first.get("away") or 0)
                            nrfi_hit = runs_1st == 0
                            correct  = 1 if nrfi_hit else 0
                            actual_value = f"1st inning: {first.get('away',0)}-{first.get('home',0)} runs"
                    else:
                        # Feed doesn't have per-inning breakdown — use score proxy only for finals
                        if is_final and away_score == 0 and home_score == 0:
                            correct      = 1
                            actual_value = "Final 0-0 — NRFI hit"
                        elif is_final:
                            # Can't reliably determine from final score alone — leave ungraded
                            actual_value = f"Final {away_score}-{home_score} — inning data unavailable"

            elif ptype == "ML":
                # Game winner
                lean_home = "home" in (pred["subtitle"] or "").lower() or (
                    pred["game"].split("@")[1].strip() in (pred["title"] or "")
                    if "@" in (pred["game"] or "") else False
                )
                if is_final:
                    picked_won = (lean_home and home_score > away_score) or \
                                 (not lean_home and away_score > home_score)
                    correct      = 1 if picked_won else 0
                    actual_value = f"Final: {away_score}-{home_score}"

            elif ptype == "TOTAL":
                lean_over = "over" in (pred["subtitle"] or "").lower()
                # Extract line from title e.g. "Over 8.5"
                match = re.search(r"(\d+\.?\d*)", pred["title"] or "")
                line  = float(match.group(1)) if match else None
                if is_final and line is not None:
                    went_over = total_runs > line
                    correct   = 1 if (lean_over == went_over) else 0
                    actual_value = f"Total: {total_runs} runs (line {line})"

            elif ptype in ("HITS", "K"):
                # Player props — need full box score (check manually for now)
                if is_final:
                    actual_value = "Game final — check box score"

            # Upsert result
            con.execute("""
                INSERT INTO results (prediction_id, correct, actual_value, live_status, graded_at)
                VALUES (?, ?, ?, ?, datetime('now'))
                ON CONFLICT(prediction_id) DO UPDATE SET
                    correct      = excluded.correct,
                    actual_value = excluded.actual_value,
                    live_status  = excluded.live_status,
                    graded_at    = excluded.graded_at
            """, (pred["id"], correct, actual_value, live_status))

        con.commit()
        graded_count = sum(1 for p in preds if live_data.get(p["game_pk"]))
        log.info(f"Grading complete for {date_str} — {graded_count} checked, {len(preds)} pending")
    finally:
        con.close()
    # Persist last-graded timestamp so health endpoint can surface it
    try:
        with open(BASE_DIR / "storage" / "logs" / "last_graded.txt", "w") as _f:
            _f.write(datetime.utcnow().isoformat())
    except Exception:
        pass


# ─────────────────────────────────────────────
# Background poller
# ─────────────────────────────────────────────
_poller_task:     asyncio.Task | None = None
_clv_lineup_task: asyncio.Task | None = None

async def live_score_poller():
    """Polls live scores every 60s during game hours (12pm–midnight ET)."""
    while True:
        await asyncio.sleep(60)
        now_et = datetime.utcnow() - timedelta(hours=4)  # rough ET offset
        if 12 <= now_et.hour <= 24:
            today = date.today().isoformat()
            try:
                await grade_predictions(today)
                log.debug("Live grade cycle complete")
            except Exception as e:
                log.warning(f"Poller error: {e}")


async def clv_and_lineup_poller():
    """
    Runs every 5 minutes during game hours.
    - Captures closing odds for games starting within the next 15 minutes
    - Fetches confirmed lineups for games starting within 90 minutes
    Both use MLB StatsAPI + SportsGameOdds (no Odds API quota spent).
    """
    while True:
        await asyncio.sleep(300)  # 5-minute cadence
        now_utc = datetime.utcnow()
        now_et  = now_utc - timedelta(hours=4)
        if not (11 <= now_et.hour <= 24):
            continue

        today = date.today().isoformat()
        try:
            await asyncio.get_event_loop().run_in_executor(None, lambda: _run_clv_capture(today))
        except Exception as e:
            log.warning(f"CLV/lineup poller error: {e}")


def _run_clv_capture(today: str) -> None:
    """Synchronous worker — fetch closing odds and confirmed lineups."""
    from odds_ingest import fetch_closing_odds
    try:
        from fetch_mlb_data import fetch_confirmed_lineups
        _has_lineup_fetcher = True
    except ImportError:
        _has_lineup_fetcher = False

    import statsapi
    now_utc = datetime.utcnow()

    try:
        schedule = statsapi.schedule(start_date=today, end_date=today)
    except Exception as e:
        log.warning(f"CLV capture: StatsAPI schedule failed: {e}")
        return

    with _conn() as conn:
        for g in schedule:
            game_pk = g.get("game_id")
            status  = g.get("status", "")
            if not game_pk:
                continue

            # ── Closing odds capture ──────────────────────────────────────
            # Trigger within 15 minutes of scheduled start
            try:
                game_dt = None
                dt_str  = g.get("game_datetime", "")
                if dt_str:
                    game_dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).replace(tzinfo=None)
                minutes_to_start = ((game_dt - now_utc).total_seconds() / 60) if game_dt else 999
            except Exception:
                minutes_to_start = 999

            already_captured = conn.execute(
                "SELECT clv_captured FROM historical_games WHERE game_pk=?", (game_pk,)
            ).fetchone()
            clv_captured = (already_captured[0] or 0) if already_captured else 0

            if 0 <= minutes_to_start <= 15 and not clv_captured:
                away = g.get("away_name", "")
                home = g.get("home_name", "")
                closing = fetch_closing_odds(away, home)
                if closing:
                    # Update bets that have this game_pk
                    bets = conn.execute(
                        "SELECT id, side, bet_odds FROM bets WHERE game_pk=? AND closing_odds IS NULL",
                        (game_pk,)
                    ).fetchall()
                    for bet_id, side, bet_odds in bets:
                        # Determine which side's odds to use as closing line
                        if side and side.lower() in ("home", home.lower()):
                            cl_odds = closing.get("home_ml")
                            cl_impl = closing.get("home_no_vig")
                        else:
                            cl_odds = closing.get("away_ml")
                            cl_impl = closing.get("away_no_vig")
                        if cl_odds is None:
                            continue
                        clv_pct = None
                        if bet_odds and cl_impl:
                            from make_predictions import american_to_implied
                            bet_impl = american_to_implied(bet_odds)
                            if bet_impl and cl_impl:
                                clv_pct = (bet_impl - cl_impl) * 100
                        conn.execute(
                            "UPDATE bets SET closing_odds=?, clv_pct=? WHERE id=?",
                            (cl_odds, clv_pct, bet_id)
                        )
                    conn.execute(
                        "UPDATE historical_games SET clv_captured=1 WHERE game_pk=?", (game_pk,)
                    )
                    conn.commit()
                    log.info(f"CLV captured for {away}@{home} (game {game_pk}): {closing.get('source')}")

            # ── Confirmed lineup fetch ────────────────────────────────────
            # Trigger within 90 minutes of start for Scheduled/Pre-Game status
            if _has_lineup_fetcher and minutes_to_start <= 90 and "Final" not in status:
                existing = conn.execute(
                    "SELECT lineup_source FROM historical_games WHERE game_pk=?", (game_pk,)
                ).fetchone()
                if not existing or not existing[0] or existing[0] == "projected":
                    lineup_data = fetch_confirmed_lineups(int(game_pk))
                    if lineup_data.get("confirmed") and lineup_data.get("home"):
                        import json as _json
                        conn.execute(
                            "UPDATE historical_games SET lineup_source=?, lineup_confirmed_at=datetime('now') WHERE game_pk=?",
                            ("confirmed", game_pk)
                        )
                        conn.commit()
                        log.info(f"Confirmed lineup stored for game {game_pk} ({lineup_data.get('away_name')}@{lineup_data.get('home_name')})")


# ─────────────────────────────────────────────
# App lifecycle
# ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _poller_task, _clv_lineup_task
    init_db()
    try:
        persist_core_data(load_core_data())
    except Exception as exc:
        log.warning(f"Core data persistence skipped: {exc}")
    _poller_task     = asyncio.create_task(live_score_poller())
    _clv_lineup_task = asyncio.create_task(clv_and_lineup_poller())
    log.info("═══ Diamond Savant server started ═══")
    log.info(f"  Dashboard:  http://localhost:8000")
    log.info(f"  API docs:   http://localhost:8000/docs")
    log.info(f"  Odds key:   {'✅ loaded' if ODDS_API_KEY else '❌ not set (add to .env)'}")
    log.info(f"  SGO key:    {'✅ loaded' if SGO_API_KEY else '❌ not set (add to .env)'}")
    log.info(f"  CLV+lineup poller: ✅ running (5-min cadence)")
    yield
    if _poller_task:
        _poller_task.cancel()
    if _clv_lineup_task:
        _clv_lineup_task.cancel()


app = FastAPI(title="Diamond Savant API", version=app_version(), lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # localhost only in practice
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve modular static assets when available.
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if FRONTEND_EXPORT_DIR.exists():
    app.mount("/generated", StaticFiles(directory=str(FRONTEND_EXPORT_DIR)), name="generated")


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.get("/")
async def serve_dashboard():
    """Serve the full Diamond Savant dashboard by default."""
    if HTML_FILE.exists():
        return FileResponse(str(HTML_FILE), media_type="text/html")
    if STATIC_INDEX_FILE.exists():
        return FileResponse(str(STATIC_INDEX_FILE), media_type="text/html")
    raise HTTPException(404, "Dashboard HTML not found")


@app.get("/legacy")
async def serve_legacy_dashboard():
    if not HTML_FILE.exists():
        raise HTTPException(404, "DiamondSavant_Ultimate.html not found")
    return FileResponse(str(HTML_FILE), media_type="text/html")


@app.get("/app")
async def serve_modular_dashboard():
    if not STATIC_INDEX_FILE.exists():
        raise HTTPException(404, "static/index.html not found")
    return FileResponse(str(STATIC_INDEX_FILE), media_type="text/html")


@app.get("/ds_value_signals.json")
async def serve_export_json():
    if not EXPORT_JSON.exists():
        raise HTTPException(404, "ds_value_signals.json not found")
    return FileResponse(str(EXPORT_JSON), media_type="application/json")


@app.get("/ds_player_data.js")
async def serve_player_data_js():
    if not DATA_JS.exists():
        raise HTTPException(404, "ds_player_data.js not found")
    return FileResponse(str(DATA_JS), media_type="application/javascript")


@app.get("/calibration_report.html")
async def serve_calibration_report():
    report = EXPORT_JSON.parent / "calibration_report.html"
    if not report.exists():
        raise HTTPException(404, "calibration_report.html not found — run scripts/calibration_report.py")
    return FileResponse(str(report), media_type="text/html")


@app.get("/pitcher_arsenal.json")
async def serve_pitcher_arsenal():
    arsenal = EXPORT_JSON.parent / "pitcher_arsenal.json"
    if not arsenal.exists():
        raise HTTPException(404, "pitcher_arsenal.json not found — run scripts/ingest_pitches.py --arsenal")
    return FileResponse(str(arsenal), media_type="application/json")


@app.get("/batter_zones.json")
async def serve_batter_zones():
    bz = EXPORT_JSON.parent / "batter_zones.json"
    if not bz.exists():
        raise HTTPException(404, "batter_zones.json not found — run scripts/ingest_pitches.py --batterzones")
    return FileResponse(str(bz), media_type="application/json")


@app.get("/homer_alignment.json")
async def serve_homer_alignment():
    ha = EXPORT_JSON.parent / "homer_alignment.json"
    if not ha.exists():
        raise HTTPException(404, "homer_alignment.json not found — run scripts/homer_alignment.py --today")
    return FileResponse(str(ha), media_type="application/json")


@app.get("/homer_track_record.json")
async def serve_homer_track_record():
    """Live production track record for the Homer Alignment board, from the graded signal log.
    Honest by construction: reports the backtested expectation (validated, leak-free) alongside the
    LIVE settled record, which starts empty and accumulates daily. Never fabricates a hit-rate from
    zero settled signals — surfaces an 'accumulating' state until the sample is meaningful."""
    import csv as _csv
    log_path = BASE_DIR / "storage/homer_signals_log.csv"
    backtest = {"lift": 2.13, "pick_hr_rate": 0.224, "base_hr_rate": 0.105, "n": 290,
                "note": "top-10 daily signals, train<2026-05-01 → test, no leakage"}
    if not log_path.exists():
        return JSONResponse({"available": False, "logged": 0, "settled": 0, "backtest": backtest})
    try:
        rows = list(_csv.DictReader(log_path.open()))
    except Exception:
        return JSONResponse({"available": False, "logged": 0, "settled": 0, "backtest": backtest})
    settled = [r for r in rows if r.get("result") in ("HR", "no")]
    hits = sum(1 for r in settled if r.get("result") == "HR")
    n_settled = len(settled)
    return JSONResponse({
        "available": True,
        "logged": len(rows),
        "pending": sum(1 for r in rows if r.get("result") == "pending"),
        "settled": n_settled,
        "hits": hits,
        "live_hr_rate": round(hits / n_settled, 4) if n_settled else None,
        "live_lift": round((hits / n_settled) / backtest["base_hr_rate"], 2) if n_settled else None,
        # CLV-style honesty flag: a board hit-rate needs a real sample before it proves anything.
        "small_sample": n_settled < 30,
        "accumulating": n_settled == 0,
        "backtest": backtest,
    })


@app.get("/dashboard")
async def serve_realtime_dashboard():
    """Serve the standalone real-time betting dashboard."""
    return FileResponse(str(DASHBOARD_FILE), media_type="text/html")


@app.get("/api/health")
async def health():
    """Operational health snapshot for the dashboard and admin page."""
    return health_payload()


@app.get("/health")
async def health_alias():
    return health_payload()


@app.get("/api/pipeline-status")
async def pipeline_status():
    """
    Lightweight endpoint for the frontend to poll (~every 30s).
    Returns the mtime of the export snapshot so the dashboard can auto-refresh
    when make_predictions.py finishes writing a new export. Also surfaces
    model readiness and the last line of start.log for pipeline progress.
    """
    snap_mtime: float | None = None
    snap_date: str | None = None
    if EXPORT_JSON.exists():
        try:
            snap_mtime = EXPORT_JSON.stat().st_mtime
            raw = json.loads(EXPORT_JSON.read_text(encoding="utf-8"))
            snap_date = raw.get("date") or raw.get("scheduleDate")
        except Exception:
            pass

    required_models = [
        BASE_DIR / "ds_trained_model.pkl",
        BASE_DIR / "no_hr_model.pkl",
    ]
    models_ready = all(p.exists() for p in required_models)

    log_tail: str | None = None
    try:
        start_log = LOG_DIR / "start.log"
        if start_log.exists():
            lines = start_log.read_text(encoding="utf-8", errors="replace").splitlines()
            log_tail = next((l.strip() for l in reversed(lines) if l.strip()), None)
    except Exception:
        pass

    last_graded_at: str | None = None
    try:
        _lg = BASE_DIR / "storage" / "logs" / "last_graded.txt"
        if _lg.exists():
            last_graded_at = _lg.read_text(encoding="utf-8").strip()
    except Exception:
        pass

    return {
        "snapshot_mtime": snap_mtime,
        "snapshot_date": snap_date,
        "models_ready": models_ready,
        "log_tail": log_tail,
        "last_graded_at": last_graded_at,
        "server_time": utc_now_iso(),
    }


@app.post("/auth/register")
async def register_user(payload: AuthPayload):
    existing = fetch_user_by_username(payload.username)
    if existing:
        raise HTTPException(status_code=409, detail="Username already exists")
    user = create_user(payload.username, payload.password)
    return {
        "status": "registered",
        "user": user,
        "token": build_auth_token(user),
    }


@app.post("/auth/login")
async def login_user(payload: AuthPayload):
    user = fetch_user_by_username(payload.username)
    if not user or not verify_password(payload.password, str(user["password_hash"])):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    public_user = {"id": user["id"], "username": user["username"], "created_at": user["created_at"]}
    return {
        "status": "ok",
        "user": public_user,
        "token": build_auth_token(public_user),
    }


@app.get("/api/manual-odds")
async def get_manual_odds(user: dict[str, Any] | None = Depends(get_current_user)):
    cached = cache_get("manual_prop_odds")
    if cached is not None:
        return cached
    payload = load_manual_prop_odds_payload()
    cache_set("manual_prop_odds", payload, 5)
    return payload


@app.post("/api/manual-odds")
async def save_manual_odds(payload: ManualOddsPayload, user: dict[str, Any] | None = Depends(get_current_user)):
    saved = save_manual_prop_odds_payload(payload.raw_text)
    return {
        "status": "saved",
        "entries": len(saved.get("entries") or []),
        "updated_at": saved.get("updated_at"),
    }


@app.get("/admin")
async def admin_page(user: dict[str, Any] | None = Depends(get_current_user)):
    snapshot = health_payload()
    warnings_html = "".join(f"<li>{warning}</li>" for warning in snapshot.get("warnings") or []) or "<li>No active warnings.</li>"
    model_rows = "".join(
        f"<tr><td>{row.get('model_name')}</td><td>{row.get('version')}</td><td>{row.get('training_rows') or '--'}</td><td>{row.get('created_at') or '--'}</td></tr>"
        for row in snapshot.get("models") or []
    ) or "<tr><td colspan='4'>No active models</td></tr>"
    row_counts = snapshot.get("row_counts") or {}
    html = f"""
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <title>Diamond Savant Admin</title>
      <style>
        body{{font-family:ui-sans-serif,system-ui,sans-serif;background:#0b1220;color:#e5eefb;margin:0;padding:24px}}
        .wrap{{max-width:1100px;margin:0 auto}}
        .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;margin-bottom:20px}}
        .card{{background:#111a2b;border:1px solid #22314d;border-radius:16px;padding:18px}}
        table{{width:100%;border-collapse:collapse;background:#111a2b;border-radius:16px;overflow:hidden}}
        th,td{{padding:10px 12px;border-bottom:1px solid #22314d;text-align:left}}
        th{{color:#8fb3d9;font-size:12px;text-transform:uppercase;letter-spacing:.08em}}
        code,pre{{background:#0b1220;padding:2px 5px;border-radius:6px}}
      </style>
    </head>
    <body>
      <div class="wrap">
        <h1>Diamond Savant Admin</h1>
        <div class="grid">
          <div class="card"><strong>Status</strong><div>{snapshot.get("status")}</div></div>
          <div class="card"><strong>Version</strong><div>{snapshot.get("version")}</div></div>
          <div class="card"><strong>Last retrain</strong><div>{snapshot.get("last_retraining_run") or '--'}</div></div>
          <div class="card"><strong>Historical games</strong><div>{row_counts.get("historical_games", 0)}</div></div>
          <div class="card"><strong>Settled bet rows</strong><div>{row_counts.get("bets", 0)} ML/K/NRFI · {row_counts.get("hr_bets", 0)} HR</div></div>
        </div>
        <div class="card" style="margin-bottom:20px">
          <strong>Warnings</strong>
          <ul>{warnings_html}</ul>
        </div>
        <table>
          <thead><tr><th>Model</th><th>Version</th><th>Rows</th><th>Created</th></tr></thead>
          <tbody>{model_rows}</tbody>
        </table>
        <div class="card" style="margin-top:20px">
          <strong>Manual Prop Odds</strong>
          <div>Updated: {snapshot.get("manual_prop_odds_updated_at") or '--'}</div>
        </div>
      </div>
    </body>
    </html>
    """
    return HTMLResponse(html)


@app.get("/api/games")
async def get_games(date: str = Query(default=None)):
    """Today's schedule with probable pitchers and current scores."""
    date_str = resolve_date_param(date)
    try:
        games = await asyncio.get_event_loop().run_in_executor(
            None, fetch_schedule_sync, date_str
        )
        return {"date": date_str, "games": games, "count": len(games)}
    except Exception as e:
        log.error(f"/api/games error: {e}")
        raise HTTPException(500, str(e))


@app.get("/api/live/{game_pk}")
async def get_live_game(game_pk: int):
    """
    Real-time linescore + HR log for a specific game.
    This endpoint is the crown jewel — CORS blocks this in the browser entirely.
    Poll every 30–60s during live games.
    """
    data = await fetch_live_game(game_pk)
    if not data:
        raise HTTPException(503, "Live feed unavailable")
    return data


@app.get("/api/live-all")
async def get_all_live_games(date: str = Query(default=None)):
    """Live scores for ALL games today — one call from the dashboard."""
    date_str = resolve_date_param(date)
    games    = await asyncio.get_event_loop().run_in_executor(
        None, fetch_schedule_sync, date_str
    )
    live_games = [g for g in games if g.get("status") in
                  ("In Progress", "Final", "Game Over", "Pre-Game")]

    tasks = [fetch_live_game(g["gamePk"]) for g in live_games if g.get("gamePk")]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    live_map = {}
    for g, r in zip(live_games, results):
        if isinstance(r, dict) and r:
            live_map[g["gamePk"]] = r

    return {"date": date_str, "live": live_map}


@app.get("/api/odds")
async def get_odds(date: str = Query(default=None)):
    """Proxy Odds API — keeps your API key out of the browser."""
    date_str = resolve_date_param(date)
    return await fetch_odds_proxy(date_str)


@app.get("/api/weather")
async def get_weather(lat: float = Query(...), lon: float = Query(...), user: dict[str, Any] | None = Depends(get_current_user)):
    """Open-Meteo weather endpoint with local caching and graceful fallback."""
    try:
        return await fetch_open_meteo_weather(lat, lon)
    except Exception as exc:
        log.warning(f"/api/weather unavailable for {lat},{lon}: {exc}")
        return {
            "source": "unavailable",
            "lat": lat,
            "lon": lon,
            "current": None,
            "summary": "Weather data unavailable",
            "fetched_at": time.time(),
        }


@app.get("/api/player-data")
async def get_player_data(user: dict[str, Any] | None = Depends(get_current_user)):
    """
    Serve ds_player_data.js content as JSON.
    Falls back gracefully if the file hasn't been generated yet.
    """
    payload = load_core_data()
    if not payload.get("fetchDate") and not payload.get("games"):
        return JSONResponse({"error": "ds_player_data.js not found or unreadable — run fetch_mlb_data.py first"}, 503)
    return payload


@app.get("/api/core-data")
async def get_core_data(user: dict[str, Any] | None = Depends(get_current_user)):
    payload = load_core_data()
    try:
        persist_core_data(payload)
    except Exception as exc:
        log.warning(f"Core data sync failed: {exc}")
    return {
        "games": payload.get("games", []),
        "teams": payload.get("teams", {}),
        "players": payload.get("players", []),
        "standings": payload.get("standings", {}),
        "notables": payload.get("notables", []),
        "fetchDate": payload.get("fetchDate"),
        "scheduleDate": payload.get("scheduleDate"),
        "weather": {},
    }


# ─────────────────────────────────────────────
# Prediction tracking endpoints
# ─────────────────────────────────────────────

class PredictionBatch(BaseModel):
    date:        str
    predictions: list[dict]  # each must have: game, gamePk, type, title, prob, score, confidence


@app.post("/api/predictions")
async def save_predictions(batch: PredictionBatch, background_tasks: BackgroundTasks, user: dict[str, Any] | None = Depends(get_current_user)):
    """
    Called by the HTML dashboard on page load with today's computed predictions.
    Saves them to SQLite so we can grade them later against real results.
    Skips duplicates (same date + game + type + title).
    """
    con = sqlite3.connect(DB_PATH)
    saved = 0
    for p in batch.predictions:
        try:
            con.execute("""
                INSERT OR IGNORE INTO predictions
                    (date, game, game_pk, type, title, subtitle, prob, score, confidence,
                     user_id,
                     fd_odds, dk_odds, edge_pct, detail)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                batch.date,
                p.get("game", ""),
                p.get("gamePk"),
                p.get("type", ""),
                p.get("title", ""),
                p.get("subtitle", ""),
                p.get("prob"),
                p.get("score"),
                p.get("confidence", ""),
                (user or {}).get("id"),
                p.get("fdOdds"),
                p.get("dkOdds"),
                p.get("edge"),
                p.get("detail", ""),
            ))
            saved += con.execute("SELECT changes()").fetchone()[0]
        except Exception as e:
            log.warning(f"Save prediction failed: {e} | {p}")
    con.commit()
    con.close()

    # Kick off immediate grading attempt in background
    background_tasks.add_task(grade_predictions, batch.date)

    log.info(f"Saved {saved}/{len(batch.predictions)} predictions for {batch.date}")
    return {"saved": saved, "total": len(batch.predictions)}


@app.get("/api/predictions")
async def get_predictions(date: str = Query(default=None), days: int = Query(default=7), user: dict[str, Any] | None = Depends(get_current_user)):
    """
    Return predictions + results for a date range.
    Default: last 7 days — used for the Accuracy Tracker panel.
    """
    end_date   = resolve_date_param(date)
    start_date = (datetime.fromisoformat(end_date) - timedelta(days=days - 1)).strftime("%Y-%m-%d")

    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row

    rows = con.execute("""
        SELECT p.*, r.correct, r.actual_value, r.live_status, r.graded_at
        FROM predictions p
        LEFT JOIN results r ON r.prediction_id = p.id
        WHERE p.date BETWEEN ? AND ?
        ORDER BY p.date DESC, p.score DESC
    """, (start_date, end_date)).fetchall()

    con.close()

    predictions = [dict(row) for row in rows]

    # Summary stats
    graded = [p for p in predictions if p["correct"] is not None]
    wins   = sum(1 for p in graded if p["correct"] == 1)
    by_type: dict[str, dict] = {}
    for p in graded:
        t = p["type"]
        if t not in by_type:
            by_type[t] = {"wins": 0, "total": 0}
        by_type[t]["total"] += 1
        if p["correct"] == 1:
            by_type[t]["wins"] += 1

    return {
        "predictions":  predictions,
        "summary": {
            "total":   len(predictions),
            "graded":  len(graded),
            "pending": len(predictions) - len(graded),
            "wins":    wins,
            "losses":  len(graded) - wins,
            "win_rate": round(wins / len(graded) * 100, 1) if graded else None,
            "by_type": by_type,
        },
        "date_range": {"start": start_date, "end": end_date},
    }


def get_latest_bankroll_snapshot(con: sqlite3.Connection) -> dict[str, Any] | None:
    exists = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bankroll_history'"
    ).fetchone() is not None
    if not exists:
        return None
    row = con.execute("SELECT * FROM bankroll_history ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


def trailing_pnl_series(
    con: sqlite3.Connection,
    query: str,
    params: tuple[Any, ...] = (),
    days: int = 7,
) -> list[dict[str, Any]]:
    rows = con.execute(query, params).fetchall()
    by_date = {str(row["date"]): float(row["pnl"] or 0.0) for row in rows}
    today = datetime.utcnow().date()
    ordered = []
    for offset in range(days - 1, -1, -1):
        day = (today - timedelta(days=offset)).isoformat()
        ordered.append({"date": day, "pnl": round(by_date.get(day, 0.0), 2)})
    return ordered


def continuous_pl_series(
    con: sqlite3.Connection,
    query: str,
    params: tuple[Any, ...] = (),
    days: int = 7,
) -> dict[str, list[Any]]:
    rows = con.execute(query, params).fetchall()
    by_date = {str(row["date"]): float(row["pnl"] or 0.0) for row in rows}
    today = datetime.utcnow().date()
    dates: list[str] = []
    pl: list[float] = []
    cumulative: list[float] = []
    running = 0.0
    for offset in range(days - 1, -1, -1):
        day = (today - timedelta(days=offset)).isoformat()
        day_pl = round(by_date.get(day, 0.0), 2)
        running = round(running + day_pl, 2)
        dates.append(day)
        pl.append(day_pl)
        cumulative.append(running)
    return {
        "dates": dates,
        "pl": pl,
        "cumulative": cumulative,
    }


def get_value_performance_snapshot(con: sqlite3.Connection) -> dict[str, Any]:
    table_exists = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bets'"
    ).fetchone() is not None
    if not table_exists:
        return {"total_bets": 0, "win_rate": None, "roi": None, "avg_edge": None, "avg_clv": None, "trail_7d": []}

    rows = con.execute(
        """
        SELECT edge_pct, pnl, result, stake_amount, clv_pct
        FROM bets
        WHERE selected = 1 AND type = 'ML'
        """
    ).fetchall()
    total_bets = len(rows)
    settled = [row for row in rows if row["result"] in ("WIN", "LOSS")]
    wins = sum(1 for row in settled if row["result"] == "WIN")
    total_staked = sum(float(row["stake_amount"] or 0.0) for row in settled)
    total_profit = sum(float(row["pnl"] or 0.0) for row in settled)
    avg_edge = (
        sum(float(row["edge_pct"] or 0.0) for row in rows) / total_bets
        if total_bets else None
    )
    clv_rows = [float(row["clv_pct"]) for row in rows if row["clv_pct"] is not None]
    trailing = trailing_pnl_series(
        con,
        """
        SELECT date, COALESCE(SUM(pnl), 0) AS pnl
        FROM bets
        WHERE selected = 1 AND type = 'ML' AND settled = 1
        GROUP BY date
        ORDER BY date DESC
        LIMIT 7
        """,
    )
    return {
        "total_bets": total_bets,
        "settled_bets": len(settled),
        "win_rate": (wins / len(settled)) if settled else None,
        "roi": (total_profit / total_staked) if total_staked else None,
        "avg_edge": avg_edge,
        "avg_clv": (sum(clv_rows) / len(clv_rows)) if clv_rows else None,
        "total_profit": total_profit,
        "total_staked": total_staked,
        "trail_7d": trailing,
        # Honest CLV proof block (all bets with a captured close, not just selected ML) + sample size.
        "clv_proof": clv_from_bets(con),
    }


def current_streak_from_rows(results: list[str]) -> str | None:
    cleaned = [str(result or "").upper() for result in results if str(result or "").upper() in {"WIN", "LOSS"}]
    if not cleaned:
        return None
    first = cleaned[0]
    count = 0
    for result in cleaned:
        if result != first:
            break
        count += 1
    return f"{'W' if first == 'WIN' else 'L'}{count}"


def get_hr_performance_snapshot(con: sqlite3.Connection) -> dict[str, Any]:
    table_exists = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='hr_bets'"
    ).fetchone() is not None
    if not table_exists:
        return {"total_bets": 0, "win_rate": None, "roi": None, "trail_7d": []}

    rows = con.execute(
        """
        SELECT edge, payout, stake, result, selected
        FROM hr_bets
        WHERE selected = 1
        """
    ).fetchall()
    total_bets = len(rows)
    settled = [row for row in rows if row["result"] in ("WIN", "LOSS")]
    wins = sum(1 for row in settled if row["result"] == "WIN")
    total_staked = sum(float(row["stake"] or 0.0) for row in settled)
    total_profit = sum(float(row["payout"] or 0.0) for row in settled)
    avg_edge = (
        sum(float(row["edge"] or 0.0) for row in rows) / total_bets
        if total_bets else None
    )
    trailing = trailing_pnl_series(
        con,
        """
        SELECT date, COALESCE(SUM(payout), 0) AS pnl
        FROM hr_bets
        WHERE selected = 1 AND settled = 1
        GROUP BY date
        ORDER BY date DESC
        LIMIT 7
        """,
    )
    return {
        "total_bets": total_bets,
        "settled_bets": len(settled),
        "win_rate": (wins / len(settled)) if settled else None,
        "roi": (total_profit / total_staked) if total_staked else None,
        "avg_edge": avg_edge,
        "total_profit": total_profit,
        "total_staked": total_staked,
        "trail_7d": trailing,
    }


def get_engine_streaks(con: sqlite3.Connection) -> dict[str, Any]:
    streaks = {
        "ml": {"streak": None, "last5": []},
        "hr": {"streak": None, "last5": []},
    }
    if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='bets'").fetchone():
        ml_rows = con.execute(
            """
            SELECT result
            FROM bets
            WHERE selected = 1 AND type = 'ML' AND settled = 1
            ORDER BY date DESC, id DESC
            LIMIT 5
            """
        ).fetchall()
        ml_results = [str(row["result"] or "").upper() for row in ml_rows]
        streaks["ml"] = {
            "streak": current_streak_from_rows(ml_results),
            "last5": ml_results,
        }
    if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='hr_bets'").fetchone():
        hr_rows = con.execute(
            """
            SELECT result
            FROM hr_bets
            WHERE selected = 1 AND settled = 1
            ORDER BY date DESC, id DESC
            LIMIT 5
            """
        ).fetchall()
        hr_results = [str(row["result"] or "").upper() for row in hr_rows]
        streaks["hr"] = {
            "streak": current_streak_from_rows(hr_results),
            "last5": hr_results,
        }
    return streaks


def build_pitcher_index(core_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    index = {}
    for pitcher in core_data.get("pitchers") or []:
        name = str(pitcher.get("name") or "").strip()
        if name:
            index[normalize_player_name(name)] = pitcher
    return index


def build_game_bet_maps(value_signals: list[dict[str, Any]], hr_props: list[dict[str, Any]]) -> tuple[dict[Any, list[dict[str, Any]]], dict[Any, list[dict[str, Any]]]]:
    value_map: dict[Any, list[dict[str, Any]]] = {}
    hr_map: dict[Any, list[dict[str, Any]]] = {}
    for bet in value_signals:
        key = bet.get("game_pk")
        if key is None:
            continue
        value_map.setdefault(key, []).append(bet)
    for bet in hr_props:
        key = bet.get("game_pk")
        if key is None:
            continue
        hr_map.setdefault(key, []).append(bet)
    return value_map, hr_map


def build_export_game_map() -> dict[str, dict[str, Any]]:
    snapshot = load_export_snapshot()
    mapped: dict[str, dict[str, Any]] = {}
    for game in snapshot.get("games") or []:
        game_pk = game.get("gamePk")
        key = str(game_pk) if game_pk is not None else f"{game.get('away')}@{game.get('home')}"
        mapped[key] = game
    return mapped


def fallback_value_rows_from_predictions(date_str: str, limit: int) -> list[dict[str, Any]]:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        table_exists = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='predictions'"
        ).fetchone() is not None
        if not table_exists:
            return []
        rows = con.execute(
            """
            SELECT id, date, game, game_pk, team, opponent, prob, score, confidence, detail, title, subtitle
            FROM predictions
            WHERE date = ? AND type = 'ML'
            ORDER BY COALESCE(prob, 0) DESC, COALESCE(score, 0) DESC
            LIMIT ?
            """,
            (date_str, max(limit * 3, limit)),
        ).fetchall()
    finally:
        con.close()

    seen_games: set[str] = set()
    payload: list[dict[str, Any]] = []
    for row in rows:
        game_key = str(row["game"] or row["game_pk"] or "")
        if game_key in seen_games:
            continue
        seen_games.add(game_key)
        detail = None
        if isinstance(row["detail"], str) and row["detail"].strip():
            try:
                detail = json.loads(row["detail"])
            except json.JSONDecodeError:
                detail = None
        prob = float(row["prob"] or 0.0)
        payload.append(
            {
                "id": row["id"],
                "date": row["date"],
                "game": row["game"],
                "game_pk": row["game_pk"],
                "team": row["team"],
                "opponent": row["opponent"],
                "side": row["team"],
                "prob": prob,
                "score": row["score"] or round(prob * 100.0, 1),
                "fair_odds": None,
                "market_odds": None,
                "fd_odds": None,
                "dk_odds": None,
                "away_odds": None,
                "home_odds": None,
                "implied_prob": None,
                "no_vig_prob": None,
                "edge_pct": round((prob - 0.5) * 100.0, 2),
                "ev_pct": None,
                "bookmaker": "Model only",
                "kelly_pct": None,
                "bet_size": 0.0,
                "confidence": row["confidence"] or ("HIGH" if prob >= 0.62 else "MEDIUM"),
                "engine": "ml_model_fallback",
                "odds_source": "model_only",
                "detail": detail,
                "reasoning": (detail or {}).get("reasoning"),
                "title": row["title"] or f"{row['team']} ML",
                "subtitle": row["subtitle"] or row["game"],
                "is_value_bet": False,
                "rank": None,
                "clv_american": None,
                "clv_pct": None,
                "bankroll_before": None,
                "bankroll_after": None,
                "pnl": None,
                "result": None,
                "model_only": True,
            }
        )
        if len(payload) >= limit:
            break
    return payload


def fallback_hr_rows_from_snapshot(date_str: str, limit: int) -> list[dict[str, Any]]:
    snapshot = load_export_snapshot()
    rows: list[dict[str, Any]] = []
    for game in snapshot.get("games") or []:
        game_date = str(game.get("gameDate") or snapshot.get("date") or "")
        if game_date and date_str and game_date[:10] != date_str[:10]:
            continue
        for candidate in ((game.get("model_surfaces") or {}).get("hr_candidates") or []):
            rows.append(
                {
                    "game_pk": game.get("gamePk"),
                    "game": f"{game.get('away')}@{game.get('home')}",
                    "player": candidate.get("player"),
                    "team": candidate.get("team"),
                    "prob": candidate.get("calibrated_prob"),
                    "score": candidate.get("score"),
                    "best_odds": None,
                    "sportsbook": "Model only",
                    "best_book": "Model only",
                    "edge": round(((float(candidate.get("calibrated_prob") or 0.0)) - 0.5) * 100.0, 2),
                    "stake": 0.0,
                    "all_books": [],
                    "books_checked": 0,
                    "disagreement": False,
                    "reasoning": candidate.get("reasoning") or "Top HR model surface",
                    "detail": {
                        "reasoning": candidate.get("reasoning") or "Top HR model surface",
                        "ops_analysis": {"weighted_ops": candidate.get("ops")},
                    },
                    "model_only": True,
                }
            )
    rows.sort(key=lambda item: (float(item.get("prob") or 0.0), float(item.get("score") or 0.0)), reverse=True)
    selected: list[dict[str, Any]] = []
    seen_games: dict[str, int] = {}
    for row in rows:
        game_key = str(row.get("game_pk") or row.get("game"))
        if seen_games.get(game_key, 0) >= 2:
            continue
        selected.append(row)
        seen_games[game_key] = seen_games.get(game_key, 0) + 1
        if len(selected) >= limit:
            break
    return selected


def enrich_games(
    core_data: dict[str, Any],
    value_signals: list[dict[str, Any]],
    hr_props: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    teams = core_data.get("teams") or {}
    pitcher_index = build_pitcher_index(core_data)
    value_map, hr_map = build_game_bet_maps(value_signals, hr_props)
    export_games = build_export_game_map()
    enriched = []

    for game in core_data.get("games") or []:
        game_pk = game.get("gamePk")
        away = normalize_team_abbr(game.get("away") or game.get("awayAbbr"))
        home = normalize_team_abbr(game.get("home") or game.get("homeAbbr"))
        export_key = str(game_pk) if game_pk is not None else f"{away}@{home}"
        export_game = export_games.get(export_key, {})
        away_sp_name = game.get("awaySP")
        home_sp_name = game.get("homeSP")
        game_value_signals = sorted(
            value_map.get(game_pk, []),
            key=lambda item: float(item.get("edge_pct") or -999.0),
            reverse=True,
        )
        enriched.append({
            **game,
            "away": away,
            "home": home,
            "home_team_stats": teams.get(home, {}),
            "away_team_stats": teams.get(away, {}),
            # Keep SP as string name for display; full stats in awaySPObj/homeSPObj
            "homeSP": home_sp_name or (game.get("homeSP") if isinstance(game.get("homeSP"), str) else None) or "",
            "awaySP": away_sp_name or (game.get("awaySP") if isinstance(game.get("awaySP"), str) else None) or "",
            "value_bet": game_value_signals[0] if game_value_signals else None,
            "value_signals": game_value_signals,
            "hr_props": hr_map.get(game_pk, []),
            "parkFactor": export_game.get("parkFactor"),
            "lat": export_game.get("lat"),
            "lon": export_game.get("lon"),
            "roof": export_game.get("roof"),
            "weather": {
                "status": "pending",
                "temperatureF": None,
                "windMph": None,
                "summary": None,
            },
            "lineup_status": export_game.get("lineup_status", {}),
            "projected_lineup": export_game.get("projected_lineup", {}),
            "bench_bats": export_game.get("bench_bats", {}),
            "lineup_quality": export_game.get("lineup_quality", {}),
            "bvp_data": export_game.get("bvp_data", {}),
            "player_form": export_game.get("player_form", {}),
            "recent_form": export_game.get("recent_form", export_game.get("player_form", {})),
            "bullpen_strength": export_game.get("bullpen_strength", {}),
            "bullpen_context": export_game.get("bullpen_context", {}),
            "model_surfaces": export_game.get("model_surfaces", {}),
            "no_hr_prob": export_game.get("no_hr_prob"),
            "calibrated_no_hr_prob": export_game.get("calibrated_no_hr_prob"),
            "no_hr_reason": export_game.get("no_hr_reason"),
            "lineupConfirmed": bool(game.get("awayLineup")) and bool(game.get("homeLineup")),
            "lineupSource":   game.get("lineup_source", "projected"),
            "newsFlags": [],
            "fetchTime": core_data.get("fetchDate"),
            # Scout Intelligence fields from export
            "awaySPObj": export_game.get("awaySPObj") or export_game.get("away_pitcher_full") or {},
            "homeSPObj": export_game.get("homeSPObj") or export_game.get("home_pitcher_full") or {},
            "away_pitcher_full": export_game.get("away_pitcher_full") or export_game.get("awaySPObj") or {},
            "home_pitcher_full": export_game.get("home_pitcher_full") or export_game.get("homeSPObj") or {},
            "away_roster": export_game.get("away_roster", []),
            "home_roster": export_game.get("home_roster", []),
            "away_team": export_game.get("away_team") or game.get("awayName") or away,
            "home_team": export_game.get("home_team") or game.get("homeName") or home,
            "away_team_stats": export_game.get("away_team_stats") or teams.get(away, {}),
            "home_team_stats": export_game.get("home_team_stats") or teams.get(home, {}),
            "bullpen_quality": export_game.get("bullpen_quality", {}),
            "umpire_context": export_game.get("umpire_context", {}),
        })
    return enriched


@app.get("/api/value-signals")
async def get_value_signals(
    date: str = Query(default=None),
    limit: int = Query(default=5, ge=1, le=100),
    min_edge: float = Query(default=0.04),
    min_prob: float = Query(default=0.54),
    user: dict[str, Any] | None = Depends(get_current_user),
):
    """
    Return ranked ML value signals generated by the Python betting engine.
    Falls back to any ML predictions that satisfy the thresholds even if they
    were inserted outside the dedicated engine flow.
    """
    date_str = resolve_date_param(date)

    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row

    bet_table_exists = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bets'"
    ).fetchone() is not None

    if bet_table_exists:
        rows = con.execute("""
            SELECT
                b.id,
                b.date,
                b.game,
                b.game_pk,
                b.team,
                b.opponent,
                b.side,
                b.model_prob AS prob,
                COALESCE(p.score, b.model_prob * 100.0) AS score,
                b.fair_odds,
                b.bet_odds AS market_odds,
                p.fd_odds,
                p.dk_odds,
                p.away_odds,
                p.home_odds,
                b.market_prob AS implied_prob,
                b.no_vig_prob,
                b.edge_pct,
                b.ev_pct,
                b.sportsbook AS bookmaker,
                b.kelly_pct,
                b.stake_amount AS bet_size,
                p.confidence,
                b.engine,
                mo.source AS odds_source,
                p.detail,
                p.title,
                p.subtitle,
                1 AS is_value_bet,
                b.rank,
                b.clv_american,
                b.clv_pct,
                b.bankroll_before,
                b.bankroll_after,
                b.pnl,
                b.result
            FROM bets b
            LEFT JOIN predictions p ON p.id = b.prediction_id
            LEFT JOIN market_odds mo
              ON mo.date = b.date
             AND (
                  (mo.game_pk IS NOT NULL AND mo.game_pk = b.game_pk)
                  OR (mo.game_pk IS NULL AND mo.game = b.game)
             )
            WHERE b.date = ?
              AND b.type = 'ML'
              AND b.selected = 1
              AND COALESCE(b.model_prob, 0) >= ?
              AND COALESCE(b.edge_pct, -999) >= ?
            ORDER BY COALESCE(b.rank, 999), COALESCE(b.edge_pct, -999) DESC
            LIMIT ?
        """, (date_str, min_prob, min_edge, limit)).fetchall()
    else:
        rows = con.execute("""
            SELECT
                p.*,
                mo.source AS odds_source,
                mo.away_best_odds,
                mo.home_best_odds,
                mo.away_best_no_vig,
                mo.home_best_no_vig,
                NULL AS rank,
                NULL AS clv_american,
                NULL AS clv_pct,
                NULL AS bankroll_before,
                NULL AS bankroll_after,
                NULL AS pnl,
                NULL AS result
            FROM predictions p
            LEFT JOIN market_odds mo
              ON mo.date = p.date
             AND (
                  (mo.game_pk IS NOT NULL AND mo.game_pk = p.game_pk)
                  OR (mo.game_pk IS NULL AND mo.game = p.game)
             )
            WHERE p.date = ?
              AND p.type = 'ML'
              AND COALESCE(p.prob, 0) >= ?
              AND COALESCE(p.edge_pct, -999) >= ?
              AND COALESCE(p.market_odds, p.fd_odds, p.dk_odds) IS NOT NULL
            ORDER BY
                COALESCE(p.is_value_bet, 0) DESC,
                COALESCE(p.edge_pct, -999) DESC,
                COALESCE(p.ev_pct, -999) DESC,
                COALESCE(p.prob, 0) DESC
            LIMIT ?
        """, (date_str, min_prob, min_edge, limit)).fetchall()

    con.close()

    value_signals = []
    for row in rows:
        item = dict(row)
        parsed_detail = None
        if isinstance(item.get("detail"), str) and item.get("detail", "").strip():
            try:
                parsed_detail = json.loads(item["detail"])
            except json.JSONDecodeError:
                parsed_detail = None
        value_signals.append({
            "id": item.get("id"),
            "date": item.get("date"),
            "game": item.get("game"),
            "game_pk": item.get("game_pk"),
            "team": item.get("team"),
            "opponent": item.get("opponent"),
            "side": item.get("side"),
            "prob": item.get("prob"),
            "score": item.get("score"),
            "fair_odds": item.get("fair_odds"),
            "market_odds": item.get("market_odds") if item.get("market_odds") is not None else item.get("fd_odds") or item.get("dk_odds"),
            "fd_odds": item.get("fd_odds"),
            "dk_odds": item.get("dk_odds"),
            "away_odds": item.get("away_odds") if item.get("away_odds") is not None else item.get("away_best_odds"),
            "home_odds": item.get("home_odds") if item.get("home_odds") is not None else item.get("home_best_odds"),
            "implied_prob": item.get("implied_prob"),
            "no_vig_prob": item.get("no_vig_prob"),
            "edge_pct": item.get("edge_pct"),
            "ev_pct": item.get("ev_pct"),
            "bookmaker": item.get("bookmaker"),
            "kelly_pct": item.get("kelly_pct"),
            "bet_size": item.get("bet_size"),
            "confidence": item.get("confidence"),
            "engine": item.get("engine"),
            "odds_source": item.get("odds_source"),
            "detail": parsed_detail,
            "reasoning": item.get("reasoning") or (parsed_detail or {}).get("reasoning"),
            "title": item.get("title") or f"{item.get('team')} ML",
            "subtitle": item.get("subtitle") or item.get("game"),
            "is_value_bet": bool(item.get("is_value_bet")),
            "rank": item.get("rank"),
            "clv_american": item.get("clv_american"),
            "clv_pct": item.get("clv_pct"),
            "bankroll_before": item.get("bankroll_before"),
            "bankroll_after": item.get("bankroll_after"),
            "pnl": item.get("pnl"),
            "result": item.get("result"),
        })

    if not value_signals:
        value_signals = fallback_value_rows_from_predictions(date_str, limit)

    return {
        "date": date_str,
        "count": len(value_signals),
        "filters": {
            "limit": limit,
            "min_edge": min_edge,
            "min_prob": min_prob,
        },
        "value_signals": value_signals,
    }


def clv_from_bets(con: sqlite3.Connection) -> dict[str, Any]:
    """Honest CLV snapshot computed live from bets with a captured closing line.
    Returns avg CLV%, % of bets that beat the close, the sample size, and a small-sample flag.
    CLV% is stored per-bet as (bet_implied - closing_implied)*100 by the closing-line poller."""
    if not con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bets'"
    ).fetchone():
        return {"available": False}
    all_bets = con.execute("SELECT COUNT(*) FROM bets").fetchone()[0] or 0
    rows = con.execute(
        "SELECT clv_pct FROM bets WHERE clv_pct IS NOT NULL"
    ).fetchall()
    vals = [float(r["clv_pct"]) for r in rows if r["clv_pct"] is not None]
    n = len(vals)
    if not n:
        return {"available": False, "n": 0, "total_bets": all_bets, "clv_coverage": 0}
    positive = sum(1 for v in vals if v > 0)
    return {
        "available": True,
        "n": n,                              # bets WITH a captured closing line
        "total_bets": all_bets,              # all bets in the ledger
        "clv_coverage": round(n / all_bets * 100, 1) if all_bets else 0,
        "avg_clv_pct": round(sum(vals) / n, 4),
        "positive_clv_rate": round(positive / n, 4),
        "best_clv_pct": round(max(vals), 4),
        "worst_clv_pct": round(min(vals), 4),
        "small_sample": n < 30,
    }


@app.get("/api/performance")
async def get_performance(user: dict[str, Any] | None = Depends(get_current_user)):
    """Return bankroll, ROI, and CLV summary when the decision-grade tables exist."""
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    table_exists = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bankroll_history'"
    ).fetchone() is not None
    if not table_exists:
        con.close()
        return {"available": False}

    bankroll = con.execute(
        "SELECT * FROM bankroll_history ORDER BY id DESC LIMIT 1"
    ).fetchone()
    clv = con.execute(
        "SELECT * FROM clv_summary ORDER BY id DESC LIMIT 1"
    ).fetchone() if con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='clv_summary'"
    ).fetchone() else None

    # Live CLV computed directly from settled bets that actually have a captured closing line.
    # The clv_summary table can be stale; this is the honest, current read with its sample size
    # so the UI can caveat it. CLV (beating the closing line) is the north-star proof of edge —
    # it predicts long-run profitability far better than a small-sample win rate does.
    live_clv = clv_from_bets(con)
    con.close()

    return {
        "available": True,
        "bankroll": dict(bankroll) if bankroll else None,
        "clv": dict(clv) if clv else None,
        "live_clv": live_clv,
    }


@app.get("/api/model-info")
async def get_model_info(user: dict[str, Any] | None = Depends(get_current_user)):
    return load_model_info()


@app.get("/api/performance/history")
async def get_performance_history(days: int = Query(default=7, ge=3, le=30), user: dict[str, Any] | None = Depends(get_current_user)):
    """Return continuous daily and cumulative P/L history for both engines."""
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row

    bets_exists = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bets'"
    ).fetchone() is not None
    hr_exists = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='hr_bets'"
    ).fetchone() is not None

    if bets_exists:
        clv = continuous_pl_series(
            con,
            """
            SELECT date, COALESCE(SUM(pnl), 0) AS pnl
            FROM bets
            WHERE selected = 1 AND type = 'ML' AND settled = 1
            GROUP BY date
            ORDER BY date DESC
            LIMIT ?
            """,
            (days,),
            days=days,
        )
    else:
        today = datetime.utcnow().date()
        dates = [(today - timedelta(days=offset)).isoformat() for offset in range(days - 1, -1, -1)]
        clv = {"dates": dates, "pl": [0.0] * days, "cumulative": [0.0] * days}

    if hr_exists:
        hr = continuous_pl_series(
            con,
            """
            SELECT date, COALESCE(SUM(payout), 0) AS pnl
            FROM hr_bets
            WHERE selected = 1 AND settled = 1
            GROUP BY date
            ORDER BY date DESC
            LIMIT ?
            """,
            (days,),
            days=days,
        )
    else:
        today = datetime.utcnow().date()
        dates = [(today - timedelta(days=offset)).isoformat() for offset in range(days - 1, -1, -1)]
        hr = {"dates": dates, "pl": [0.0] * days, "cumulative": [0.0] * days}

    con.close()
    return {"clv": clv, "hr": hr}


@app.get("/api/hr-props")
async def get_hr_props(date: str = Query(default=None), limit: int = Query(default=5, ge=1, le=100), user: dict[str, Any] | None = Depends(get_current_user)):
    """Return standalone HR prop plays and results from the prop engine."""
    date_str = resolve_date_param(date)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row

    table_exists = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='hr_bets'"
    ).fetchone() is not None
    if not table_exists:
        con.close()
        return {"date": date_str, "count": 0, "hr_props": []}

    rows = con.execute(
        """
        SELECT *
        FROM hr_bets
        WHERE date = ? AND selected = 1
        ORDER BY COALESCE(rank, 999), COALESCE(edge, -999) DESC
        LIMIT ?
        """,
        (date_str, limit),
    ).fetchall()

    performance = None
    snapshot = load_export_snapshot()
    reasoning_map = {}
    for item in snapshot.get("hr_props") or []:
        reasoning_map[(str(item.get("game_pk")), str(item.get("player") or "").strip().lower())] = item.get("reasoning")
    if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='hr_model_performance'").fetchone():
        perf_rows = con.execute(
            """
            SELECT prob_bucket, expected_rate, actual_rate, sample_size, roi
            FROM hr_model_performance
            ORDER BY prob_bucket
            """
        ).fetchall()
        performance = [dict(row) for row in perf_rows]

    movement_table_exists = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='hr_line_movements'"
    ).fetchone() is not None

    props = []
    for row in rows:
        payload = dict(row)
        detail = payload.get("detail")
        parsed_detail = None
        if isinstance(detail, str) and detail.strip():
            try:
                parsed_detail = json.loads(detail)
            except json.JSONDecodeError:
                parsed_detail = None
        market = (parsed_detail or {}).get("market") or {}
        payload["detail"] = parsed_detail
        payload["best_book"] = payload.get("sportsbook")
        payload["all_books"] = market.get("entries") or market.get("books") or []
        payload["books_checked"] = len(market.get("books") or [])
        payload["disagreement"] = bool(payload.get("is_disagreement_opportunity"))
        payload["ops_analysis"] = (parsed_detail or {}).get("ops_analysis")
        payload["reasoning"] = (
            payload.get("reasoning")
            or (parsed_detail or {}).get("reasoning")
            or reasoning_map.get((str(payload.get("game_pk")), str(payload.get("player") or "").strip().lower()))
        )
        payload["line_movements"] = []
        if movement_table_exists and payload.get("player"):
            movement_rows = con.execute(
                """
                SELECT player, book, old_odds, new_odds, movement, timestamp
                FROM hr_line_movements
                WHERE player = ?
                ORDER BY id DESC
                LIMIT 10
                """,
                (payload.get("player"),),
            ).fetchall()
            payload["line_movements"] = [dict(item) for item in movement_rows]
        if hr_prop_is_displayable(payload):
            props.append(payload)

    if not props:
        props = fallback_hr_rows_from_snapshot(date_str, limit)

    con.close()
    return {
        "date": date_str,
        "count": len(props),
        "hr_props": props,
        "calibration": performance,
    }


@app.get("/api/hit-props")
async def get_hit_props(date: str = Query(default=None), limit: int = Query(default=25, ge=1, le=100), user: dict[str, Any] | None = Depends(get_current_user)):
    date_str = resolve_date_param(date)
    snapshot = load_export_snapshot()
    props = [prop for prop in (snapshot.get("hit_props") or []) if prop.get("date", date_str) == date_str or not prop.get("date")]
    return {
        "date": date_str,
        "count": len(props[:limit]),
        "hit_props": props[:limit],
        "calibration": snapshot.get("prop_calibration") or {},
    }


@app.get("/api/rbi-props")
async def get_rbi_props(date: str = Query(default=None), limit: int = Query(default=25, ge=1, le=100), user: dict[str, Any] | None = Depends(get_current_user)):
    date_str = resolve_date_param(date)
    snapshot = load_export_snapshot()
    props = [prop for prop in (snapshot.get("rbi_props") or []) if prop.get("date", date_str) == date_str or not prop.get("date")]
    return {
        "date": date_str,
        "count": len(props[:limit]),
        "rbi_props": props[:limit],
        "calibration": snapshot.get("prop_calibration") or {},
    }


@app.get("/api/prop-calibration")
async def get_prop_calibration(user: dict[str, Any] | None = Depends(get_current_user)):
    snapshot = load_export_snapshot()
    return snapshot.get("prop_calibration") or {"generated_at": None, "buckets": {}}


@app.get("/api/props/lab")
async def get_props_lab(
    date: str = Query(default=None),
    prop_type: str = Query(default=None),
    min_score: int = Query(default=0, ge=0, le=100),
    limit: int = Query(default=300, ge=1, le=1000),
):
    """
    PropFinder-style prop research: raw odds enriched with L5/L10/L20 MLB game-log data.

    Serves a cached props_lab.json when available (same date); otherwise runs
    the enrichment pipeline live (30-60s first load, then instant from cache).
    """
    import asyncio
    from pathlib import Path as _Path

    date_str  = resolve_date_param(date)
    lab_cache = _Path(__file__).resolve().parent / "frontend" / "exports" / "props_lab.json"

    # Serve cached file if it's for today
    if lab_cache.exists():
        try:
            payload = json.loads(lab_cache.read_text())
            if payload.get("date") == date_str:
                props = payload.get("props") or []
                if prop_type:
                    props = [p for p in props if p.get("prop_type") == prop_type]
                if min_score:
                    props = [p for p in props if (p.get("ds_score") or 0) >= min_score]
                return {
                    "date":         date_str,
                    "generated_at": payload.get("generated_at"),
                    "elapsed_s":    payload.get("elapsed_s"),
                    "count":        len(props[:limit]),
                    "source":       "cache",
                    "props":        props[:limit],
                }
        except Exception:
            pass

    # Run enrichment in a thread (it makes blocking HTTP calls)
    def _run():
        import sys as _sys
        _sys.path.insert(0, str(_Path(__file__).resolve().parent / "scripts"))
        from props_lab import enrich_props as _enrich  # noqa: PLC0415
        return _enrich(date_str)

    loop  = asyncio.get_event_loop()
    props = await loop.run_in_executor(None, _run)

    # Write cache for subsequent requests
    payload_out = {
        "date":         date_str,
        "generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "count":        len(props),
        "props":        props,
    }
    try:
        lab_cache.parent.mkdir(parents=True, exist_ok=True)
        lab_cache.write_text(json.dumps(payload_out))
    except Exception:
        pass

    if prop_type:
        props = [p for p in props if p.get("prop_type") == prop_type]
    if min_score:
        props = [p for p in props if (p.get("ds_score") or 0) >= min_score]

    return {
        "date":         date_str,
        "generated_at": payload_out["generated_at"],
        "count":        len(props[:limit]),
        "source":       "live",
        "props":        props[:limit],
    }


@app.get("/injury_risks.json")
async def serve_injury_risks():
    f = BASE_DIR / "frontend" / "exports" / "injury_risks.json"
    if f.exists():
        return JSONResponse(content=json.loads(f.read_text()))
    return JSONResponse(content={"risks": [], "generated_at": None})


@app.get("/game_simulations.json")
async def serve_game_simulations():
    f = BASE_DIR / "frontend" / "exports" / "game_simulations.json"
    if f.exists():
        return JSONResponse(content=json.loads(f.read_text()))
    return JSONResponse(content={"games": [], "generated_at": None})


@app.get("/api/injury/risks")
async def get_injury_risks(min_risk: int = Query(default=0, ge=0, le=100), limit: int = Query(default=50)):
    """IL risk scores for all active players — higher = more at risk."""
    import asyncio as _asyncio

    def _run():
        import sys as _sys
        _sys.path.insert(0, str(BASE_DIR / "scripts"))
        _sys.path.insert(0, str(BASE_DIR))
        from injury_predictor import InjuryPredictor
        return InjuryPredictor().score_all()

    # Serve cached file if available
    cache_file = BASE_DIR / "frontend" / "exports" / "injury_risks.json"
    if cache_file.exists():
        try:
            payload = json.loads(cache_file.read_text())
            risks = [r for r in (payload.get("risks") or []) if r.get("risk", 0) >= min_risk]
            return {"risks": risks[:limit], "generated_at": payload.get("generated_at"), "source": "cache"}
        except Exception:
            pass

    loop  = _asyncio.get_event_loop()
    risks = await loop.run_in_executor(None, _run)
    filtered = [r for r in risks if r.get("risk", 0) >= min_risk][:limit]
    return {"risks": filtered, "count": len(filtered), "source": "live"}


@app.get("/api/simulations")
async def get_game_simulations(date: str = Query(default=None)):
    """Monte Carlo game-flow simulations for today's slate."""
    import asyncio as _asyncio
    date_str = resolve_date_param(date)

    def _run():
        import sys as _sys
        _sys.path.insert(0, str(BASE_DIR / "scripts"))
        _sys.path.insert(0, str(BASE_DIR))
        from game_flow_sim import GameFlowSimulator
        sim = GameFlowSimulator(n_sims=1000)
        return sim.simulate_today(date_str)

    cache_file = BASE_DIR / "frontend" / "exports" / "game_simulations.json"
    if cache_file.exists():
        try:
            payload = json.loads(cache_file.read_text())
            return {"date": date_str, "games": payload.get("games", []),
                    "generated_at": payload.get("generated_at"), "source": "cache"}
        except Exception:
            pass

    loop  = _asyncio.get_event_loop()
    sims  = await loop.run_in_executor(None, _run)
    return {"date": date_str, "games": sims, "count": len(sims), "source": "live"}


@app.get("/api/props/explain/{player_name}")
async def explain_prop(
    player_name: str,
    prop_type: str = Query(default="player_hits_over"),
    line: float    = Query(default=0.5),
    pitcher: str   = Query(default=None),
    home_team: str = Query(default=None),
):
    """Full explainability breakdown for a single player prop."""
    import sys as _sys
    _sys.path.insert(0, str(BASE_DIR / "scripts"))
    _sys.path.insert(0, str(BASE_DIR))
    from scripts.confidence_scorer_v2 import score_prop
    result = score_prop(
        player_name=player_name,
        prop_type=prop_type,
        line=line,
        pitcher_name=pitcher,
        home_team=home_team,
    )
    return result


@app.get("/api/dual-output")
async def get_dual_output(date: str = Query(default=None), user: dict[str, Any] | None = Depends(get_current_user)):
    """Unified dual-engine snapshot: value signals + HR props + performance."""
    date_str = resolve_date_param(date)
    value = await get_value_signals(date=date_str, limit=5, min_edge=0.04, min_prob=0.54)
    hr = await get_hr_props(date=date_str, limit=5)
    perf = await get_performance()
    return {
        "date": date_str,
        "value_signals": value.get("value_signals", []),
        "hr_props": hr.get("hr_props", []),
        "performance": perf,
    }


@app.get("/api/dashboard")
async def get_dashboard(date: str = Query(default=None), user: dict[str, Any] | None = Depends(get_current_user)):
    date_str = resolve_date_param(date)
    core_data = load_core_data()
    try:
        persist_core_data(core_data)
    except Exception as exc:
        log.warning(f"Dashboard core-data sync failed: {exc}")

    value_payload = await get_value_signals(date=date_str, limit=50, min_edge=0.0, min_prob=0.0)
    hr_payload = await get_hr_props(date=date_str, limit=50)

    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    bankroll = get_latest_bankroll_snapshot(con)
    value_perf = get_value_performance_snapshot(con)
    hr_perf = get_hr_performance_snapshot(con)
    streaks = get_engine_streaks(con)
    con.close()

    games = enrich_games(core_data, value_payload.get("value_signals", []), hr_payload.get("hr_props", []))
    weather_map: dict[str, Any] = {}
    for game in games:
        lat = game.get("lat")
        lon = game.get("lon")
        if lat is None or lon is None:
            continue
        try:
            weather = await fetch_open_meteo_weather(float(lat), float(lon))
        except Exception as exc:
            log.warning(f"Dashboard weather unavailable for {game.get('gamePk')}: {exc}")
            weather = {"source": "unavailable", "current": None, "summary": "Weather unavailable"}
        weather_map[str(game.get("gamePk"))] = weather
        game["weather"] = {
            "status": weather.get("source"),
            "temperatureF": (weather.get("current") or {}).get("temperature_f"),
            "windMph": (weather.get("current") or {}).get("wind_speed_10m"),
            "summary": weather.get("summary"),
            "windDir": (weather.get("current") or {}).get("wind_direction_10m"),
            "precipitation": (weather.get("current") or {}).get("precipitation_probability"),
        }
    update_candidates = [
        core_data.get("fetchDate"),
        core_data.get("scheduleDate"),
        (bankroll or {}).get("updated_at"),
        (bankroll or {}).get("date"),
        datetime.utcnow().isoformat(),
    ]
    last_updated = max(candidate for candidate in update_candidates if candidate)

    # Grading coverage for the performance tab
    con2 = sqlite3.connect(DB_PATH)
    con2.row_factory = sqlite3.Row
    total_preds  = con2.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] or 0
    graded_count = con2.execute("SELECT COUNT(*) FROM results WHERE correct IS NOT NULL").fetchone()[0] or 0 \
        if con2.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='results'").fetchone() else 0
    con2.close()
    grading_coverage = {
        "total": total_preds,
        "graded": graded_count,
        "pct": round(graded_count / total_preds * 100, 1) if total_preds else 0,
    }

    # Load cached injury risks and simulations (generated by pipeline, non-blocking)
    def _load_cached_json(fname: str, key: str):
        try:
            f = BASE_DIR / "frontend" / "exports" / fname
            if f.exists():
                d = json.loads(f.read_text())
                return d.get(key, [])
        except Exception:
            pass
        return []

    injury_risks = _load_cached_json("injury_risks.json", "risks")
    game_sims    = _load_cached_json("game_simulations.json", "games")

    snapshot = load_export_snapshot()
    return {
        "date": date_str,
        "version": app_version(),
        "games": games,
        "teams": core_data.get("teams", {}),
        "umpires": core_data.get("umpires", {}),
        "umpireMeta": core_data.get("umpireMeta", {}),
        "standings": core_data.get("standings", {}),
        "players": core_data.get("players", []),
        "notables": core_data.get("notables", []),
        "value_signals": value_payload.get("value_signals", []),
        "hr_props": hr_payload.get("hr_props", []),
        "hit_props": snapshot.get("hit_props", []),
        "rbi_props": snapshot.get("rbi_props", []),
        "k_props":   snapshot.get("k_props", []),
        "all_ml_signals": snapshot.get("all_ml_signals", []),
        "prop_calibration": snapshot.get("prop_calibration", {}),
        "injury_risks":     injury_risks[:25],
        "game_simulations": game_sims,
        "grading_coverage": grading_coverage,
        "export_stale":     snapshot.get("_stale", False),
        "export_stale_date": snapshot.get("_stale_date"),
        "performance": {
            "value_engine": value_perf,
            "hr_engine": hr_perf,
            "streaks": streaks,
        },
        "bankroll": bankroll or {},
        "weather": weather_map,
        "last_updated": last_updated,
    }


@app.post("/api/grade")
async def trigger_grading(date: str = Query(default=None), user: dict[str, Any] | None = Depends(get_current_user)):
    """Manually trigger grading for a specific date."""
    date_str = resolve_date_param(date)
    await grade_predictions(date_str)
    return {"status": "graded", "date": date_str}


@app.get("/api/streak")
async def get_streak(user: dict[str, Any] | None = Depends(get_current_user)):
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        return get_engine_streaks(con)
    finally:
        con.close()


# ─────────────────────────────────────────────
# Dev runner
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("ds_server:app", host="127.0.0.1", port=8000, reload=True, log_level="info")
