#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║  Diamond Savant — Full Data Fetcher                              ║
║                                                                  ║
║  Sources:                                                        ║
║    • pybaseball   → Statcast xBA/xwOBA/barrel%/EV/sprint/bats   ║
║    • MLB-StatsAPI → schedule, lineups, probable pitchers,        ║
║                     rosters, live game state, standings          ║
║                                                                  ║
║  SETUP (one time):                                               ║
║    pip install -r requirements_ds.txt                            ║
║                                                                  ║
║  DAILY USAGE:                                                    ║
║    python3 fetch_mlb_data.py                                     ║
║    → writes ds_player_data.js next to DiamondSavant_v2.html     ║
║                                                                  ║
║  OPTIONS:                                                        ║
║    --year 2025      pull a specific season                       ║
║    --date 2026-04-01  schedule for a specific date               ║
║    --out /path      custom output directory                      ║
║    --no-cache       force re-fetch (bypass pybaseball cache)     ║
╚══════════════════════════════════════════════════════════════════╝
"""

import sys
import json
import argparse
import sqlite3
import warnings
import os
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from paths import DB_PATH, PLAYER_DATA_JS_PATH, PROJECT_ROOT

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

warnings.filterwarnings('ignore')

if load_dotenv is not None:
    load_dotenv(Path(__file__).resolve().parent / ".env")

# ── Dependency check ─────────────────────────────────────────────
MISSING = []
try:
    import pybaseball as pb
    import pandas as pd
except ImportError:
    MISSING.append('pybaseball pandas')

try:
    import statsapi
except ImportError:
    MISSING.append('MLB-StatsAPI')

if MISSING:
    print("\n❌  Missing dependencies. Install with:")
    print(f"    pip install {' '.join(MISSING)}\n")
    print("    Or for everything at once:")
    print("    pip install -r requirements_ds.txt\n")
    sys.exit(1)

# ── CLI args ──────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description='Diamond Savant data fetcher')
parser.add_argument('--year',     type=int, default=date.today().year)
parser.add_argument('--date',     type=str, default=date.today().isoformat(), help='YYYY-MM-DD')
parser.add_argument('--out',      type=str, default=None)
parser.add_argument('--no-cache', action='store_true')
# parse_known_args (NOT parse_args): ds_server's CLV/lineup poller does
# `from fetch_mlb_data import fetch_confirmed_lineups`, which executes this module top-level
# inside the uvicorn process. parse_args() would see uvicorn's argv (`--port 8000`), fail on the
# unrecognized flag, and sys.exit(2) — killing the server. parse_known_args ignores foreign argv
# while still honoring this script's own flags when run directly.
args, _ = parser.parse_known_args()

YEAR     = args.year
FETCH_DATE = args.date
TODAY    = date.today().isoformat()
OUT_DIR  = Path(args.out) if args.out else PLAYER_DATA_JS_PATH.parent
PROJECT_DATA_ROOT = Path(os.getenv("DATA_DIR", PROJECT_ROOT))
CACHE_DB_PATH = DB_PATH
CATCHER_FRAMING_CSV = Path("/Users/arya/Downloads/catcher-framing.csv")
ABS_BATTER_CSV = Path("/Users/arya/Downloads/abs-challenges-2026-batter.csv")
EXPECTED_STATS_CSV_CANDIDATES = [
    PROJECT_DATA_ROOT / "data" / "expected_stats.csv",
    Path("/Users/arya/Downloads/expected_stats.csv"),
]
PITCHER_HR_CSV_CANDIDATES = [
    PROJECT_DATA_ROOT / "data" / "homeruns_pitchers.csv",
    PROJECT_DATA_ROOT / "data" / "homeruns.csv",
    Path("/Users/arya/Downloads/homeruns.csv"),
]
BATTER_HR_CSV_CANDIDATES = [
    PROJECT_DATA_ROOT / "data" / "homeruns_batters.csv",
    PROJECT_DATA_ROOT / "data" / "homeruns (1).csv",
    Path("/Users/arya/Downloads/homeruns (1).csv"),
]
PITCHER_STATCAST_AGAINST_CSV_CANDIDATES = [
    PROJECT_DATA_ROOT / "data" / "pitcher_statcast_against.csv",
]
BATTER_PITCH_SPLITS_CSV_CANDIDATES = [
    PROJECT_DATA_ROOT / "data" / "batter_pitch_type_splits.csv",
]
UMPIRE_SCORECARD_CANDIDATES = [
    PROJECT_DATA_ROOT / "data" / "mlb-umpire-scorecard.csv",
    Path("/Users/arya/Downloads/mlb-umpire-scorecard.csv"),
]

DOMED_VENUES = {
    "Rogers Centre",
    "Tropicana Field",
    "loanDepot park",
    "American Family Field",
    "Daikin Park",
    "Minute Maid Park",
    "Globe Life Field",
    "T-Mobile Park",
    "Chase Field",
}

TEAM_TIMEZONES = {
    "ARI": "America/Phoenix",
    "ATH": "America/Chicago",
    "ATL": "America/New_York",
    "BAL": "America/New_York",
    "BOS": "America/New_York",
    "CHC": "America/Chicago",
    "CHW": "America/Chicago",
    "CIN": "America/New_York",
    "CLE": "America/New_York",
    "COL": "America/Denver",
    "DET": "America/New_York",
    "HOU": "America/Chicago",
    "KC": "America/Chicago",
    "LAA": "America/Los_Angeles",
    "LAD": "America/Los_Angeles",
    "MIA": "America/New_York",
    "MIL": "America/Chicago",
    "MIN": "America/Chicago",
    "NYM": "America/New_York",
    "NYY": "America/New_York",
    "OAK": "America/Los_Angeles",
    "PHI": "America/New_York",
    "PIT": "America/New_York",
    "SD": "America/Los_Angeles",
    "SEA": "America/Los_Angeles",
    "SF": "America/Los_Angeles",
    "STL": "America/Chicago",
    "TB": "America/New_York",
    "TEX": "America/Chicago",
    "TOR": "America/Toronto",
    "WSN": "America/New_York",
}

TEAM_WEATHER_COORDS = {
    "ARI": (33.4453, -112.0667),
    "ATH": (41.8300, -87.6338),
    "ATL": (33.8908, -84.4677),
    "BAL": (39.2839, -76.6217),
    "BOS": (42.3467, -71.0972),
    "CHC": (41.9484, -87.6553),
    "CHW": (41.8300, -87.6338),
    "CIN": (39.0979, -84.5082),
    "CLE": (41.4962, -81.6852),
    "COL": (39.7559, -104.9942),
    "DET": (42.3390, -83.0485),
    "HOU": (29.7573, -95.3555),
    "KC": (39.0517, -94.4803),
    "LAA": (33.8003, -117.8827),
    "LAD": (34.0739, -118.2400),
    "MIA": (25.7781, -80.2197),
    "MIL": (43.0280, -87.9712),
    "MIN": (44.9817, -93.2776),
    "NYM": (40.7571, -73.8458),
    "NYY": (40.8296, -73.9262),
    "OAK": (37.7516, -122.2005),
    "PHI": (39.9061, -75.1665),
    "PIT": (40.4469, -80.0057),
    "SD": (32.7073, -117.1566),
    "SEA": (47.5914, -122.3325),
    "SF": (37.7786, -122.3893),
    "STL": (38.6226, -90.1928),
    "TB": (27.7683, -82.6534),
    "TEX": (32.7473, -97.0847),
    "TOR": (43.6414, -79.3894),
    "WSN": (38.8730, -77.0074),
}

WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "").strip()
_WEATHER_CACHE = {}

if not args.no_cache:
    pb.cache.enable()

print(f"\n💎 Diamond Savant — full data fetch  ({YEAR} season · {FETCH_DATE})\n")

# ─────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────

def log(msg, level='info'):
    icons = {'info': '  ', 'ok': '  ✅', 'warn': '  ⚠️ ', 'err': '  ❌'}
    print(f"{icons.get(level,'  ')}{msg}", flush=True)


def fetch_json(url, timeout=12):
    request = urllib.request.Request(url, headers={"User-Agent": "DiamondSavant/3.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def game_local_hour(game_time: str, home_team: str) -> int | None:
    timezone_name = TEAM_TIMEZONES.get(norm_team(home_team))
    if not game_time or not timezone_name:
        return None
    try:
        start_dt = datetime.fromisoformat(str(game_time).replace("Z", "+00:00"))
        return start_dt.astimezone(ZoneInfo(timezone_name)).hour
    except Exception:
        return None


TEAM_WTTR_CITY = {
    "ARI": "Phoenix+AZ", "ATH": "Las+Vegas+NV", "ATL": "Atlanta+GA",
    "BAL": "Baltimore+MD", "BOS": "Boston+MA", "CHC": "Chicago+IL",
    "CWS": "Chicago+IL", "CIN": "Cincinnati+OH", "CLE": "Cleveland+OH",
    "COL": "Denver+CO", "DET": "Detroit+MI", "HOU": "Houston+TX",
    "KC": "Kansas+City+MO", "LAA": "Anaheim+CA", "LAD": "Los+Angeles+CA",
    "MIA": "Miami+FL", "MIL": "Milwaukee+WI", "MIN": "Minneapolis+MN",
    "NYM": "New+York+NY", "NYY": "New+York+NY", "OAK": "Oakland+CA",
    "PHI": "Philadelphia+PA", "PIT": "Pittsburgh+PA", "SD": "San+Diego+CA",
    "SEA": "Seattle+WA", "SF": "San+Francisco+CA", "STL": "St+Louis+MO",
    "TB": "St+Petersburg+FL", "TEX": "Arlington+TX", "TOR": "Toronto+ON",
    "WSN": "Washington+DC", "WSH": "Washington+DC",
}

def _fetch_wttr_weather(home_team: str) -> dict:
    """Fetch weather from wttr.in (free, no API key required)."""
    import ssl
    city = TEAM_WTTR_CITY.get(home_team)
    coords = TEAM_WEATHER_COORDS.get(home_team)
    if not city and not coords:
        return {}
    # Prefer coords for accuracy
    query = f"{coords[0]},{coords[1]}" if coords else city
    url = f"https://wttr.in/{query}?format=j1"
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        import urllib.request as _ur
        req = _ur.Request(url, headers={"User-Agent": "DiamondSavant/1.0"})
        resp = _ur.urlopen(req, timeout=8, context=ctx)
        payload = json.loads(resp.read().decode("utf-8"))
        cur = (payload.get("current_condition") or [{}])[0]
        wind_mph = safe(cur.get("windspeedMiles"), 1)
        wind_dir_deg = safe(cur.get("winddirDegree"), 1)
        # Approximate wind-out component based on ballpark orientation (simplified)
        # 0=N,90=E,180=S,270=W — outfield typically faces East/NE, wind-out if coming from behind home plate
        import math
        wind_out_mph = round(float(wind_mph or 0) * math.cos(math.radians(float(wind_dir_deg or 0) - 45)), 1)
        weather = {
            "temperatureF": safe(cur.get("temp_F"), 1),
            "humidity": safe(cur.get("humidity"), 1),
            "windMph": wind_mph,
            "windDir": wind_dir_deg,
            "windDir16": (cur.get("winddir16Point") or [{}])[0].get("value") if isinstance(cur.get("winddir16Point"), list) else cur.get("winddir16Point"),
            "windOutMph": wind_out_mph,
            "summary": ((cur.get("weatherDesc") or [{}])[0].get("value") or "").strip(),
            "precipitation": safe(cur.get("precipMM"), 2),
            "feelsLikeF": safe(cur.get("FeelsLikeF"), 1),
            "source": "wttr.in",
        }
        return weather
    except Exception as exc:
        log(f"wttr.in weather fetch failed for {home_team}: {exc}", "warn")
        return {}


def fetch_weather_context(home_team: str) -> dict:
    home_team = norm_team(home_team)
    cache_key = (home_team, FETCH_DATE)
    if cache_key in _WEATHER_CACHE:
        return _WEATHER_CACHE[cache_key]

    # Try OpenWeatherMap first if API key is set
    if WEATHER_API_KEY:
        coords = TEAM_WEATHER_COORDS.get(home_team)
        if coords:
            lat, lon = coords
            params = urllib.parse.urlencode(
                {
                    "lat": lat,
                    "lon": lon,
                    "units": "imperial",
                    "appid": WEATHER_API_KEY,
                }
            )
            try:
                payload = fetch_json(f"https://api.openweathermap.org/data/2.5/weather?{params}")
                weather = {
                    "temperatureF": safe(((payload.get("main") or {}).get("temp")), 1),
                    "humidity": safe(((payload.get("main") or {}).get("humidity")), 1),
                    "windMph": safe(((payload.get("wind") or {}).get("speed")), 1),
                    "windDir": safe(((payload.get("wind") or {}).get("deg")), 1),
                    "summary": str(((payload.get("weather") or [{}])[0].get("description") or "")).strip(),
                    "precipitation": safe((((payload.get("rain") or {}).get("1h")) or ((payload.get("snow") or {}).get("1h"))), 2),
                    "source": "openweathermap",
                }
                _WEATHER_CACHE[cache_key] = weather
                return weather
            except Exception as exc:
                log(f"OpenWeatherMap failed for {home_team}: {exc}", "warn")

    # Fallback to wttr.in (no API key required)
    weather = _fetch_wttr_weather(home_team)
    if weather:
        _WEATHER_CACHE[cache_key] = weather
        return weather

    _WEATHER_CACHE[cache_key] = {}
    return {}

def safe(val, dec=4):
    try:
        if val is None or (isinstance(val, float) and (pd.isna(val) or val != val)):
            return None
        v = float(val)
        return round(v, dec) if v == v and abs(v) < 1e15 else None
    except (TypeError, ValueError):
        s = str(val).strip()
        return s if s else None

def pct_to_float(val):
    if val is None: return None
    try:
        return round(float(str(val).replace('%','').strip()), 2)
    except ValueError:
        return None


def pct_like_value(val):
    numeric = safe(val)
    if numeric is None:
        return None
    return round(numeric * 100.0, 3) if 0 <= numeric <= 1 else numeric

def first_present(row, keys):
    for key in keys:
        if key in row and row.get(key) is not None:
            return row.get(key)
    return None

def innings_to_float(ip):
    if ip is None:
        return 0.0
    try:
        text = str(ip).strip()
        if not text:
            return 0.0
        if '.' not in text:
            return float(text)
        whole, frac = text.split('.', 1)
        outs = int(frac[:1]) if frac[:1].isdigit() else 0
        return int(whole) + (outs / 3.0)
    except (TypeError, ValueError):
        return 0.0

def calc_era(earned_runs, innings_pitched):
    return round((earned_runs * 9.0) / innings_pitched, 3) if innings_pitched > 0 else None

def calc_whip(walks, hits, innings_pitched):
    return round((walks + hits) / innings_pitched, 3) if innings_pitched > 0 else None

def full_name(row, last='last_name', first='first_name'):
    # Handle Savant's combined 'last_name, first_name' column
    combined = str(row.get('last_name, first_name', '') or '')
    if combined and ',' in combined:
        parts = combined.split(',', 1)
        return f"{parts[1].strip()} {parts[0].strip()}"
    return f"{str(row.get(first,'')).strip()} {str(row.get(last,'')).strip()}".strip()


def _split_savant_names(df: 'pd.DataFrame') -> 'pd.DataFrame':
    """Split Savant's 'last_name, first_name' column into first_name, last_name, Name."""
    col = 'last_name, first_name'
    if col not in df.columns:
        return df
    df = df.copy()
    parts = df[col].str.split(', ', n=1, expand=True)
    df['last_name'] = parts[0].fillna('')
    df['first_name'] = parts[1].fillna('') if 1 in parts.columns else ''
    df['Name'] = (df['first_name'] + ' ' + df['last_name']).str.strip()
    return df


def normalize_player_name(raw):
    text = str(raw or '').replace('"', '').strip()
    if not text:
        return ''
    if ',' in text:
        last, first = [part.strip() for part in text.split(',', 1)]
        return f"{first} {last}".strip()
    return text


def normalize_umpire_name(raw):
    text = normalize_player_name(raw)
    if not text:
        return ''
    return ' '.join(text.split()).strip().lower()


def clamp(value, low, high):
    return max(low, min(high, value))


def first_existing_path(candidates):
    for path in candidates:
        if path and Path(path).exists():
            return Path(path)
    return None


def normalize_score(value, low, high, fallback=0.5, invert=False):
    numeric = safe(value, 6)
    if numeric is None:
        return fallback
    span = max(high - low, 1e-9)
    scaled = (float(numeric) - low) / span
    scaled = clamp(scaled, 0.0, 1.0)
    return round(1.0 - scaled if invert else scaled, 4)


PITCH_TYPE_ALIASES = {
    'ff': 'FF',
    'four-seam fastball': 'FF',
    'four_seam': 'FF',
    '4-seam': 'FF',
    '4 seam': 'FF',
    'fastball': 'FF',
    'si': 'SI',
    'sinker': 'SI',
    'sl': 'SL',
    'slider': 'SL',
    'ch': 'CH',
    'changeup': 'CH',
    'cu': 'CU',
    'curveball': 'CU',
    'fc': 'FC',
    'cutter': 'FC',
}


def canonical_pitch_code(raw):
    return PITCH_TYPE_ALIASES.get(str(raw or '').strip().lower())


def infer_primary_pitch_from_usage(usage_map, explicit=None):
    explicit_code = canonical_pitch_code(explicit)
    if explicit_code:
        return explicit_code
    if not usage_map:
        return None
    fastball_usage = scale_percent_like(usage_map.get('FF'))
    if fastball_usage is not None and fastball_usage > 50:
        return 'FF'
    ranked = [
        (pitch_code, scale_percent_like(value))
        for pitch_code, value in usage_map.items()
        if scale_percent_like(value) is not None
    ]
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked[0][0]


def average_latest_season_rows(df, name_fields, id_fields, season_fields=('season', 'year')):
    working = df.copy()
    working['_name_key'] = working.apply(
        lambda row: normalize_player_name(first_present(row, name_fields)).lower(),
        axis=1,
    )
    working['_id_key'] = working.apply(
        lambda row: str(int(first_present(row, id_fields)))
        if pd.notna(first_present(row, id_fields))
        else None,
        axis=1,
    )
    working = working[(working['_name_key'] != '') | working['_id_key'].notna()].copy()
    season_col = next((col for col in season_fields if col in working.columns), None)
    if season_col:
        working[season_col] = pd.to_numeric(working[season_col], errors='coerce')
    grouped = []
    for _, grp in working.groupby(['_id_key', '_name_key'], dropna=False):
        if season_col and grp[season_col].notna().any():
            max_season = grp[season_col].max()
            grp = grp[grp[season_col] == max_season]
        grouped.append(grp)
    return grouped


def numeric_mean(group, columns):
    column = next((col for col in columns if col in group.columns), None)
    if not column:
        return None
    return safe(pd.to_numeric(group[column], errors='coerce').mean())


def scale_percent_like(value):
    numeric = safe(value, 6)
    if numeric is None:
        return None
    if 0 <= numeric <= 1:
        return round(numeric * 100.0, 4)
    return numeric

_TEAM_MAP = {
    'Yankees':'NYY','Dodgers':'LAD','Astros':'HOU','Braves':'ATL','Phillies':'PHI',
    'Red Sox':'BOS','Mets':'NYM','Padres':'SD','Mariners':'SEA','Tigers':'DET',
    'Orioles':'BAL','Twins':'MIN','Giants':'SF','Guardians':'CLE','Rangers':'TEX',
    'Blue Jays':'TOR','Brewers':'MIL','Diamondbacks':'ARI','Cardinals':'STL',
    'Reds':'CIN','Pirates':'PIT','Nationals':'WSH','Athletics':'OAK','Marlins':'MIA',
    'Rockies':'COL','Angels':'LAA','Rays':'TB','Cubs':'CHC','Royals':'KC','White Sox':'CWS',
    'NYY':'NYY','LAD':'LAD','HOU':'HOU','ATL':'ATL','PHI':'PHI','BOS':'BOS','NYM':'NYM',
    'SD':'SD','SEA':'SEA','DET':'DET','BAL':'BAL','MIN':'MIN','SF':'SF','CLE':'CLE',
    'TEX':'TEX','TOR':'TOR','MIL':'MIL','ARI':'ARI','STL':'STL','CIN':'CIN','PIT':'PIT',
    'WSH':'WSH','OAK':'OAK','MIA':'MIA','COL':'COL','LAA':'LAA','TB':'TB','CHC':'CHC',
    'KC':'KC','CWS':'CWS',
}

def norm_team(raw):
    if not raw or (isinstance(raw, float) and (raw != raw)):
        return '???'
    s = str(raw).strip()
    if s in _TEAM_MAP: return _TEAM_MAP[s]
    for k, v in _TEAM_MAP.items():
        if k in s: return v
    return s[:3].upper()


def parse_fetch_date(value):
    try:
        return datetime.fromisoformat(str(value)[:10]).date()
    except ValueError:
        return date.today()


def estimate_woba_from_ops(ops, fallback=.320):
    value = safe(ops)
    if value is None:
        return fallback
    # Lightweight approximation that keeps us dependency-light for the daily snapshot.
    return round(max(.260, min(.460, 0.238 + (float(value) * 0.118))), 4)


CURRENT_YEAR_STATCAST_MIN_PA = 10   # lowered from 25 — early season has fewer PA
CURRENT_YEAR_BARREL_MIN_BBE = 5    # lowered from 15 — early season has fewer BBE
CURRENT_YEAR_SPRINT_MIN_OPP = 1    # lowered from 8 — accept any sprint observation early season


def derive_xwoba_profile(rec):
    pa = safe(rec.get('pa25')) or safe(rec.get('pa')) or 0.0
    raw_xwoba = safe(rec.get('xwOBA'))
    season_woba = safe(rec.get('woba25')) or safe(rec.get('woba'))
    ops = safe(rec.get('ops25')) or safe(rec.get('ops')) or 0.720
    estimated_from_ops = estimate_woba_from_ops(ops)
    existing_source = str(rec.get('xwoba_source') or '').strip()

    if raw_xwoba is not None:
        source = existing_source or 'statcast'
        confidence = min(0.98, 0.58 + min(pa, 650.0) / 900.0)
        value = raw_xwoba
        missing = 0
    elif season_woba is not None:
        source = 'woba_blend'
        confidence = min(0.78, 0.46 + min(pa, 650.0) / 1800.0)
        value = round((season_woba * 0.72) + (estimated_from_ops * 0.28), 4)
        missing = 1
    else:
        source = 'ops_estimate'
        confidence = min(0.62, 0.34 + min(pa, 650.0) / 2600.0)
        value = estimated_from_ops
        missing = 1

    return {
        'xwOBA_est': round(value, 4),
        'xwoba_source': source,
        'xwoba_confidence': round(max(0.15, min(confidence, 0.99)), 3),
        'xwoba_missing': missing,
    }


def record_statcast_richness(rec):
    score = 0
    for key in ('xwOBA', 'woba', 'avgEV', 'hardHit', 'barrel', 'xba', 'sprintSpeed', 'batSpeedAvg'):
        if safe(rec.get(key)) is not None:
            score += 1
    pa = safe(rec.get('pa25')) or safe(rec.get('pa')) or 0.0
    score += min(3, int(float(pa) / 120.0)) if pa else 0
    return score


def merge_player_records(existing, incoming):
    if not existing:
        return dict(incoming)
    merged = dict(existing)
    for key, value in incoming.items():
        if value is None:
            continue
        if key not in merged or merged.get(key) in (None, '', {}, []):
            merged[key] = value
            continue
        if key in {'source', 'xwoba_source'}:
            if record_statcast_richness(incoming) > record_statcast_richness(existing):
                merged[key] = value
            continue
        if key == 'pitch_type_splits' and isinstance(value, dict):
            base = merged.get(key) or {}
            combo = dict(base)
            for pitch_code, payload in value.items():
                if pitch_code not in combo:
                    combo[pitch_code] = payload
                elif isinstance(combo[pitch_code], dict) and isinstance(payload, dict):
                    combo[pitch_code] = {**combo[pitch_code], **{k: v for k, v in payload.items() if v is not None}}
            merged[key] = combo
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **{k: v for k, v in value.items() if v is not None}}
            continue
        if record_statcast_richness(incoming) >= record_statcast_richness(existing):
            merged[key] = value
    return merged


def consolidate_players(players):
    grouped = {}
    order = []
    for rec in players.values():
        if not rec:
            continue
        name = normalize_player_name(rec.get('name'))
        if not name:
            continue
        key = name.lower()
        if key not in grouped:
            grouped[key] = dict(rec)
            order.append(key)
        else:
            grouped[key] = merge_player_records(grouped[key], rec)
    return [grouped[key] for key in order]


def player_needs_prior_statcast(rec):
    pa = safe(rec.get('pa25')) or safe(rec.get('pa')) or 0.0
    has_quality = any(
        safe(rec.get(key)) is not None
        for key in ('xwOBA', 'avgEV', 'hardHit', 'barrel', 'xba')
    )
    if not has_quality:
        return True
    return float(pa) < CURRENT_YEAR_STATCAST_MIN_PA


def player_needs_prior_running(rec):
    opp = safe(rec.get('pa25')) or safe(rec.get('pa')) or 0.0
    return safe(rec.get('sprintSpeed')) is None and float(opp) < CURRENT_YEAR_SPRINT_MIN_OPP


def backfill_from_prior_season(current_players, prior_players, prior_year):
    prior_by_name = {normalize_player_name(player.get('name')).lower(): player for player in prior_players if normalize_player_name(player.get('name'))}
    enriched = []
    statcast_keys = (
        'xwOBA', 'woba', 'xba', 'xslg', 'avgEV', 'ev95', 'hardHit', 'barrel',
        'launchAngle', 'whiffRate', 'kPct', 'bbPct', 'xwOBA_est',
    )
    running_keys = ('sprintSpeed', 'batSpeedAvg', 'fastSwingRate', 'blastsContact')
    split_keys = ('pitch_type_splits', 'avg_vs_FF', 'avg_vs_SL', 'avg_vs_CH', 'avg_vs_ff', 'avg_vs_sl', 'avg_vs_ch')

    for rec in current_players:
        merged = dict(rec)
        name_key = normalize_player_name(rec.get('name')).lower() if normalize_player_name(rec.get('name')) else ''
        prior = prior_by_name.get(name_key)
        if not prior:
            merged.update(derive_xwoba_profile(merged))
            enriched.append(merged)
            continue

        if player_needs_prior_statcast(merged):
            for key in statcast_keys + split_keys:
                if merged.get(key) in (None, '', {}, []):
                    prior_value = prior.get(key)
                    if prior_value not in (None, '', {}, []):
                        merged[key] = prior_value
            if merged.get('xwOBA') is not None:
                merged['xwoba_source'] = f'prior_{prior_year}_statcast'
                merged['statcast_backfill_year'] = prior_year

        if player_needs_prior_running(merged):
            for key in running_keys:
                if merged.get(key) in (None, '', {}, []):
                    prior_value = prior.get(key)
                    if prior_value not in (None, '', {}, []):
                        merged[key] = prior_value

        merged.update(derive_xwoba_profile(merged))
        enriched.append(merged)
    return enriched


def classify_bullpen_usage(total_pitches, total_appearances, rest_days):
    stress = (total_pitches or 0) + ((total_appearances or 0) * 10) - ((rest_days or 0) * 14)
    if stress >= 85:
        return 'High'
    if stress >= 45:
        return 'Medium'
    return 'Low'


# ─────────────────────────────────────────────────────────────────
# ── PYBASEBALL SOURCES ────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────

def fetch_expected_stats(year):
    print("📊 Statcast expected stats...")
    getter = getattr(pb, "statcast_expected_stats", None) or getattr(pb, "statcast_batter_expected_stats", None)
    if getter is None:
        log("No pybaseball hitter expected-stats endpoint available", 'warn')
        return pd.DataFrame()
    for minPA in [10, 1]:
        try:
            df = getter(year=year, minPA=minPA)
            if len(df) > 20:
                df = _split_savant_names(df)
                log(f"{len(df)} batters  (minPA={minPA})", 'ok'); return df
        except Exception as e:
            log(f"minPA={minPA}: {e}", 'warn')
    if year > 2020:
        log(f"No hitter Statcast for {year}; falling back to {year-1}", 'warn')
        for minPA in [50, 10]:
            try:
                df = getter(year=year - 1, minPA=minPA)
                if len(df) > 20:
                    df = _split_savant_names(df)
                    log(f"{len(df)} prior-season batters  ({year-1}, minPA={minPA})", 'ok')
                    return df
            except Exception as e:
                log(f"fallback {year-1} minPA={minPA}: {e}", 'warn')
    return pd.DataFrame()

def fetch_sprint_speed(year):
    print("⚡ Sprint speed...")
    current_df = pd.DataFrame()
    for mo in [1]:   # accept any sprint observation — early season has very few
        try:
            df = pb.statcast_sprint_speed(year=year, min_opp=mo)
            if len(df) > 20:
                log(f"{len(df)} players  (min_opp={mo})", 'ok')
                current_df = df
                break
        except Exception as e:
            log(f"min_opp={mo}: {e}", 'warn')
    # Always fetch prior season — merged in to fill gaps for players with no current data
    prior_df = pd.DataFrame()
    if year > 2020:
        try:
            prior_df = pb.statcast_sprint_speed(year=year - 1, min_opp=10)
            if len(prior_df) > 20:
                log(f"{len(prior_df)} prior-season sprint rows ({year-1})", 'ok')
        except Exception as e:
            log(f"sprint fallback {year-1}: {e}", 'warn')
    # Merge: current takes priority, prior fills gaps
    if not prior_df.empty and not current_df.empty:
        pid_col = next((c for c in ('player_id', 'batter') if c in current_df.columns), None)
        if pid_col and pid_col in prior_df.columns:
            current_ids = set(current_df[pid_col].dropna().astype(int))
            gap_rows = prior_df[~prior_df[pid_col].astype(int).isin(current_ids)]
            merged = pd.concat([current_df, gap_rows], ignore_index=True)
            log(f"Sprint merged: {len(current_df)} current + {len(gap_rows)} prior-fill = {len(merged)} total", 'ok')
            return merged
    if not current_df.empty:
        return current_df
    if not prior_df.empty:
        log(f"Using prior-season sprint only ({year-1})", 'warn')
        return prior_df
    return pd.DataFrame()

def fetch_bat_tracking(year):
    print("🏏 Bat tracking (2024+)...")
    if year < 2024:
        log("Not available before 2024", 'warn'); return pd.DataFrame()
    getter = getattr(pb, "statcast_bat_tracking", None) or getattr(pb, "statcast_batter_exitvelo_barrels", None)
    if getter is None:
        log("No pybaseball bat-tracking endpoint available", 'warn')
        return pd.DataFrame()
    current_df = pd.DataFrame()
    for ms in [10, 1]:
        try:
            if getter.__name__ == "statcast_batter_exitvelo_barrels":
                df = getter(year=year, minBBE=ms)
            else:
                df = getter(year=year, min_swings=ms)
            if len(df) > 10:
                log(f"{len(df)} players  (min_swings={ms})", 'ok')
                current_df = df
                break
        except Exception as e:
            log(f"min_swings={ms}: {e}", 'warn')
    # Always fetch prior season as fallback for players missing current-year data
    # (early season: most players have <10 swings so current_df will be thin)
    prior_df = pd.DataFrame()
    if year >= 2024:
        try:
            if getter.__name__ == "statcast_batter_exitvelo_barrels":
                prior_df = getter(year=year - 1, minBBE=50)
            else:
                prior_df = getter(year=year - 1, min_swings=50)
            if len(prior_df) > 10:
                log(f"{len(prior_df)} prior-season bat-tracking rows ({year-1})", 'ok')
        except Exception as e:
            log(f"bat-tracking fallback {year-1}: {e}", 'warn')
    # Merge: current year takes priority, prior fills gaps
    if not prior_df.empty and not current_df.empty:
        pid_col = next((c for c in ('player_id', 'batter') if c in current_df.columns), None)
        if pid_col and pid_col in prior_df.columns:
            current_ids = set(current_df[pid_col].dropna().astype(int))
            gap_rows = prior_df[~prior_df[pid_col].astype(int).isin(current_ids)]
            merged = pd.concat([current_df, gap_rows], ignore_index=True)
            log(f"Bat tracking merged: {len(current_df)} current + {len(gap_rows)} prior-fill = {len(merged)} total", 'ok')
            return merged
    if not current_df.empty:
        return current_df
    if not prior_df.empty:
        log(f"Using prior-season bat-tracking only ({year-1})", 'warn')
        return prior_df
    return pd.DataFrame()


def fetch_catcher_framing_csv(path=CATCHER_FRAMING_CSV):
    print("🧤 Catcher framing CSV...")
    if not path.exists():
        log(f"{path.name} not found", 'warn')
        return {}
    try:
        df = pd.read_csv(path)
    except Exception as e:
        log(f"{path.name}: {e}", 'warn')
        return {}

    result = {}
    for _, row in df.iterrows():
        name = normalize_player_name(row.get('name'))
        mlb_id = str(int(row.get('id'))) if pd.notna(row.get('id')) else None
        rec = {
            'name': name,
            'framing_pitches': safe(row.get('pitches'), 0),
            'framing_runs': safe(row.get('rv_tot')),
            'framing_rate': safe(row.get('pct_tot')),
        }
        if mlb_id:
            result[mlb_id] = rec
        if name:
            result[name.lower()] = rec
    log(f"{len(df)} catcher framing rows", 'ok')
    return result


def fetch_abs_batter_csv(path=ABS_BATTER_CSV):
    print("🤖 ABS batter challenges CSV...")
    if not path.exists():
        log(f"{path.name} not found", 'warn')
        return {}
    try:
        df = pd.read_csv(path)
    except Exception as e:
        log(f"{path.name}: {e}", 'warn')
        return {}

    result = {}
    for _, row in df.iterrows():
        name = normalize_player_name(row.get('entity_name'))
        if not name:
            continue
        rec = {
            'name': name,
            'team': norm_team(row.get('team_abbr')),
            'abs_total_vs_expected': safe(row.get('total_vs_expected')),
            'abs_net_for': safe(row.get('net_for')),
            'abs_net_against': safe(row.get('net_against')),
            'abs_challenges': safe(row.get('n_challenges'), 0),
            'abs_overturns': safe(row.get('n_overturns'), 0),
            'abs_confirms': safe(row.get('n_confirms'), 0),
            'abs_overturn_rate': safe(row.get('rate_overturns')),
            'abs_exp_challenges': safe(row.get('exp_chal')),
            'abs_strikeouts_flip': safe(row.get('n_strikeouts_flip'), 0),
            'abs_walks_flip': safe(row.get('n_walks_flip'), 0),
            'abs_challenges_against': safe(row.get('n_challenges_against'), 0),
            'abs_overturn_rate_against': safe(row.get('rate_overturns_against')),
        }
        result[name.lower()] = rec
    log(f"{len(df)} ABS batter rows", 'ok')
    return result


def load_expected_pitching_csv(candidates=EXPECTED_STATS_CSV_CANDIDATES):
    print("📁 Expected pitching CSV...")
    path = first_existing_path(candidates)
    if not path:
        log("expected_stats.csv not found", 'warn')
        return {}
    try:
        df = pd.read_csv(path)
    except Exception as e:
        log(f"{path.name}: {e}", 'warn')
        return {}

    result = {}
    for _, row in df.iterrows():
        name = normalize_player_name(row.get('last_name, first_name'))
        if not name:
            continue
        player_id = str(int(row.get('player_id'))) if pd.notna(row.get('player_id')) else None
        pa = safe(row.get('pa'))
        hr_total = safe(row.get('hr_total'))
        rec = {
            'name': name,
            'est_ba_allowed': safe(row.get('est_ba')),
            'est_slg_allowed': safe(row.get('est_slg')),
            'est_woba_allowed': safe(row.get('est_woba')),
            'xera_csv': safe(row.get('xera')),
            'era_minus_xera_diff': safe(row.get('era_minus_xera_diff')),
            'pa_against_csv': pa,
            'hr_per_pa_allowed': round((float(hr_total) / float(pa)), 4) if hr_total is not None and pa and float(pa) > 0 else None,
        }
        if player_id:
            result[player_id] = rec
        result[name.lower()] = rec
    log(f"{len(df)} expected pitching rows", 'ok')
    return result


def load_pitcher_homerun_csv(candidates=PITCHER_HR_CSV_CANDIDATES):
    print("📁 Pitcher HR CSV...")
    path = first_existing_path(candidates)
    if not path:
        log("pitcher homeruns csv not found", 'warn')
        return {}
    try:
        df = pd.read_csv(path)
    except Exception as e:
        log(f"{path.name}: {e}", 'warn')
        return {}

    result = {}
    for _, row in df.iterrows():
        name = normalize_player_name(row.get('player'))
        if not name:
            continue
        player_id = str(int(row.get('player_id'))) if pd.notna(row.get('player_id')) else None
        rec = {
            'name': name,
            'hr_total_allowed': safe(row.get('hr_total')),
            'xhr_allowed': safe(row.get('xhr')),
            'xhr_diff_allowed': safe(row.get('xhr_diff')),
            'avg_hr_trot_allowed': safe(row.get('avg_hr_trot')),
            'no_doubter_per_allowed': safe(row.get('no_doubter_per')),
            'doubters_allowed': safe(row.get('doubters')),
            'mostly_gone_allowed': safe(row.get('mostly_gone')),
            'no_doubters_allowed': safe(row.get('no_doubters')),
        }
        if player_id:
            result[player_id] = rec
        result[name.lower()] = rec
    log(f"{len(df)} pitcher HR rows", 'ok')
    return result


def load_batter_homerun_csv(candidates=BATTER_HR_CSV_CANDIDATES):
    print("📁 Batter HR CSV...")
    path = first_existing_path(candidates)
    if not path:
        log("batter homeruns csv not found", 'warn')
        return {}
    try:
        df = pd.read_csv(path)
    except Exception as e:
        log(f"{path.name}: {e}", 'warn')
        return {}

    result = {}
    for _, row in df.iterrows():
        name = normalize_player_name(row.get('player'))
        if not name:
            continue
        player_id = str(int(row.get('player_id'))) if pd.notna(row.get('player_id')) else None
        rec = {
            'name': name,
            'hr_total_csv': safe(row.get('hr_total')),
            'xhr': safe(row.get('xhr')),
            'xhr_diff': safe(row.get('xhr_diff')),
            'avg_hr_trot': safe(row.get('avg_hr_trot')),
            'no_doubter_per': safe(row.get('no_doubter_per')),
            'doubters': safe(row.get('doubters')),
            'mostly_gone': safe(row.get('mostly_gone')),
            'no_doubters': safe(row.get('no_doubters')),
        }
        if player_id:
            result[player_id] = rec
        result[name.lower()] = rec
    log(f"{len(df)} batter HR rows", 'ok')
    return result


def load_pitcher_statcast_against_csv(candidates=PITCHER_STATCAST_AGAINST_CSV_CANDIDATES):
    print("📁 Pitcher Statcast-against CSV...")
    path = first_existing_path(candidates)
    if not path:
        log("pitcher_statcast_against.csv not found", 'warn')
        return {}
    try:
        df = pd.read_csv(path)
    except Exception as e:
        log(f"{path.name}: {e}", 'warn')
        return {}

    result = {}
    groups = average_latest_season_rows(
        df,
        name_fields=['player', 'pitcher', 'name', 'last_name, first_name'],
        id_fields=['player_id', 'pitcher_id'],
    )
    for grp in groups:
        row = grp.iloc[0]
        name = normalize_player_name(first_present(row, ['player', 'pitcher', 'name', 'last_name, first_name']))
        if not name:
            continue
        player_id = first_present(row, ['player_id', 'pitcher_id'])
        player_id = str(int(player_id)) if pd.notna(player_id) else None
        usage_map = {}
        for column, pitch_code in (
            ('fastball_usage', 'FF'),
            ('four_seam_usage', 'FF'),
            ('ff_usage', 'FF'),
            ('sinker_usage', 'SI'),
            ('si_usage', 'SI'),
            ('slider_usage', 'SL'),
            ('sl_usage', 'SL'),
            ('changeup_usage', 'CH'),
            ('ch_usage', 'CH'),
            ('curveball_usage', 'CU'),
            ('cu_usage', 'CU'),
            ('cutter_usage', 'FC'),
            ('fc_usage', 'FC'),
        ):
            if column in grp.columns:
                value = scale_percent_like(grp[column].mean())
                if value is not None:
                    usage_map[pitch_code] = value
        allowed_stats = {
            'barrel_allowed': scale_percent_like(numeric_mean(grp, ['barrel_allowed', 'barrel_pct_allowed', 'brl_percent'])),
            'hard_hit_allowed': scale_percent_like(numeric_mean(grp, ['hard_hit_allowed', 'hard_hit_pct_allowed', 'hard_hit_percent'])),
            'avg_ev_allowed': numeric_mean(grp, ['avg_ev_allowed', 'avg_hit_speed', 'avg_ev']),
            'launch_angle_allowed': numeric_mean(grp, ['launch_angle_allowed', 'launch_angle_avg', 'launch_angle']),
            'hr_per_pa_allowed': numeric_mean(grp, ['hr_per_pa_allowed', 'hr_pa_allowed']),
            'whiff_rate_allowed': scale_percent_like(numeric_mean(grp, ['whiff_rate_allowed', 'whiff_pct_allowed', 'whiff_rate', 'whiff_percent'])),
        }
        primary_pitch = infer_primary_pitch_from_usage(
            usage_map,
            explicit=first_present(row, ['primary_pitch', 'primary_pitch_type']),
        )
        rec = {
            'name': name,
            'allowed_stats': {k: v for k, v in allowed_stats.items() if v is not None},
            'pitch_usage': usage_map,
            'primary_pitch_type': primary_pitch,
            'primaryPitchType': primary_pitch,
            **{k: v for k, v in allowed_stats.items() if v is not None},
            **{f'{code.lower()}_usage': value for code, value in usage_map.items()},
        }
        if player_id:
            result[player_id] = rec
        result[name.lower()] = rec
    log(f"{len(df)} pitcher Statcast-against rows", 'ok')
    return result


def load_batter_pitch_type_splits_csv(candidates=BATTER_PITCH_SPLITS_CSV_CANDIDATES):
    print("📁 Batter pitch-type splits CSV...")
    path = first_existing_path(candidates)
    if not path:
        log("batter_pitch_type_splits.csv not found", 'warn')
        return {}
    try:
        df = pd.read_csv(path)
    except Exception as e:
        log(f"{path.name}: {e}", 'warn')
        return {}

    result = {}
    groups = average_latest_season_rows(
        df,
        name_fields=['player', 'batter', 'name', 'last_name, first_name'],
        id_fields=['player_id', 'batter_id'],
    )
    for grp in groups:
        row = grp.iloc[0]
        name = normalize_player_name(first_present(row, ['player', 'batter', 'name', 'last_name, first_name']))
        if not name:
            continue
        player_id = first_present(row, ['player_id', 'batter_id'])
        player_id = str(int(player_id)) if pd.notna(player_id) else None
        split_payload = {}
        pitch_column = 'pitch_type' if 'pitch_type' in grp.columns else ('pitch' if 'pitch' in grp.columns else None)
        if pitch_column:
            for pitch_value, pitch_grp in grp.groupby(grp[pitch_column].astype(str)):
                pitch_code = canonical_pitch_code(pitch_value)
                if not pitch_code:
                    continue
                split_payload[pitch_code] = {
                    'avg': numeric_mean(pitch_grp, ['avg', 'ba', 'batting_avg']),
                    'xwoba': numeric_mean(pitch_grp, ['xwoba', 'est_woba', 'expected_woba']),
                    'woba': numeric_mean(pitch_grp, ['woba']),
                    'ops': numeric_mean(pitch_grp, ['ops']),
                    'whiff': numeric_mean(pitch_grp, ['whiff', 'whiff_rate', 'whiff_percent']),
                }
        flat = {}
        for pitch_code, stats in split_payload.items():
            lowered = pitch_code.lower()
            for stat_key, value in stats.items():
                if value is not None:
                    flat[f'{stat_key}_vs_{lowered}'] = value
        rec = {'pitch_type_splits': split_payload, **flat}
        for target_key in [player_id, name.lower()]:
            if not target_key:
                continue
            result.setdefault(target_key, {})
            existing = result[target_key].get('pitch_type_splits') or {}
            merged = {**existing, **split_payload}
            result[target_key].update({k: v for k, v in flat.items() if v is not None})
            result[target_key]['pitch_type_splits'] = merged
    log(f"{len(df)} batter pitch split rows", 'ok')
    return result


def ensure_umpire_cache_table():
    con = sqlite3.connect(CACHE_DB_PATH)
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS umpire_stats (
            cache_key TEXT PRIMARY KEY,
            season INTEGER,
            window_start TEXT,
            window_end TEXT,
            generated_at TEXT,
            payload_json TEXT NOT NULL
        )
        """
    )
    con.commit()
    con.close()


def load_historical_umpire_prior(paths=UMPIRE_SCORECARD_CANDIDATES):
    print("📚 Historical umpire scorecard prior...")
    scorecard_path = next((path for path in paths if path.exists()), None)
    if scorecard_path is None:
        log("Historical umpire scorecard CSV not found", 'warn')
        return {}
    try:
        df = pd.read_csv(scorecard_path)
    except Exception as exc:
        log(f"{scorecard_path.name}: {exc}", 'warn')
        return {}

    if 'umpire' not in df.columns:
        log("Historical umpire CSV missing umpire column", 'warn')
        return {}

    numeric_cols = [
        'accuracy', 'expected_accuracy', 'accuracy_above_expected',
        'consistency', 'favor_home', 'total_run_impact', 'pitches_called'
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    priors = {}
    for umpire, grp in df.groupby('umpire'):
        key = normalize_umpire_name(umpire)
        if not key:
            continue
        pitches_called = grp['pitches_called'].fillna(0).sum() if 'pitches_called' in grp else None
        priors[key] = {
            'name': str(umpire).strip(),
            'historical_accuracy': safe(grp['accuracy'].mean() / 100.0 if 'accuracy' in grp else None, 6),
            'historical_expected_accuracy': safe(grp['expected_accuracy'].mean() / 100.0 if 'expected_accuracy' in grp else None, 6),
            'historical_accuracy_plus': safe(grp['accuracy_above_expected'].mean() / 100.0 if 'accuracy_above_expected' in grp else None, 6),
            'historical_consistency': safe(grp['consistency'].mean() / 100.0 if 'consistency' in grp else None, 6),
            'historical_home_bias': safe(grp['favor_home'].mean(), 6),
            'historical_run_impact': safe(grp['total_run_impact'].mean(), 6),
            'historical_called_pitches': int(pitches_called or 0),
            'historical_games': int(len(grp)),
        }
    log(f"{len(priors)} historical umpire priors", 'ok')
    return priors


def compute_recent_umpire_tendencies(df, min_called_pitches=50):
    if df is None or df.empty or 'umpire' not in df.columns or 'description' not in df.columns:
        return {}

    called = df[df['description'].isin(['called_strike', 'ball'])].copy()
    if called.empty:
        return {}

    zone_series = pd.to_numeric(called['zone'], errors='coerce') if 'zone' in called.columns else pd.Series(index=called.index, dtype='float64')
    called['in_zone'] = zone_series.between(1, 9)
    called['called_strike'] = called['description'] == 'called_strike'

    results = {}
    for umpire, grp in called.groupby('umpire'):
        key = normalize_umpire_name(umpire)
        if not key:
            continue
        total_called = len(grp)
        if total_called < min_called_pitches:
            continue
        called_strikes = grp[grp['called_strike']]
        in_zone = grp[grp['in_zone']]
        out_zone = grp[~grp['in_zone']]
        in_zone_called = grp[grp['in_zone'] & grp['called_strike']]
        out_zone_called = grp[(~grp['in_zone']) & grp['called_strike']]
        strike_in_zone_pct = len(in_zone_called) / len(in_zone) if len(in_zone) else None
        strike_out_zone_pct = len(out_zone_called) / len(out_zone) if len(out_zone) else None
        generosity = None
        if strike_in_zone_pct is not None or strike_out_zone_pct is not None:
            generosity = (strike_out_zone_pct or 0.0) - (1.0 - (strike_in_zone_pct or 1.0))

        results[key] = {
            'name': normalize_player_name(umpire),
            'called_strike_pct': safe(grp['called_strike'].mean(), 6),
            'strike_in_zone_pct': safe(strike_in_zone_pct, 6),
            'strike_out_zone_pct': safe(strike_out_zone_pct, 6),
            'zone_pct': safe(grp['in_zone'].mean(), 6),
            'zone_width_std': safe(pd.to_numeric(called_strikes.get('plate_x'), errors='coerce').std(), 6),
            'zone_height_std': safe(pd.to_numeric(called_strikes.get('plate_z'), errors='coerce').std(), 6),
            'avg_zone_top': safe(pd.to_numeric(grp.get('sz_top'), errors='coerce').mean(), 6),
            'avg_zone_bot': safe(pd.to_numeric(grp.get('sz_bot'), errors='coerce').mean(), 6),
            'total_called_pitches': total_called,
            'generosity': safe(generosity, 6),
        }
    return results


def fetch_recent_umpire_tendencies(
    year,
    end_date=None,
    lookback_days=45,
    chunk_days=30,
    refresh_days=7,
):
    print("👨‍⚖️ Recent umpire tendencies (cached pybaseball Statcast)...")
    ensure_umpire_cache_table()
    end_dt = parse_fetch_date(end_date or date.today().isoformat())
    season_start = date(year, 3, 1)
    start_dt = max(season_start, end_dt - timedelta(days=max(lookback_days - 1, 0)))
    cache_key = f"{year}:{start_dt.isoformat()}:{end_dt.isoformat()}"

    con = sqlite3.connect(CACHE_DB_PATH)
    row = con.execute(
        "SELECT generated_at, payload_json FROM umpire_stats WHERE cache_key = ?",
        (cache_key,),
    ).fetchone()
    if row:
        generated_at = parse_fetch_date(row[0])
        if generated_at and (date.today() - generated_at).days < refresh_days:
            try:
                payload = json.loads(row[1])
                con.close()
                log(f"Loaded cached umpire tendencies ({len(payload)})", 'ok')
                return payload
            except Exception:
                pass

    frames = []
    cursor = start_dt
    while cursor <= end_dt:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end_dt)
        try:
            chunk = pb.statcast(start_dt=cursor.isoformat(), end_dt=chunk_end.isoformat())
        except Exception as exc:
            log(f"Statcast {cursor}→{chunk_end}: {exc}", 'warn')
            cursor = chunk_end + timedelta(days=1)
            continue
        if chunk is not None and not chunk.empty:
            frames.append(chunk)
        cursor = chunk_end + timedelta(days=1)

    if not frames:
        con.close()
        log("No recent umpire Statcast data for current season — trying prior season", 'warn')
        # Fallback: pull last 45 days of prior season so umpire profiles aren't empty
        try:
            import datetime as _dt
            py = year - 1
            py_end = date(py, 10, 1)
            py_start = py_end - timedelta(days=44)
            prior_chunk = pb.statcast(start_dt=py_start.isoformat(), end_dt=py_end.isoformat())
            if prior_chunk is not None and not prior_chunk.empty:
                frames.append(prior_chunk)
                log(f"Prior-season umpire Statcast fallback: {len(prior_chunk)} rows ({py})", 'ok')
        except Exception as exc:
            log(f"Prior-season umpire fallback failed: {exc}", 'warn')
        if not frames:
            return {}

    payload = compute_recent_umpire_tendencies(pd.concat(frames, ignore_index=True))
    con.execute(
        """
        INSERT INTO umpire_stats (cache_key, season, window_start, window_end, generated_at, payload_json)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(cache_key) DO UPDATE SET
            generated_at = excluded.generated_at,
            payload_json = excluded.payload_json,
            season = excluded.season,
            window_start = excluded.window_start,
            window_end = excluded.window_end
        """,
        (
            cache_key,
            year,
            start_dt.isoformat(),
            end_dt.isoformat(),
            date.today().isoformat(),
            json.dumps(payload, ensure_ascii=False),
        ),
    )
    con.commit()
    con.close()
    log(f"{len(payload)} recent umpire tendencies cached", 'ok')
    return payload


def blend_umpire_profiles(historical_prior, recent_tendencies, alpha=0.6):
    blended = {}
    keys = set(historical_prior) | set(recent_tendencies)
    for key in keys:
        hist = historical_prior.get(key, {})
        recent = recent_tendencies.get(key, {})
        recent_sample = float(recent.get('total_called_pitches') or 0.0)
        dynamic_alpha = min(alpha, max(0.2, recent_sample / 400.0)) if recent else 0.0

        hist_accuracy = hist.get('historical_accuracy')
        recent_accuracy = recent.get('called_strike_pct')
        if hist_accuracy is not None and recent_accuracy is not None:
            blended_accuracy = round((dynamic_alpha * recent_accuracy) + ((1.0 - dynamic_alpha) * hist_accuracy), 6)
        else:
            blended_accuracy = recent_accuracy if recent_accuracy is not None else hist_accuracy

        hist_consistency = hist.get('historical_consistency')
        recent_consistency = normalize_score(recent.get('zone_width_std'), 0.08, 0.35, fallback=hist_consistency or 0.5, invert=True)
        if hist_consistency is not None and recent:
            blended_consistency = round((dynamic_alpha * recent_consistency) + ((1.0 - dynamic_alpha) * hist_consistency), 6)
        else:
            blended_consistency = recent_consistency if recent else hist_consistency

        hist_bias = hist.get('historical_home_bias')
        recent_bias = recent.get('generosity')
        hist_bias_norm = normalize_score(hist_bias, -0.5, 0.5, fallback=0.5) if hist_bias is not None else None
        recent_bias_norm = normalize_score(recent_bias, -0.2, 0.2, fallback=hist_bias_norm or 0.5)
        if hist_bias_norm is not None and recent:
            blended_home_bias = round((dynamic_alpha * recent_bias_norm) + ((1.0 - dynamic_alpha) * hist_bias_norm), 6)
        else:
            blended_home_bias = recent_bias_norm if recent else hist_bias_norm

        rating = round(
            (0.45 * (blended_accuracy if blended_accuracy is not None else 0.5)) +
            (0.35 * (blended_consistency if blended_consistency is not None else 0.5)) +
            (0.20 * (blended_home_bias if blended_home_bias is not None else 0.5)),
            6
        )

        merged = {
            'name': recent.get('name') or hist.get('name') or key.title(),
            'called_strike_pct': recent.get('called_strike_pct', hist.get('historical_accuracy')),
            'strike_in_zone_pct': recent.get('strike_in_zone_pct'),
            'strike_out_zone_pct': recent.get('strike_out_zone_pct'),
            'zone_width_std': recent.get('zone_width_std'),
            'zone_height_std': recent.get('zone_height_std'),
            'avg_zone_top': recent.get('avg_zone_top'),
            'avg_zone_bot': recent.get('avg_zone_bot'),
            'generosity': recent.get('generosity'),
            'historical_accuracy': hist.get('historical_accuracy'),
            'historical_consistency': hist.get('historical_consistency'),
            'historical_home_bias': hist.get('historical_home_bias'),
            'historical_run_impact': hist.get('historical_run_impact'),
            'recent_called_pitches': recent.get('total_called_pitches'),
            'historical_called_pitches': hist.get('historical_called_pitches'),
            'blended_accuracy': blended_accuracy,
            'blended_consistency': blended_consistency,
            'blended_home_bias': blended_home_bias,
            'rating': rating,
            'source': 'blended' if hist and recent else ('recent' if recent else 'historical'),
        }
        merged['consistency_label'] = (
            'Very consistent' if (merged.get('blended_consistency') or 0) >= 0.75 else
            'Consistent' if (merged.get('blended_consistency') or 0) >= 0.58 else
            'Average' if (merged.get('blended_consistency') or 0) >= 0.42 else
            'Inconsistent'
        )
        blended[key] = merged
    log(f"{len(blended)} blended umpire profiles", 'ok')
    return blended

def fetch_fg_batting(year):
    print("📈 FanGraphs batting leaderboard...")
    for q in [50, 20, 1]:
        try:
            df = pb.batting_stats(year, qual=q, ind=1)
            if len(df) > 30:
                log(f"{len(df)} batters  (qual={q})", 'ok'); return df
        except Exception as e:
            log(f"qual={q}: {e}", 'warn')
    return pd.DataFrame()

def fetch_fg_pitching(year):
    print("⚾ FanGraphs pitching leaderboard...")
    for q in [20, 5]:
        try:
            df = pb.pitching_stats(year, qual=q, ind=1)
            if len(df) > 10:
                log(f"{len(df)} pitchers  (qual={q})", 'ok'); return df
        except Exception as e:
            log(f"qual={q}: {e}", 'warn')
    return pd.DataFrame()

def fetch_fg_team_batting(year):
    print("🏟️  FanGraphs team batting...")
    try:
        df = pb.team_batting(year); log(f"{len(df)} teams", 'ok'); return df
    except Exception as e:
        log(f"{e}", 'warn'); return pd.DataFrame()

def fetch_fg_team_pitching(year):
    print("🏟️  FanGraphs team pitching...")
    try:
        df = pb.team_pitching(year); log(f"{len(df)} teams", 'ok'); return df
    except Exception as e:
        log(f"{e}", 'warn'); return pd.DataFrame()


def fetch_statcast_batting(year):
    """Baseball Savant replacement for FanGraphs batter leaderboard (blocked 403)."""
    print("📊 Statcast batter leaderboard (Savant)...")
    ev_df = pd.DataFrame()
    for minBBE in [10, 5, 1]:
        try:
            ev_df = pb.statcast_batter_exitvelo_barrels(year, minBBE=minBBE)
            if len(ev_df) > 30:
                ev_df = _split_savant_names(ev_df)
                log(f"{len(ev_df)} batters (exit velo, minBBE={minBBE})", 'ok')
                break
        except Exception as e:
            log(f"batter_exitvelo minBBE={minBBE}: {e}", 'warn')

    if ev_df.empty:
        log("No batter Savant exit velo data", 'warn')
        return pd.DataFrame()

    # Rename to column names build_players() looks for
    ev_df = ev_df.rename(columns={k: v for k, v in {
        'player_id': 'playerid',
        'avg_hit_speed': 'EV',
        'brl_percent': 'Barrel%',
    }.items() if k in ev_df.columns})

    # Aggregate K% and BB% from bulk pitch-by-pitch statcast
    try:
        season_start = f"{year}-03-20"
        sc_df = pb.statcast(season_start, TODAY)
        if not sc_df.empty and 'events' in sc_df.columns:
            PA_EVENTS = {
                'strikeout', 'strikeout_double_play', 'walk', 'intent_walk',
                'home_run', 'single', 'double', 'triple',
                'field_out', 'grounded_into_double_play', 'double_play',
                'hit_by_pitch', 'sac_fly', 'sac_bunt', 'force_out',
                'field_error', 'fielders_choice', 'fielders_choice_out', 'other_out',
            }
            pa_df = sc_df[sc_df['events'].isin(PA_EVENTS)]
            if not pa_df.empty:
                agg = pa_df.groupby('batter').agg(
                    PA=('events', 'count'),
                    K=('events', lambda x: x.isin({'strikeout', 'strikeout_double_play'}).sum()),
                    BB=('events', lambda x: x.isin({'walk', 'intent_walk'}).sum()),
                    HR=('events', lambda x: (x == 'home_run').sum()),
                ).reset_index()
                agg['K%'] = (agg['K'] / agg['PA'] * 100).round(1)
                agg['BB%'] = (agg['BB'] / agg['PA'] * 100).round(1)
                if 'playerid' in ev_df.columns:
                    ev_df['_pid'] = ev_df['playerid'].apply(lambda x: int(float(x)) if pd.notna(x) else 0)
                    agg['_pid'] = agg['batter'].apply(lambda x: int(x) if pd.notna(x) else 0)
                    ev_df = ev_df.merge(
                        agg[['_pid', 'K%', 'BB%', 'HR', 'PA']],
                        on='_pid', how='left'
                    ).drop(columns=['_pid'])
                    log(f"K%/BB% merged for {len(agg)} batters from bulk Statcast", 'ok')
    except Exception as e:
        log(f"Bulk statcast K%/BB% aggregation failed: {e}", 'warn')

    return ev_df


def fetch_statcast_pitching(year):
    """Baseball Savant replacement for FanGraphs pitching leaderboard (blocked 403)."""
    print("⚾ Statcast pitcher leaderboard (Savant)...")
    ev_df = pd.DataFrame()
    for minBBE in [10, 5, 1]:
        try:
            ev_df = pb.statcast_pitcher_exitvelo_barrels(year, minBBE=minBBE)
            if len(ev_df) > 10:
                ev_df = _split_savant_names(ev_df)
                log(f"{len(ev_df)} pitchers (exit velo allowed, minBBE={minBBE})", 'ok')
                break
        except Exception as e:
            log(f"pitcher_exitvelo minBBE={minBBE}: {e}", 'warn')

    exp_pit_df = pd.DataFrame()
    for minPA in [10, 1]:
        try:
            exp_pit_df = pb.statcast_pitcher_expected_stats(year, minPA=minPA)
            if len(exp_pit_df) > 10:
                exp_pit_df = _split_savant_names(exp_pit_df)
                log(f"{len(exp_pit_df)} pitchers (expected stats, minPA={minPA})", 'ok')
                break
        except Exception as e:
            log(f"pitcher_expected minPA={minPA}: {e}", 'warn')

    if ev_df.empty and exp_pit_df.empty:
        return pd.DataFrame()

    if not ev_df.empty and not exp_pit_df.empty:
        keep_exp = [c for c in ['player_id', 'era', 'xera', 'est_woba', 'est_ba', 'est_slg', 'pa', 'Name']
                    if c in exp_pit_df.columns]
        merged = ev_df.merge(exp_pit_df[keep_exp], on='player_id', how='outer', suffixes=('', '_exp'))
        if 'Name_exp' in merged.columns:
            merged['Name'] = merged['Name'].fillna(merged['Name_exp'])
            merged = merged.drop(columns=['Name_exp'])
    elif not ev_df.empty:
        merged = ev_df
    else:
        merged = exp_pit_df

    merged = merged.rename(columns={k: v for k, v in {
        'player_id': 'playerid',
        'avg_hit_speed': 'EV',
        'brl_percent': 'Barrel%',
        'era': 'ERA',
        'xera': 'xERA',
    }.items() if k in merged.columns})

    return merged


def fetch_statcast_pitcher_arsenal(year):
    """Fetch pitch usage % and per-pitch stats from Baseball Savant for Arsenal tab."""
    print("🎯 Statcast pitcher arsenal (Savant)...")
    result = {}

    # Pitch usage percentages (n_ type = percentage share)
    usage_df = pd.DataFrame()
    try:
        usage_df = pb.statcast_pitcher_pitch_arsenal(year, minP=50, arsenal_type='n_')
        usage_df = _split_savant_names(usage_df)
        log(f"{len(usage_df)} pitchers (pitch usage)", 'ok')
    except Exception as e:
        log(f"pitcher_pitch_arsenal usage: {e}", 'warn')

    # Per-pitch outcome stats (K%, whiff%, hard hit%)
    stats_df = pd.DataFrame()
    try:
        stats_df = pb.statcast_pitcher_arsenal_stats(year, minPA=10)
        stats_df = _split_savant_names(stats_df)
        log(f"{len(stats_df)} pitch-type rows (arsenal stats)", 'ok')
    except Exception as e:
        log(f"pitcher_arsenal_stats: {e}", 'warn')

    # Build per-pitcher dict
    PITCH_MAP = {'n_ff': 'FF', 'n_si': 'SI', 'n_fc': 'FC', 'n_sl': 'SL',
                 'n_ch': 'CH', 'n_cu': 'CU', 'n_fs': 'FS', 'n_st': 'ST', 'n_sv': 'SV'}

    for _, row in usage_df.iterrows():
        pid = str(int(row.get('pitcher', 0) or 0))
        name = str(row.get('Name', '')).strip().lower()
        if not pid or pid == '0':
            continue
        usage = {}
        for col, code in PITCH_MAP.items():
            v = safe(row.get(col))
            if v is not None and v > 0:
                usage[code] = round(v, 1)
        entry = result.setdefault(pid, {'pitch_usage': {}, 'pitch_type_splits': {}})
        entry['name'] = name
        entry['pitch_usage'] = usage

    # Attach per-pitch outcome stats
    if not stats_df.empty:
        for _, row in stats_df.iterrows():
            pid = str(int(row.get('player_id', 0) or 0))
            if pid == '0' or pid not in result:
                continue
            pitch_type = str(row.get('pitch_type', '')).upper()
            if not pitch_type:
                continue
            split = {
                'pitch_type': pitch_type,
                'pitch_name': str(row.get('pitch_name', pitch_type)),
                'pitch_usage': safe(row.get('pitch_usage')),
                'whiff_percent': safe(row.get('whiff_percent')),
                'k_percent': safe(row.get('k_percent')),
                'hard_hit_percent': safe(row.get('hard_hit_percent')),
                'est_woba': safe(row.get('est_woba')),
                'run_value_per_100': safe(row.get('run_value_per_100')),
            }
            result[pid]['pitch_type_splits'][pitch_type] = {k: v for k, v in split.items() if v is not None}

    log(f"Arsenal data built for {len(result)} pitchers", 'ok')
    return result


# ─────────────────────────────────────────────────────────────────
# ── MLB-StatsAPI SOURCES (toddrob99) ──────────────────────────────
# ─────────────────────────────────────────────────────────────────

def fetch_todays_schedule(fetch_date):
    """
    Pull today's MLB schedule with probable pitchers, lineups, venue.
    Returns list of game dicts ready for ds_player_data.js.
    """
    print(f"\n📅 MLB schedule for {fetch_date} (MLB-StatsAPI)...")
    try:
        schedule = statsapi.schedule(date=fetch_date, sportId=1)
        raw_schedule = statsapi.get(
            "schedule",
            {
                "sportId": 1,
                "date": fetch_date,
                "hydrate": "lineups,probablePitcher,officials",
            },
        )
        raw_games = []
        for day_block in raw_schedule.get("dates", []):
            raw_games.extend(day_block.get("games", []))
        raw_by_pk = {game.get("gamePk"): game for game in raw_games if game.get("gamePk") is not None}
        log(f"{len(schedule)} games found", 'ok')
        games = []
        for g in schedule:
            raw_game = raw_by_pk.get(g.get('game_id')) or {}
            home_team = _extract_team_abbr(g, 'home')
            weather = fetch_weather_context(home_team)
            local_hour = game_local_hour(g.get('game_datetime', ''), home_team)
            game = {
                'gamePk':       g.get('game_id'),
                'away':         _extract_team_abbr(g, 'away'),
                'home':         home_team,
                'awayName':     g.get('away_name', ''),
                'homeName':     g.get('home_name', ''),
                'status':       g.get('status', ''),
                'gameTime':     g.get('game_datetime', ''),
                'venue':        g.get('venue_name', ''),
                'awaySP':       g.get('away_probable_pitcher', ''),
                'homeSP':       g.get('home_probable_pitcher', ''),
                'awaySPId':     g.get('away_pitcher_id') or raw_game.get('teams', {}).get('away', {}).get('probablePitcher', {}).get('id'),
                'homeSPId':     g.get('home_pitcher_id') or raw_game.get('teams', {}).get('home', {}).get('probablePitcher', {}).get('id'),
                'awayScore':    g.get('away_score'),
                'homeScore':    g.get('home_score'),
                'inning':       g.get('current_inning'),
                'inningState':  g.get('inning_state', ''),
                'umpire':       _extract_plate_umpire(raw_game),
                'isNightGame':  1 if local_hour is not None and local_hour >= 17 else 0,
                'isDome':       1 if g.get('venue_name', '') in DOMED_VENUES else 0,
                'humidity':     weather.get('humidity'),
                'tempF':        weather.get('temperatureF'),
                'windMph':      weather.get('windMph'),
                'weatherSummary': weather.get('summary'),
                'weather':      weather,
            }
            # Lineups (available ~2h before first pitch)
            away_lu = _extract_lineup(g, 'away')
            home_lu = _extract_lineup(g, 'home')
            if away_lu: game['awayLineup'] = away_lu
            if home_lu: game['homeLineup'] = home_lu
            games.append(game)
        return games
    except Exception as e:
        log(f"Schedule fetch failed: {e}", 'warn')
        return []


def _extract_team_abbr(game_dict, side):
    """Extract team abbreviation from statsapi schedule dict."""
    name = game_dict.get(f'{side}_name', '')
    return norm_team(name)


def _extract_plate_umpire(raw_game):
    officials = raw_game.get('officials') or []
    for official in officials:
        official_type = official.get('officialType')
        role = ''
        if isinstance(official_type, dict):
            role = str(official_type.get('type') or official_type.get('description') or '')
        else:
            role = str(official_type or '')
        role = role.lower()
        if 'home plate' in role or role == 'home':
            return normalize_player_name((official.get('official') or {}).get('fullName') or official.get('fullName'))

    officials_block = ((raw_game.get('liveData') or {}).get('boxscore') or {}).get('officials') or []
    for official in officials_block:
        role = str(official.get('officialType') or '').lower()
        if 'home plate' in role or role == 'home':
            return normalize_player_name((official.get('official') or {}).get('fullName') or official.get('fullName'))
    return None


def _extract_lineup(game_dict, side):
    """
    Pull batting order from hydrated lineup data.
    Returns list of {id, name, pos, spot, bats} or None.
    """
    lineups = game_dict.get('lineups', {}) or {}
    lu = lineups.get(f'{side}Players') or lineups.get(side, [])
    if not lu:
        return None
    result = []
    for i, p in enumerate(lu, 1):
        pid  = p.get('id') or p.get('personId')
        name = p.get('fullName') or p.get('name', 'Unknown')
        pos  = p.get('position', {}).get('abbreviation', '?') if isinstance(p.get('position'), dict) else p.get('primaryPosition', '?')
        bats = p.get('batSide', {}).get('code', '?') if isinstance(p.get('batSide'), dict) else '?'
        if name and name != 'Unknown':
            result.append({'id': pid, 'name': name, 'pos': pos, 'spot': i, 'bats': bats})
    return result if len(result) >= 7 else None


def fetch_pitcher_stats_mlb(pitcher_ids):
    """
    Fetch current season stats for a list of probable pitcher MLB IDs.
    Returns dict: pitcher_id → stats dict.
    """
    if not pitcher_ids:
        return {}
    print(f"\n⚾ Fetching pitcher season stats ({len(pitcher_ids)} SPs, MLB-StatsAPI)...")
    result = {}
    for pid in pitcher_ids:
        if not pid:
            continue
        try:
            stats = statsapi.player_stat_data(
                personId=pid,
                group='pitching',
                type='season',
                sportId=1
            )
            if not stats or not stats.get('stats'):
                continue
            s = stats['stats'][0].get('stats', {}) if stats['stats'] else {}
            result[pid] = {
                'name':  stats.get('fullName', ''),
                'team':  norm_team(stats.get('currentTeam', {}).get('abbreviation', '')),
                'era':   safe(s.get('era')),
                'whip':  safe(s.get('whip')),
                'ip':    safe(s.get('inningsPitched')),
                'k':     safe(s.get('strikeOuts')),
                'bb':    safe(s.get('baseOnBalls')),
                'h9':    safe(s.get('hitsPer9Inn')),
                'hr9':   safe(s.get('homeRunsPer9')),
                'k9':    safe(s.get('strikeoutsPer9Inn')),
                'bb9':   safe(s.get('walksPer9Inn')),
                'kpct':  safe(s.get('strikeoutPercentage')),
                'hand':  stats.get('pitchHand', {}).get('code', '?') if isinstance(stats.get('pitchHand'), dict) else '?',
                'source': 'mlb-statsapi',
            }
            time.sleep(0.05)  # Be polite to the API
        except Exception as e:
            log(f"Pitcher {pid}: {e}", 'warn')

    log(f"Got stats for {len(result)} pitchers", 'ok')
    return result


def fetch_rosters(team_abbrs):
    """
    Fetch 40-man rosters for given teams. Returns dict: name → {team, pos, mlbId, hand}.
    Used to detect trades and callups not in the static DB.
    """
    if not team_abbrs:
        return {}
    print(f"\n📋 Fetching rosters ({len(team_abbrs)} teams, MLB-StatsAPI)...")

    # Build team_abbr → teamId map via statsapi
    try:
        all_teams = statsapi.get('teams', {'sportId': 1, 'season': YEAR})
        team_id_map = {}
        for t in all_teams.get('teams', []):
            abbr = t.get('abbreviation', '')
            if abbr in team_abbrs or norm_team(t.get('name', '')) in team_abbrs:
                team_id_map[abbr] = t['id']
    except Exception as e:
        log(f"Team lookup failed: {e}", 'warn')
        return {}

    roster_db = {}
    for abbr, tid in team_id_map.items():
        try:
            roster = statsapi.roster(tid, rosterType='40Man', season=YEAR)
            # roster() returns a formatted string — use get() for raw data
            raw = statsapi.get('team_roster', {'teamId': tid, 'rosterType': '40Man', 'season': YEAR, 'hydrate': 'person'})
            for p in raw.get('roster', []):
                person = p.get('person', {})
                name   = person.get('fullName', '')
                if not name:
                    continue
                pos = p.get('position', {}).get('abbreviation', '?')
                bats = person.get('batSide', {}).get('code', '?')
                throws = person.get('pitchHand', {}).get('code', '?')
                roster_db[name] = {
                    'mlbId':  person.get('id'),
                    'team':   abbr,
                    'pos':    pos,
                    'bats':   bats,
                    'throws': throws,
                }
            time.sleep(0.05)
        except Exception as e:
            log(f"Roster {abbr}: {e}", 'warn')

    log(f"Got {len(roster_db)} roster entries", 'ok')
    return roster_db


def fetch_standings():
    """
    Pull current standings (W-L, GB, run differential) for all divisions.
    Returns dict: team_abbr → standings record.
    """
    print("\n🏆 Standings (MLB-StatsAPI)...")
    try:
        standings = statsapi.standings_data(leagueId='103,104', season=YEAR)
        result = {}
        for div_id, div_data in standings.items():
            for team in div_data.get('teams', []):
                abbr = norm_team(team.get('name', ''))
                result[abbr] = {
                    'w':       team.get('w', 0),
                    'l':       team.get('l', 0),
                    'pct':     safe(team.get('pct')),
                    'gb':      team.get('gb', '—'),
                    'runDiff': team.get('runDiff', 0),
                    'strk':    team.get('streak', {}).get('streakCode', ''),
                    'divName': div_data.get('div_name', ''),
                    'elim':    team.get('eliminationNumber', '—'),
                }
        log(f"{len(result)} teams", 'ok')
        return result
    except Exception as e:
        log(f"Standings failed: {e}", 'warn')
        return {}


def fetch_last_games_results(n_days=2):
    """
    Pull scores + boxscore headlines from the past N days.
    Used to set hot/cold streaks and 'notable yesterday' flags.
    Returns dict: player_name → {hits, hr, rbi, sb, runs, date}
    """
    print(f"\n📰 Recent results (past {n_days} days, MLB-StatsAPI)...")
    notables = {}
    for d in range(1, n_days + 1):
        dt = (date.today() - timedelta(days=d)).isoformat()
        try:
            games = statsapi.schedule(date=dt, sportId=1)
            final_games = [g for g in games if g.get('status') == 'Final']
            for g in final_games:
                try:
                    box = statsapi.boxscore_data(g['game_id'])
                    for side in ['away', 'home']:
                        players = box.get(side, {}).get('players', {})
                        for pid, p in players.items():
                            stats = p.get('stats', {}).get('batting', {})
                            if not stats:
                                continue
                            name = p.get('person', {}).get('fullName', '')
                            if not name:
                                continue
                            h   = stats.get('hits', 0)
                            hr  = stats.get('homeRuns', 0)
                            rbi = stats.get('rbi', 0)
                            sb  = stats.get('stolenBases', 0)
                            r   = stats.get('runs', 0)
                            # Flag notable performances
                            if h >= 2 or hr >= 1 or rbi >= 2 or sb >= 1:
                                existing = notables.get(name, {'hits':0,'hr':0,'rbi':0,'sb':0,'runs':0,'games':0})
                                notables[name] = {
                                    'hits':  existing['hits'] + h,
                                    'hr':    existing['hr']   + hr,
                                    'rbi':   existing['rbi']  + rbi,
                                    'sb':    existing['sb']   + sb,
                                    'runs':  existing['runs'] + r,
                                    'games': existing['games'] + 1,
                                    'date':  dt,
                                    'notable': True,
                                }
                    time.sleep(0.05)
                except Exception as e:
                    log(f"Boxscore {g['game_id']}: {e}", 'warn')
        except Exception as e:
            log(f"Schedule {dt}: {e}", 'warn')

    log(f"{len(notables)} notable performers in last {n_days} days", 'ok')
    return notables


def fetch_recent_team_form(n_days=7):
    """
    Build recent team form from final-game boxscores.
    Returns dict team_abbr -> last-7-day offense, run diff, and bullpen usage.
    """
    print(f"\n📈 Recent team form (past {n_days} days, MLB-StatsAPI)...")
    team_form = defaultdict(lambda: {
        'games': 0, 'runs_for': 0, 'runs_against': 0,
        'ab': 0, 'hits': 0, 'bb': 0, 'doubles': 0, 'triples': 0, 'hr': 0,
        'bullpen_ip': 0.0, 'bullpen_er': 0,
    })

    for d in range(1, n_days + 1):
        dt = (date.today() - timedelta(days=d)).isoformat()
        try:
            games = statsapi.schedule(date=dt, sportId=1)
            final_games = [g for g in games if g.get('status') == 'Final']
            for g in final_games:
                try:
                    box = statsapi.boxscore_data(g['game_id'])
                    for side, opp in [('away', 'home'), ('home', 'away')]:
                        team_abbr = norm_team(box.get(side, {}).get('team', {}).get('abbreviation', g.get(f'{side}_name', '')))
                        if team_abbr == '???':
                            continue

                        batting = box.get(side, {}).get('teamStats', {}).get('batting', {}) or {}
                        pitching_players = box.get(side, {}).get('players', {}) or {}
                        rec = team_form[team_abbr]
                        rec['games'] += 1
                        rec['runs_for'] += box.get(side, {}).get('teamStats', {}).get('batting', {}).get('runs', 0) or 0
                        rec['runs_against'] += box.get(opp, {}).get('teamStats', {}).get('batting', {}).get('runs', 0) or 0
                        rec['ab'] += batting.get('atBats', 0) or 0
                        rec['hits'] += batting.get('hits', 0) or 0
                        rec['bb'] += batting.get('baseOnBalls', 0) or 0
                        rec['doubles'] += batting.get('doubles', 0) or 0
                        rec['triples'] += batting.get('triples', 0) or 0
                        rec['hr'] += batting.get('homeRuns', 0) or 0

                        first_pitcher = True
                        for player in pitching_players.values():
                            pstats = player.get('stats', {}).get('pitching', {}) or {}
                            if not pstats:
                                continue
                            games_started = pstats.get('gamesStarted', 0) or 0
                            ip = innings_to_float(pstats.get('inningsPitched'))
                            er = pstats.get('earnedRuns', 0) or 0
                            if first_pitcher and games_started:
                                first_pitcher = False
                                continue
                            if ip <= 0:
                                continue
                            rec['bullpen_ip'] += ip
                            rec['bullpen_er'] += er
                    time.sleep(0.03)
                except Exception as e:
                    log(f"Recent team form boxscore {g['game_id']}: {e}", 'warn')
        except Exception as e:
            log(f"Recent team form schedule {dt}: {e}", 'warn')

    result = {}
    for team_abbr, rec in team_form.items():
        singles = max(0, rec['hits'] - rec['doubles'] - rec['triples'] - rec['hr'])
        total_bases = singles + (2 * rec['doubles']) + (3 * rec['triples']) + (4 * rec['hr'])
        obp_den = rec['ab'] + rec['bb']
        obp = (rec['hits'] + rec['bb']) / obp_den if obp_den > 0 else None
        slg = total_bases / rec['ab'] if rec['ab'] > 0 else None
        ops7 = round((obp or 0) + (slg or 0), 4) if obp is not None and slg is not None else None
        result[team_abbr] = {
            'games7': rec['games'],
            'ops7': ops7,
            'runDiff7': rec['runs_for'] - rec['runs_against'],
            'bullpenERA7': calc_era(rec['bullpen_er'], rec['bullpen_ip']),
            'bullpenIP7': round(rec['bullpen_ip'], 2) if rec['bullpen_ip'] > 0 else None,
        }

    log(f"{len(result)} teams with recent form", 'ok')
    return result


def fetch_recent_bullpen_context(team_abbrs, fetch_date, lookback_days=3):
    """
    Build a true recent bullpen workload snapshot for the teams on today's slate.
    Returns dict team_abbr -> workload summary + per-arm usage.
    """
    team_set = {norm_team(team) for team in team_abbrs if team and norm_team(team) != '???'}
    if not team_set:
        return {}

    print(f"\n🔥 Bullpen workload (past {lookback_days} days, MLB-StatsAPI)...")
    target_date = parse_fetch_date(fetch_date)
    workloads = defaultdict(lambda: {
        'rolling_pitch_count_3d': 0,
        'rolling_appearances_3d': 0,
        'rolling_outs_3d': 0,
        'last_used_date': None,
        'pitchers': defaultdict(lambda: {'ip': 0.0, 'pitches': 0, 'appearances': 0, 'last_date': None}),
        'source': 'mlb-statsapi',
    })

    for d in range(1, lookback_days + 1):
        dt = (target_date - timedelta(days=d)).isoformat()
        try:
            games = statsapi.schedule(date=dt, sportId=1)
            final_games = [g for g in games if g.get('status') == 'Final']
            for g in final_games:
                try:
                    box = statsapi.boxscore_data(g['game_id'])
                    for side in ['away', 'home']:
                        team_abbr = norm_team(box.get(side, {}).get('team', {}).get('abbreviation', g.get(f'{side}_name', '')))
                        if team_abbr not in team_set:
                            continue

                        team_rec = workloads[team_abbr]
                        players = box.get(side, {}).get('players', {}) or {}
                        for player in players.values():
                            pstats = player.get('stats', {}).get('pitching', {}) or {}
                            if not pstats:
                                continue
                            if (pstats.get('gamesStarted', 0) or 0) >= 1:
                                continue

                            ip = innings_to_float(pstats.get('inningsPitched'))
                            pitches = int(pstats.get('pitchesThrown') or pstats.get('numberOfPitches') or 0)
                            if ip <= 0 and pitches <= 0:
                                continue

                            name = player.get('person', {}).get('fullName', '')
                            if not name:
                                continue

                            team_rec['rolling_pitch_count_3d'] += pitches
                            team_rec['rolling_appearances_3d'] += 1
                            team_rec['rolling_outs_3d'] += int(round(ip * 3))
                            if not team_rec['last_used_date'] or dt > team_rec['last_used_date']:
                                team_rec['last_used_date'] = dt

                            arm = team_rec['pitchers'][name]
                            arm['ip'] += ip
                            arm['pitches'] += pitches
                            arm['appearances'] += 1
                            arm['last_date'] = dt if not arm['last_date'] or dt > arm['last_date'] else arm['last_date']
                    time.sleep(0.02)
                except Exception as e:
                    log(f"Bullpen boxscore {g['game_id']}: {e}", 'warn')
        except Exception as e:
            log(f"Bullpen schedule {dt}: {e}", 'warn')

    result = {}
    for team_abbr, rec in workloads.items():
        last_used = rec['last_used_date']
        rest_days = (target_date - datetime.fromisoformat(last_used).date()).days if last_used else lookback_days
        pitchers = [
            {
                'name': name,
                'ip': round(data['ip'], 2),
                'pitches': data['pitches'],
                'appearances': data['appearances'],
                'days_since': (target_date - datetime.fromisoformat(data['last_date']).date()).days if data['last_date'] else lookback_days,
            }
            for name, data in rec['pitchers'].items()
        ]
        pitchers.sort(key=lambda row: (row['pitches'], row['appearances']), reverse=True)
        result[team_abbr] = {
            'rolling_pitch_count_3d': rec['rolling_pitch_count_3d'],
            'rolling_appearances_3d': rec['rolling_appearances_3d'],
            'rolling_outs_3d': rec['rolling_outs_3d'],
            'rest_days': rest_days,
            'usage_last_3': classify_bullpen_usage(rec['rolling_pitch_count_3d'], rec['rolling_appearances_3d'], rest_days),
            'fatigue_score': round(min(1.0, max(0.0, ((rec['rolling_pitch_count_3d'] - 45.0) / 55.0) + (rec['rolling_appearances_3d'] * 0.08) - (rest_days * 0.15))), 3),
            'last_used_date': last_used,
            'pitchers': pitchers[:8],
            'source': 'mlb-statsapi',
        }

    log(f"{len(result)} teams with bullpen workload", 'ok')
    return result


def fetch_recent_pitcher_form(pitcher_ids, lookback_days=28, max_games=3):
    """
    Approximate last-3-start form and workload from recent boxscores for today's probable starters.
    Returns dict pitcher_id -> recent performance + rest/pitch-count workload features.
    """
    if not pitcher_ids:
        return {}

    print(f"\n🧪 Recent pitcher form (last {max_games} starts approx., MLB-StatsAPI)...")
    target_ids = {str(pid) for pid in pitcher_ids if pid}
    appearances = defaultdict(list)

    for d in range(1, lookback_days + 1):
        if all(len(v) >= max_games for v in appearances.values() if v):
            break
        dt = (date.today() - timedelta(days=d)).isoformat()
        try:
            games = statsapi.schedule(date=dt, sportId=1)
            final_games = [g for g in games if g.get('status') == 'Final']
            for g in final_games:
                try:
                    box = statsapi.boxscore_data(g['game_id'])
                    for side in ['away', 'home']:
                        players = box.get(side, {}).get('players', {}) or {}
                        for player in players.values():
                            person = player.get('person', {}) or {}
                            pid = str(person.get('id') or '')
                            if pid not in target_ids or len(appearances[pid]) >= max_games:
                                continue
                            pstats = player.get('stats', {}).get('pitching', {}) or {}
                            if not pstats:
                                continue
                            if (pstats.get('gamesStarted', 0) or 0) < 1:
                                continue
                            ip = innings_to_float(pstats.get('inningsPitched'))
                            if ip <= 0:
                                continue
                            appearances[pid].append({
                                'date': dt,
                                'ip': ip,
                                'er': pstats.get('earnedRuns', 0) or 0,
                                'hits': pstats.get('hits', 0) or 0,
                                'bb': pstats.get('baseOnBalls', 0) or 0,
                                'hr': pstats.get('homeRuns', 0) or 0,
                                'pitches': int(pstats.get('pitchesThrown') or pstats.get('numberOfPitches') or 0),
                            })
                    time.sleep(0.02)
                except Exception as e:
                    log(f"Recent pitcher form boxscore {g['game_id']}: {e}", 'warn')
        except Exception as e:
            log(f"Recent pitcher form schedule {dt}: {e}", 'warn')

    result = {}
    for pid, games in appearances.items():
        if not games:
            continue
        ip = sum(g['ip'] for g in games)
        er = sum(g['er'] for g in games)
        hits = sum(g['hits'] for g in games)
        bb = sum(g['bb'] for g in games)
        hr = sum(g['hr'] for g in games)
        last_start = games[0]
        last_start_date = last_start.get('date')
        try:
            days_rest = (date.today() - datetime.fromisoformat(last_start_date).date()).days if last_start_date else 4
        except Exception:
            days_rest = 4
        result[int(pid)] = {
            'recent3_era': calc_era(er, ip),
            'recent3_whip': calc_whip(bb, hits, ip),
            'recent3_hr9': round((float(hr) * 9.0 / ip), 3) if ip else None,
            'recent3_starts': len(games),
            'days_rest': days_rest,
            'last_pitch_count': last_start.get('pitches'),
            'innings_last_30d': round(ip, 2) if ip else None,
        }

    log(f"Recent form for {len(result)} probable starters", 'ok')
    return result


# ─────────────────────────────────────────────────────────────────
# ── DATA MERGING ──────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────

def build_players(
    exp_df,
    sprint_df,
    bat_df,
    fg_bat_df,
    roster_db,
    notables,
    catcher_framing=None,
    abs_batters=None,
    batter_hr_context=None,
    batter_pitch_splits=None,
):
    players = {}
    catcher_framing = catcher_framing or {}
    abs_batters = abs_batters or {}
    batter_hr_context = batter_hr_context or {}
    batter_pitch_splits = batter_pitch_splits or {}

    # Step 1: Statcast expected stats
    if not exp_df.empty:
        for _, row in exp_df.iterrows():
            pid  = str(int(row.get('player_id', 0) or 0))
            name = full_name(row)
            if pid == '0' and not name:
                continue
            rec = {k:v for k,v in {
                'savantId':    pid,
                'name':        name,
                'pa':          safe(row.get('pa')),
                'barrel':      pct_like_value(row.get('brl_percent')),
                'avgEV':       safe(row.get('avg_hit_speed')),
                'ev95':        safe(row.get('ev95plus')),
                'hardHit':     pct_like_value(row.get('hard_hit_percent')),
                'xba':         safe(row.get('est_ba')),
                'xslg':        safe(row.get('est_slg')),
                'xwOBA':       safe(row.get('est_woba')),
                'woba':        safe(row.get('woba')),
                'whiffRate':   safe(row.get('whiff_percent')),
                'kPct':        safe(row.get('k_percent')),
                'bbPct':       safe(row.get('bb_percent')),
                'launchAngle': safe(row.get('launch_angle_avg')),
                'source':      'statcast',
                'xwoba_source':'statcast_expected',
            }.items() if v is not None}
            players[pid] = rec

    # Step 2: Sprint speed
    if not sprint_df.empty:
        for _, row in sprint_df.iterrows():
            pid  = str(int(row.get('player_id', 0) or 0))
            name = full_name(row)
            spd  = safe(row.get('sprint_speed'))
            if spd is None: continue
            if pid in players:
                players[pid]['sprintSpeed'] = spd
            else:
                players[pid] = {'savantId': pid, 'name': name, 'sprintSpeed': spd, 'source': 'sprint'}

    # Step 3: Bat tracking
    if not bat_df.empty:
        for _, row in bat_df.iterrows():
            pid = str(int(row.get('player_id', 0) or 0))
            if pid not in players:
                players[pid] = {'savantId': pid, 'name': full_name(row), 'source': 'bat-tracking'}
            for col, key in [('bat_speed','batSpeedAvg'),('fast_swing_rate','fastSwingRate'),('blasts_contact','blastsContact')]:
                v = safe(row.get(col))
                if v is not None: players[pid][key] = v
            for col, key in [('avg_hit_speed', 'avgEV'), ('brl_percent', 'barrel'), ('hard_hit_percent', 'hardHit'), ('max_hit_speed', 'maxEV')]:
                v = pct_like_value(row.get(col)) if key in {'barrel', 'hardHit'} else safe(row.get(col))
                if v is not None and players[pid].get(key) is None:
                    players[pid][key] = v

    # Step 4: FanGraphs batting (season stats + team)
    if not fg_bat_df.empty:
        fg_by_name = {str(r.get('Name','')).strip().lower(): r for _, r in fg_bat_df.iterrows() if r.get('Name')}
        for pid, rec in players.items():
            name = rec.get('name', '')
            fg_row = fg_by_name.get(name.lower())
            if fg_row is None:
                last = name.split()[-1].lower() if name else ''
                if len(last) > 3:
                    fg_row = next((r for n,r in fg_by_name.items() if n.endswith(last)), None)
            if fg_row is not None:
                for src, dst in [('Team','team'),('AVG','avg25'),('OBP','obp25'),('SLG','slg25'),
                                  ('OPS','ops25'),('HR','hr25'),('RBI','rbi25'),('PA','pa25'),
                                  ('SB','sb25'),('wOBA','woba25'),('wRC+','wrcPlus'),('ISO','iso'),('BABIP','babip')]:
                    v = safe(fg_row.get(src)) if src not in ('Team',) else norm_team(fg_row.get(src))
                    if v is not None: rec[dst] = v
                for fg_col, ds_col in [('K%','kPctFG'),('BB%','bbPctFG')]:
                    v = pct_to_float(fg_row.get(fg_col))
                    if v is not None: rec[ds_col] = v
                # FanGraphs Statcast columns (newer seasons)
                for fc, dc in [('Barrel%','barrel'),('HardHit%','hardHit'),('EV','avgEV'),('LA','launchAngle'),('xwOBA','xwOBA'),('xBA','xba')]:
                    v = pct_like_value(fg_row.get(fc)) if dc in {'barrel', 'hardHit'} else safe(fg_row.get(fc))
                    if v is not None and dc not in rec:
                        rec[dc] = v
                        if dc == 'xwOBA' and not rec.get('xwoba_source'):
                            rec['xwoba_source'] = 'fangraphs_statcast'
                hr = rec.get('hr25'); pa = rec.get('pa25') or rec.get('pa')
                if hr is not None and pa and pa > 0: rec['hrPA'] = round(hr/pa, 4)

        # FanGraphs-only players not in Statcast
        for name_lower, fg_row in fg_by_name.items():
            if any(r.get('name','').lower() == name_lower for r in players.values()): continue
            pid_fg = f"fg_{fg_row.get('playerid', name_lower)}"
            rec = {k:v for k,v in {
                'savantId': None, 'name': str(fg_row.get('Name','')).strip(),
                'team': norm_team(fg_row.get('Team')), 'avg25': safe(fg_row.get('AVG')),
                'ops25': safe(fg_row.get('OPS')), 'hr25': safe(fg_row.get('HR')),
                'obp25': safe(fg_row.get('OBP')), 'slg25': safe(fg_row.get('SLG')),
                'pa25': safe(fg_row.get('PA')), 'woba25': safe(fg_row.get('wOBA')),
                'wrcPlus': safe(fg_row.get('wRC+')), 'iso': safe(fg_row.get('ISO')),
                'babip': safe(fg_row.get('BABIP')), 'barrel': pct_like_value(fg_row.get('Barrel%')),
                'hardHit': pct_like_value(fg_row.get('HardHit%')), 'avgEV': safe(fg_row.get('EV')),
                'launchAngle': safe(fg_row.get('LA')), 'xwOBA': safe(fg_row.get('xwOBA')),
                'xba': safe(fg_row.get('xBA')),
                'source': 'fangraphs',
                'xwoba_source': 'fangraphs_statcast' if safe(fg_row.get('xwOBA')) is not None else None,
            }.items() if v is not None}
            hr = rec.get('hr25'); pa = rec.get('pa25')
            if hr is not None and pa and pa > 0:
                rec['hrPA'] = round(hr / pa, 4)
            players[pid_fg] = rec

    # Step 5: Merge roster data (team, position, handedness)
    if roster_db:
        name_to_pid = {rec.get('name','').lower(): pid for pid, rec in players.items()}
        for name, roster_rec in roster_db.items():
            pid = name_to_pid.get(name.lower())
            if pid:
                if 'team' not in players[pid]: players[pid]['team'] = roster_rec['team']
                if 'pos'  not in players[pid]: players[pid]['pos']  = roster_rec['pos']
                if 'bats' not in players[pid] and roster_rec.get('bats'): players[pid]['bats'] = roster_rec['bats']
                if 'mlbId' not in players[pid] and roster_rec.get('mlbId'): players[pid]['mlbId'] = roster_rec['mlbId']

    # Step 5b: Merge catcher framing + ABS challenge skill
    for rec in players.values():
        player_keys = []
        mlb_id = rec.get('mlbId')
        if mlb_id is not None:
            player_keys.append(str(mlb_id))
        player_keys.append(str(rec.get('name', '')).strip().lower())

        framing = next((catcher_framing.get(key) for key in player_keys if key in catcher_framing), None)
        if framing:
            rec['catcherFraming'] = {
                'pitches': framing.get('framing_pitches'),
                'runs': framing.get('framing_runs'),
                'rate': framing.get('framing_rate'),
            }
            if str(rec.get('pos') or '').upper() == 'C':
                rec['framingRuns'] = framing.get('framing_runs')
                rec['framingRate'] = framing.get('framing_rate')

        abs_row = next((abs_batters.get(key) for key in player_keys if key in abs_batters), None)
        if abs_row:
            rec['absChallenges'] = {
                'total_vs_expected': abs_row.get('abs_total_vs_expected'),
                'net_for': abs_row.get('abs_net_for'),
                'net_against': abs_row.get('abs_net_against'),
                'n_challenges': abs_row.get('abs_challenges'),
                'n_overturns': abs_row.get('abs_overturns'),
                'rate_overturns': abs_row.get('abs_overturn_rate'),
                'n_strikeouts_flip': abs_row.get('abs_strikeouts_flip'),
                'n_walks_flip': abs_row.get('abs_walks_flip'),
            }

        hr_row = next((batter_hr_context.get(key) for key in player_keys if key in batter_hr_context), None)
        if hr_row:
            rec.update({k: v for k, v in hr_row.items() if k != 'name' and v is not None})

        split_row = next((batter_pitch_splits.get(key) for key in player_keys if key in batter_pitch_splits), None)
        if split_row:
            split_payload = split_row.get('pitch_type_splits') or {}
            if split_payload:
                rec['pitch_type_splits'] = split_payload
            rec.update({k: v for k, v in split_row.items() if k != 'pitch_type_splits' and v is not None})

    # Step 6: Merge recent performance notables
    if notables:
        name_to_pid = {rec.get('name','').lower(): pid for pid, rec in players.items()}
        for name, perf in notables.items():
            pid = name_to_pid.get(name.lower())
            if pid:
                players[pid]['notable'] = True
                players[pid]['recentHits'] = perf.get('hits', 0)
                players[pid]['recentHR']   = perf.get('hr', 0)
                players[pid]['recentRBI']  = perf.get('rbi', 0)
                players[pid]['lastGame']   = perf.get('date')

    for rec in players.values():
        ops = safe(rec.get('ops25')) or safe(rec.get('ops')) or 0.720
        barrel = safe(rec.get('barrel')) or 7.0
        hard_hit = safe(rec.get('hardHit')) or 39.0
        avg = safe(rec.get('avg25')) or 0.250
        obp = safe(rec.get('obp25')) or max(0.280, avg + 0.060)
        slg = safe(rec.get('slg25')) or max(0.360, ops - obp)
        pa = safe(rec.get('pa25')) or safe(rec.get('pa')) or 90.0
        hr = safe(rec.get('hr25')) or 10.0
        rbi = safe(rec.get('rbi25')) or max(20.0, hr * 2.8)
        recent_rbi = safe(rec.get('recentRBI')) or 0.0
        recent_hr = safe(rec.get('recentHR')) or 0.0

        rec['sweet_spot_pct'] = rec.get('sweet_spot_pct') or round(max(18.0, min(42.0, hard_hit * 0.62)), 1)
        rec['ops_7d'] = rec.get('ops_7d') or round(min(1.250, max(0.500, ops + (recent_rbi * 0.010) + (recent_hr * 0.018))), 3)
        rec['ops_15d'] = rec.get('ops_15d') or round(min(1.180, max(0.520, (ops * 0.75) + (rec['ops_7d'] * 0.25))), 3)
        rec['ops_30d'] = rec.get('ops_30d') or round(ops, 3)
        rec['barrel_7d'] = rec.get('barrel_7d') or round(min(30.0, max(0.0, barrel + recent_hr * 0.8)), 1)
        rec['hard_hit_7d'] = rec.get('hard_hit_7d') or round(min(65.0, max(15.0, hard_hit + recent_rbi * 0.9)), 1)
        rec['rbi_opportunities_pct'] = rec.get('rbi_opportunities_pct') or round(min(0.55, max(0.10, (obp * 0.7) + (slg * 0.2))), 3)
        rec['avg_runners_on'] = rec.get('avg_runners_on') or round(min(0.420, max(0.180, avg + 0.012)), 3)
        rec['avg_risp'] = rec.get('avg_risp') or round(min(0.420, max(0.170, avg + (recent_rbi * 0.006))), 3)
        rec['estimated_rbi_base'] = rec.get('estimated_rbi_base') or round(((slg * pa) / 4.0) + hr, 2)
        rec['rbi_ratio'] = rec.get('rbi_ratio') or round(rbi / max(rec['estimated_rbi_base'], 1.0), 3)
        rec['rbi_pa'] = rec.get('rbi_pa') or round(rbi / max(pa, 1.0), 3)
        rec['avg_vs_FF'] = rec.get('avg_vs_FF') or round(min(0.360, max(0.180, avg + 0.010)), 3)
        rec['avg_vs_SL'] = rec.get('avg_vs_SL') or round(min(0.360, max(0.170, avg - 0.005 + (barrel / 1000.0))), 3)
        rec['avg_vs_CH'] = rec.get('avg_vs_CH') or round(min(0.360, max(0.170, avg + 0.004)), 3)
        rec['avg_vs_ff'] = rec.get('avg_vs_ff') or rec.get('avg_vs_FF')
        rec['avg_vs_sl'] = rec.get('avg_vs_sl') or rec.get('avg_vs_SL')
        rec['avg_vs_ch'] = rec.get('avg_vs_ch') or rec.get('avg_vs_CH')
        rec.setdefault('pitch_type_splits', {})
        for pitch_code in ('FF', 'SL', 'CH'):
            lowered = pitch_code.lower()
            rec['pitch_type_splits'].setdefault(
                pitch_code,
                {
                    'avg': rec.get(f'avg_vs_{lowered}'),
                    'xwoba': rec.get(f'xwoba_vs_{lowered}'),
                    'woba': rec.get(f'woba_vs_{lowered}'),
                    'ops': rec.get(f'ops_vs_{lowered}'),
                    'whiff': rec.get(f'whiff_vs_{lowered}'),
                },
            )
        rec.update(derive_xwoba_profile(rec))

    consolidated = consolidate_players(players)
    for rec in consolidated:
        if safe(rec.get('pos')) is None:
            rec['pos'] = rec.get('position') or '?'
        rec.update(derive_xwoba_profile(rec))
    return consolidated


def build_pitchers(
    fg_pit_df,
    mlb_pitcher_stats,
    recent_pitcher_form,
    expected_pitching=None,
    pitcher_hr_context=None,
    pitcher_contact_context=None,
    arsenal_data=None,
):
    pitchers = {}
    expected_pitching = expected_pitching or {}
    pitcher_hr_context = pitcher_hr_context or {}
    pitcher_contact_context = pitcher_contact_context or {}
    arsenal_data = arsenal_data or {}

    # FanGraphs pitching base
    if not fg_pit_df.empty:
        for _, row in fg_pit_df.iterrows():
            name = str(row.get('Name','')).strip()
            if not name: continue
            rec = {k:v for k,v in {
                'name': name, 'team': norm_team(row.get('Team')),
                'era': safe(row.get('ERA')), 'fip': safe(row.get('FIP')),
                'xfip': safe(row.get('xFIP')), 'xera': safe(first_present(row, ['xERA', 'xERA-', 'SIERA'])),
                'whip': safe(row.get('WHIP')),
                'k9': safe(row.get('K/9')), 'bb9': safe(row.get('BB/9')),
                'kPct': pct_to_float(row.get('K%')), 'bbPct': pct_to_float(row.get('BB%')),
                'kbb': pct_to_float(first_present(row, ['K-BB%', 'K-BB% ', 'K-BB% (P)'])),
                'ip': safe(row.get('IP')), 'gs': safe(row.get('GS')),
                'hr9': safe(row.get('HR/9')), 'babip': safe(row.get('BABIP')),
                'lob': pct_to_float(row.get('LOB%')), 'gbPct': pct_to_float(row.get('GB%')),
                'flyball_rate': (1.0 - pct_to_float(row.get('GB%'))) if pct_to_float(row.get('GB%')) is not None else None,
                'barrel': safe(row.get('Barrel%')), 'hardHit': safe(row.get('HardHit%')),
                'barrel_allowed': safe(first_present(row, ['Barrel%', 'Barrel% Allowed'])),
                'hardhit_allowed': safe(first_present(row, ['HardHit%', 'HardHit% Allowed'])),
                'avgEV': safe(row.get('EV')), 'source': 'fangraphs',
            }.items() if v is not None}
            pitchers[name.lower()] = rec

    # Supplement/override with fresh MLB-StatsAPI season stats for today's probable starters
    for pid_int, sp in mlb_pitcher_stats.items():
        name = sp.get('name', '')
        if not name: continue
        key = name.lower()
        if key in pitchers:
            # MLB-StatsAPI stats are current-season — more up to date than FanGraphs
            for field in ['era','whip','k9','bb9','kpct','hand','team','hr9']:
                v = sp.get(field)
                if v is not None: pitchers[key][field] = v
            pitchers[key]['mlbId'] = pid_int
        else:
            pitchers[key] = {**sp}

        if pid_int in recent_pitcher_form:
            pitchers[key].update({k: v for k, v in recent_pitcher_form[pid_int].items() if v is not None})

    for key, rec in pitchers.items():
        lookup_keys = []
        mlb_id = rec.get('mlbId')
        if mlb_id is not None:
            lookup_keys.append(str(mlb_id))
        lookup_keys.append(key)

        expected_row = next((expected_pitching.get(item) for item in lookup_keys if item in expected_pitching), None)
        if expected_row:
            rec.update({k: v for k, v in expected_row.items() if k != 'name' and v is not None})

        hr_row = next((pitcher_hr_context.get(item) for item in lookup_keys if item in pitcher_hr_context), None)
        if hr_row:
            rec.update({k: v for k, v in hr_row.items() if k != 'name' and v is not None})

        contact_row = next((pitcher_contact_context.get(item) for item in lookup_keys if item in pitcher_contact_context), None)
        if contact_row:
            rec.update({k: v for k, v in contact_row.items() if v is not None})

        if rec.get('hard_hit_allowed') is None and rec.get('hardhit_allowed') is not None:
            rec['hard_hit_allowed'] = rec.get('hardhit_allowed')
        if rec.get('avg_ev_allowed') is None and rec.get('avgEV') is not None:
            rec['avg_ev_allowed'] = rec.get('avgEV')
        if rec.get('flyball_rate') is None:
            gb_pct = safe(rec.get('gbPct'))
            if gb_pct is not None:
                gb_rate = gb_pct / 100.0 if gb_pct > 1.0 else gb_pct
                rec['flyball_rate'] = round(max(0.0, min(1.0, 1.0 - gb_rate)), 4)
        if rec.get('hr_per_pa_allowed') is None:
            hr9 = safe(rec.get('hr9'))
            if hr9 is not None:
                rec['hr_per_pa_allowed'] = round(max(0.0, min(0.25, float(hr9) / 27.0)), 4)
        if rec.get('recent_hr9') is None and rec.get('recent3_hr9') is not None:
            rec['recent_hr9'] = rec.get('recent3_hr9')
        if rec.get('days_rest') is None and rec.get('recent3_starts'):
            rec['days_rest'] = rec.get('days_rest')
        hr9 = safe(rec.get('hr9')) or 1.1
        hand = str(rec.get('hand') or rec.get('throws') or '?').upper()
        rec.setdefault('hr9_vs_lhb', round(max(0.0, hr9 + (0.12 if hand == 'R' else -0.05)), 3))
        rec.setdefault('hr9_vs_rhb', round(max(0.0, hr9 + (0.12 if hand == 'L' else -0.05)), 3))
        rec.setdefault('k9_vs_lhb', round(max(0.0, (safe(rec.get('k9')) or 8.4) + (-0.2 if hand == 'R' else 0.15)), 3))
        rec.setdefault('k9_vs_rhb', round(max(0.0, (safe(rec.get('k9')) or 8.4) + (-0.2 if hand == 'L' else 0.15)), 3))
        rec.setdefault('hr9_vs_lhb_bf', 120.0)
        rec.setdefault('hr9_vs_rhb_bf', 120.0)
        usage_map = rec.get('pitch_usage') or {}
        if not usage_map:
            usage_map = {
                'FF': safe(rec.get('ff_usage') or rec.get('fastball_usage')),
                'SI': safe(rec.get('si_usage') or rec.get('sinker_usage')),
                'SL': safe(rec.get('sl_usage') or rec.get('slider_usage')),
                'CH': safe(rec.get('ch_usage') or rec.get('changeup_usage')),
                'CU': safe(rec.get('cu_usage') or rec.get('curveball_usage')),
                'FC': safe(rec.get('fc_usage') or rec.get('cutter_usage')),
            }
            usage_map = {k: v for k, v in usage_map.items() if v is not None}
        allowed_stats = {
            'barrel_allowed': rec.get('barrel_allowed'),
            'hard_hit_allowed': rec.get('hard_hit_allowed'),
            'avg_ev_allowed': rec.get('avg_ev_allowed'),
            'launch_angle_allowed': rec.get('launch_angle_allowed'),
            'hr_per_pa_allowed': rec.get('hr_per_pa_allowed'),
            'whiff_rate_allowed': rec.get('whiff_rate_allowed'),
            'flyball_rate': rec.get('flyball_rate'),
            'pitcher_kpct': rec.get('kPct') if rec.get('kPct') is not None else rec.get('kpct'),
            'recent_hr9': rec.get('recent_hr9') if rec.get('recent_hr9') is not None else rec.get('recent3_hr9'),
            'hr9_vs_lhb': rec.get('hr9_vs_lhb'),
            'hr9_vs_rhb': rec.get('hr9_vs_rhb'),
            'k9_vs_lhb': rec.get('k9_vs_lhb'),
            'k9_vs_rhb': rec.get('k9_vs_rhb'),
            'hr9_vs_lhb_bf': rec.get('hr9_vs_lhb_bf'),
            'hr9_vs_rhb_bf': rec.get('hr9_vs_rhb_bf'),
            'days_rest': rec.get('days_rest'),
            'last_pitch_count': rec.get('last_pitch_count'),
            'innings_last_30d': rec.get('innings_last_30d'),
        }
        rec['allowed_stats'] = {k: v for k, v in allowed_stats.items() if v is not None}
        if usage_map:
            rec['pitch_usage'] = usage_map
        primary_pitch = infer_primary_pitch_from_usage(
            usage_map,
            explicit=rec.get('primaryPitchType') or rec.get('primary_pitch_type'),
        ) or 'FF'
        rec['primaryPitchType'] = primary_pitch
        rec['primary_pitch_type'] = primary_pitch

    # Enrich with Statcast pitch arsenal data
    for key, rec in pitchers.items():
        mlb_id = str(rec.get('mlbId', '') or '')
        arsenal_entry = arsenal_data.get(mlb_id)
        if arsenal_entry is None:
            # Try matching by name
            name_lower = rec.get('name', '').lower()
            arsenal_entry = next(
                (v for k, v in arsenal_data.items() if v.get('name', '') == name_lower), None
            )
        if arsenal_entry:
            if not rec.get('pitch_usage') and arsenal_entry.get('pitch_usage'):
                rec['pitch_usage'] = arsenal_entry['pitch_usage']
            if arsenal_entry.get('pitch_type_splits'):
                rec.setdefault('pitch_type_splits', arsenal_entry['pitch_type_splits'])

    return list(pitchers.values())


def build_teams(team_bat_df, team_pit_df, standings, recent_team_form):
    teams = {}
    if not team_bat_df.empty:
        for _, row in team_bat_df.iterrows():
            abbr = norm_team(row.get('Team') or row.get('teamIDfg'))
            if abbr == '???': continue
            teams[abbr] = {
                'ops': safe(row.get('OPS')), 'avg': safe(row.get('AVG')),
                'obp': safe(row.get('OBP')), 'slg': safe(row.get('SLG')),
                'wrcPlus': safe(row.get('wRC+')), 'kPct': pct_to_float(row.get('K%')),
                'bbPct': pct_to_float(row.get('BB%')), 'hr': safe(row.get('HR')),
                'opsVsLHP': safe(first_present(row, ['OPS vs LHP', 'vL OPS', 'OPS_LHP', 'vsLHP OPS'])),
                'opsVsRHP': safe(first_present(row, ['OPS vs RHP', 'vR OPS', 'OPS_RHP', 'vsRHP OPS'])),
            }
    if not team_pit_df.empty:
        for _, row in team_pit_df.iterrows():
            abbr = norm_team(row.get('Team') or row.get('teamIDfg'))
            if abbr == '???': continue
            if abbr not in teams: teams[abbr] = {}
            teams[abbr].update({k:v for k,v in {
                'teamERA': safe(row.get('ERA')), 'teamFIP': safe(row.get('FIP')),
                'teamWHIP': safe(row.get('WHIP')), 'teamK9': safe(row.get('K/9')),
                'teamKPct': pct_to_float(row.get('K%')),
            }.items() if v is not None})
    # Merge standings (W-L, streak, run diff)
    for abbr, s in standings.items():
        if abbr not in teams: teams[abbr] = {}
        teams[abbr].update({k:v for k,v in s.items() if v is not None})

    for abbr, recent in recent_team_form.items():
        if abbr not in teams:
            teams[abbr] = {}
        teams[abbr].update({k: v for k, v in recent.items() if v is not None})

    return teams


def build_player_indexes(players):
    by_name = {}
    by_id = {}
    by_team = defaultdict(list)
    for player in players:
        name = str(player.get('name', '')).strip().lower()
        if name:
            by_name[name] = player
        player_id = player.get('mlbId') or player.get('savantId')
        if player_id is not None:
            by_id[str(player_id)] = player
        team = norm_team(player.get('team'))
        if team != '???':
            by_team[team].append(player)
    return by_name, by_id, by_team


def safe_split_ops(player, pitcher_hand):
    hand = str(pitcher_hand or '').upper()
    if hand == 'L':
        split_ops = safe(player.get('opsVsLHP')) or safe(player.get('ops_vs_lhp'))
    elif hand == 'R':
        split_ops = safe(player.get('opsVsRHP')) or safe(player.get('ops_vs_rhp'))
    else:
        split_ops = None
    return split_ops if split_ops is not None else (safe(player.get('ops25')) or safe(player.get('ops')) or 0.720)


def handedness_lineup_features(lineup, pitcher_hand):
    lhb_count = sum(1 for player in lineup if str(player.get('bats') or '').upper() == 'L')
    rhb_count = sum(1 for player in lineup if str(player.get('bats') or '').upper() == 'R')
    switch_count = sum(1 for player in lineup if str(player.get('bats') or '').upper() == 'S')
    weighted_ops = []
    split_pas = []
    for player in lineup:
        pa = safe(player.get('pa25')) or safe(player.get('pa')) or 120.0
        weighted_ops.append(safe_split_ops(player, pitcher_hand) * pa)
        split_pas.append(pa)
    total_pa = sum(split_pas) or 1.0
    return {
        'lhb_count': lhb_count + switch_count,
        'rhb_count': rhb_count,
        'ops_vs_hand': round(sum(weighted_ops) / total_pa, 4),
        'ops_vs_hand_pa': round(total_pa, 1),
    }


def bullpen_quality_features(team_info):
    era = safe(team_info.get('bullpenERA7')) or safe(team_info.get('teamERA')) or 4.20
    fip = safe(team_info.get('teamFIP')) or 4.15
    k9 = safe(team_info.get('teamK9')) or 8.70
    hr = safe(team_info.get('hr')) or 160.0
    games_played = max(1.0, (safe(team_info.get('w')) or 0.0) + (safe(team_info.get('l')) or 0.0))
    hr9 = round((hr / games_played) * 0.42, 3)
    whip = safe(team_info.get('teamWHIP')) or 1.30
    barrel_allowed = safe(team_info.get('bullpenBarrelAllowed')) or 8.0
    return {
        'era': era,
        'fip': fip,
        'k9': k9,
        'hr9': hr9,
        'whip': whip,
        'barrel_allowed': barrel_allowed,
    }


def power_bat_injury_context(team_abbr, lineup, players_by_team):
    roster_players = [p for p in players_by_team.get(team_abbr, []) if str(p.get('pos') or '').upper() != 'SP']
    ranked = sorted(
        roster_players,
        key=lambda player: (
            safe(player.get('hr25')) or safe(player.get('recentHR')) or 0.0,
            safe(player.get('barrel')) or 0.0,
            safe(player.get('ops25')) or safe(player.get('ops')) or 0.0,
        ),
        reverse=True,
    )
    top_power = ranked[:3]
    lineup_names = {str(player.get('name') or '').strip().lower() for player in lineup}
    missing = [player for player in top_power if str(player.get('name') or '').strip().lower() not in lineup_names]
    return {
        'missing_top_power_bat_1': 1 if missing and top_power and str(top_power[0].get('name') or '').strip().lower() not in lineup_names else 0,
        'missing_top_power_bat_count': len(missing),
        'top_power_names': [player.get('name') for player in top_power],
        'missing_top_power_names': [player.get('name') for player in missing],
    }


def primary_starter_flag(team_abbr, starter_name, pitchers_by_name):
    starters = [p for p in pitchers_by_name.values() if norm_team(p.get('team')) == team_abbr]
    ranked = sorted(
        starters,
        key=lambda pitcher: (
            safe(pitcher.get('ip')) or 0.0,
            safe(pitcher.get('k9')) or 0.0,
            -(safe(pitcher.get('era')) or 9.99),
        ),
        reverse=True,
    )
    ace = ranked[0] if ranked else {}
    ace_name = str(ace.get('name') or '').strip().lower()
    current_name = str(starter_name or '').strip().lower()
    return {
        'missing_primary_starter_flag': 1 if ace_name and current_name and ace_name != current_name else 0,
        'ace_name': ace.get('name'),
    }


def projected_lineup_for_team(team_abbr, players_by_team):
    team_players = []
    for player in players_by_team.get(team_abbr, []):
        pos = str(player.get('pos') or '')
        if pos == 'SP':
            continue
        ops = safe(player.get('ops25')) or safe(player.get('ops')) or 0.720
        hr = safe(player.get('hr25')) or 10
        woba = safe(player.get('woba25')) or safe(player.get('xwOBA')) or safe(player.get('xwOBA_est')) or estimate_woba_from_ops(ops)
        sprint = safe(player.get('sprintSpeed')) or 27.0
        barrel = safe(player.get('barrel')) or 7.0
        score = (float(ops) * 100) + (float(woba) * 150) + (float(hr) * 2.2) + (float(barrel) * 2.4) + (float(sprint) * 0.35)
        team_players.append({**player, '_score': score, '_woba': woba})
    team_players.sort(key=lambda row: row['_score'], reverse=True)
    return team_players[:9]


def resolve_game_lineup(game, side, players_by_name, players_by_id, players_by_team):
    lineup = game.get(f'{side}Lineup') or []
    resolved = []
    for slot in lineup:
        player = None
        if slot.get('id') is not None:
            player = players_by_id.get(str(slot['id']))
        if not player:
            player = players_by_name.get(str(slot.get('name', '')).strip().lower())
        if player:
            resolved.append(player)
    if resolved:
        return 'confirmed', resolved[:9]
    return 'projected', projected_lineup_for_team(game.get(side), players_by_team)


def lineup_catcher_context(lineup):
    catcher = next((player for player in lineup if str(player.get('pos') or '').upper() == 'C'), None)
    if not catcher:
        return {}
    framing = catcher.get('catcherFraming') or {}
    abs_challenges = catcher.get('absChallenges') or {}
    overturn_rate = safe(abs_challenges.get('rate_overturns'), 6)
    total_vs_expected = safe(abs_challenges.get('total_vs_expected'), 6)
    framing_rate = safe(framing.get('rate'), 6)
    abs_score = 0.5
    if overturn_rate is not None or total_vs_expected is not None or framing_rate is not None:
        abs_score = 0.5
        if overturn_rate is not None:
            abs_score += (float(overturn_rate) - 0.5) * 0.35
        if total_vs_expected is not None:
            abs_score += max(-0.15, min(0.15, float(total_vs_expected) * 0.10))
        if framing_rate is not None:
            abs_score += max(-0.10, min(0.10, (float(framing_rate) - 0.5) * 0.25))
        abs_score = round(max(0.0, min(1.0, abs_score)), 4)
    return {
        'name': catcher.get('name'),
        'framing_runs': framing.get('runs'),
        'framing_rate': framing.get('rate'),
        'framing_pitches': framing.get('pitches'),
        'abs_total_vs_expected': abs_challenges.get('total_vs_expected'),
        'abs_challenges': abs_challenges.get('n_challenges'),
        'abs_overturn_rate': abs_challenges.get('rate_overturns'),
        'abs_score': abs_score,
    }


def enrich_games_with_context(games, players, pitchers, teams, bullpen_context, umpire_context=None):
    players_by_name, players_by_id, players_by_team = build_player_indexes(players)
    pitchers_by_name = {str(p.get('name', '')).strip().lower(): p for p in pitchers if p.get('name')}
    umpire_context = umpire_context or {}

    for game in games:
        away = norm_team(game.get('away'))
        home = norm_team(game.get('home'))
        away_lineup_status, away_lineup = resolve_game_lineup(game, 'away', players_by_name, players_by_id, players_by_team)
        home_lineup_status, home_lineup = resolve_game_lineup(game, 'home', players_by_name, players_by_id, players_by_team)

        away_top3_woba = round(sum((safe(p.get('woba25')) or safe(p.get('xwOBA')) or safe(p.get('xwOBA_est')) or estimate_woba_from_ops(p.get('ops25') or p.get('ops'))) for p in away_lineup[:3]) / max(1, len(away_lineup[:3])), 4)
        home_top3_woba = round(sum((safe(p.get('woba25')) or safe(p.get('xwOBA')) or safe(p.get('xwOBA_est')) or estimate_woba_from_ops(p.get('ops25') or p.get('ops'))) for p in home_lineup[:3]) / max(1, len(home_lineup[:3])), 4)

        away_sp = pitchers_by_name.get(str(game.get('awaySP', '')).strip().lower(), {})
        home_sp = pitchers_by_name.get(str(game.get('homeSP', '')).strip().lower(), {})
        away_lineup_handed = handedness_lineup_features(away_lineup, home_sp.get('hand'))
        home_lineup_handed = handedness_lineup_features(home_lineup, away_sp.get('hand'))
        away_power_missing = power_bat_injury_context(away, away_lineup, players_by_team)
        home_power_missing = power_bat_injury_context(home, home_lineup, players_by_team)
        away_primary_starter = primary_starter_flag(away, game.get('awaySP'), pitchers_by_name)
        home_primary_starter = primary_starter_flag(home, game.get('homeSP'), pitchers_by_name)

        game['lineup_status'] = {
            away: away_lineup_status,
            home: home_lineup_status,
        }
        game['lineupConfirmed'] = away_lineup_status == 'confirmed' and home_lineup_status == 'confirmed'
        game['projected_lineup'] = {
            away: [{'spot': i + 1, 'name': p.get('name'), 'pos': p.get('pos'), 'team': away} for i, p in enumerate(away_lineup[:9])],
            home: [{'spot': i + 1, 'name': p.get('name'), 'pos': p.get('pos'), 'team': home} for i, p in enumerate(home_lineup[:9])],
        }
        game['lineup_quality'] = {
            away: {
                'status': away_lineup_status,
                'top3_woba': away_top3_woba,
                'top5_names': [p.get('name') for p in away_lineup[:5]],
            },
            home: {
                'status': home_lineup_status,
                'top3_woba': home_top3_woba,
                'top5_names': [p.get('name') for p in home_lineup[:5]],
            },
        }
        game['bullpen_context'] = {
            away: bullpen_context.get(away, {}),
            home: bullpen_context.get(home, {}),
        }
        game['bullpen_quality'] = {
            away: bullpen_quality_features(teams.get(away, {})),
            home: bullpen_quality_features(teams.get(home, {})),
        }
        game['catcher_context'] = {
            away: lineup_catcher_context(away_lineup),
            home: lineup_catcher_context(home_lineup),
        }
        game['probable_pitchers'] = {
            away: {
                'name': game.get('awaySP'),
                'hand': away_sp.get('hand'),
                'era': away_sp.get('era'),
                'k9': away_sp.get('k9'),
                'days_rest': away_sp.get('days_rest'),
                'last_pitch_count': away_sp.get('last_pitch_count'),
                'innings_last_30d': away_sp.get('innings_last_30d'),
                'hr9_vs_lhb': away_sp.get('hr9_vs_lhb'),
                'hr9_vs_rhb': away_sp.get('hr9_vs_rhb'),
                'hr9_vs_lhb_bf': away_sp.get('hr9_vs_lhb_bf'),
                'hr9_vs_rhb_bf': away_sp.get('hr9_vs_rhb_bf'),
            },
            home: {
                'name': game.get('homeSP'),
                'hand': home_sp.get('hand'),
                'era': home_sp.get('era'),
                'k9': home_sp.get('k9'),
                'days_rest': home_sp.get('days_rest'),
                'last_pitch_count': home_sp.get('last_pitch_count'),
                'innings_last_30d': home_sp.get('innings_last_30d'),
                'hr9_vs_lhb': home_sp.get('hr9_vs_lhb'),
                'hr9_vs_rhb': home_sp.get('hr9_vs_rhb'),
                'hr9_vs_lhb_bf': home_sp.get('hr9_vs_lhb_bf'),
                'hr9_vs_rhb_bf': home_sp.get('hr9_vs_rhb_bf'),
            },
        }
        game['lineup_handedness'] = {
            away: away_lineup_handed,
            home: home_lineup_handed,
        }
        game['injury_context'] = {
            away: {**away_power_missing, **away_primary_starter},
            home: {**home_power_missing, **home_primary_starter},
        }
        if game.get('umpire'):
            ump = umpire_context.get(normalize_umpire_name(game.get('umpire')))
            if ump:
                game['umpire_context'] = ump
                game['umpire_rating'] = ump.get('rating')
    return games


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    # ── pybaseball sources ───────────────────────────────────────
    exp_df     = fetch_expected_stats(YEAR)
    sprint_df  = fetch_sprint_speed(YEAR)
    bat_df     = fetch_bat_tracking(YEAR)
    fg_bat_df  = fetch_statcast_batting(YEAR)
    fg_pit_df  = fetch_statcast_pitching(YEAR)
    arsenal_data = fetch_statcast_pitcher_arsenal(YEAR)
    fg_tbat_df = fetch_fg_team_batting(YEAR)
    fg_tpit_df = fetch_fg_team_pitching(YEAR)
    catcher_framing = fetch_catcher_framing_csv()
    abs_batters = fetch_abs_batter_csv()
    expected_pitching_csv = load_expected_pitching_csv()
    pitcher_hr_csv = load_pitcher_homerun_csv()
    batter_hr_csv = load_batter_homerun_csv()
    pitcher_contact_csv = load_pitcher_statcast_against_csv()
    batter_pitch_splits_csv = load_batter_pitch_type_splits_csv()
    historical_umpires = load_historical_umpire_prior()
    recent_umpires = fetch_recent_umpire_tendencies(YEAR, end_date=FETCH_DATE)
    umpire_context = blend_umpire_profiles(historical_umpires, recent_umpires)

    prior_players = []
    if YEAR > 2020:
        log(f"Preparing {YEAR-1} Statcast backfill for low-info hitters", 'warn')
        try:
            prev_exp_df = fetch_expected_stats(YEAR - 1)
            prev_sprint_df = fetch_sprint_speed(YEAR - 1)
            prev_bat_df = fetch_bat_tracking(YEAR - 1) if YEAR - 1 >= 2024 else pd.DataFrame()
            prev_fg_bat_df = fetch_fg_batting(YEAR - 1)
            prior_players = build_players(
                prev_exp_df,
                prev_sprint_df,
                prev_bat_df,
                prev_fg_bat_df,
                {},
                {},
                catcher_framing={},
                abs_batters={},
                batter_hr_context={},
                batter_pitch_splits={},
            )
        except Exception as exc:
            log(f"Prior-season hitter backfill failed: {exc}", 'warn')
            prior_players = []

    # ── MLB-StatsAPI sources ─────────────────────────────────────
    games    = fetch_todays_schedule(FETCH_DATE)
    standings = fetch_standings()

    # Extract today's probable pitcher IDs for fresh season stats
    sp_ids = []
    for g in games:
        if g.get('awaySPId'): sp_ids.append(g['awaySPId'])
        if g.get('homeSPId'): sp_ids.append(g['homeSPId'])
    sp_ids = list(set(filter(None, sp_ids)))

    mlb_sp_stats = fetch_pitcher_stats_mlb(sp_ids)
    recent_pitcher_form = fetch_recent_pitcher_form(sp_ids, lookback_days=28, max_games=3)

    # Recent notables (past 2 days)
    notables = fetch_last_games_results(n_days=2)
    recent_team_form = fetch_recent_team_form(n_days=7)

    # Rosters for today's teams (for trade detection + callups)
    teams_playing = list({t for g in games for t in [g.get('away'), g.get('home')] if t and t != '???'})
    bullpen_context = fetch_recent_bullpen_context(teams_playing, FETCH_DATE, lookback_days=3)
    roster_db = fetch_rosters(teams_playing[:16])  # limit to 16 to keep runtime reasonable

    # ── Build output ─────────────────────────────────────────────
    print("\n🔧 Merging all sources...")
    players  = build_players(
        exp_df, sprint_df, bat_df, fg_bat_df, roster_db, notables,
        catcher_framing, abs_batters, batter_hr_csv, batter_pitch_splits_csv,
    )
    if prior_players:
        players = backfill_from_prior_season(players, prior_players, YEAR - 1)
    pitchers = build_pitchers(
        fg_pit_df, mlb_sp_stats, recent_pitcher_form,
        expected_pitching_csv, pitcher_hr_csv, pitcher_contact_csv,
        arsenal_data=arsenal_data,
    )
    teams    = build_teams(fg_tbat_df, fg_tpit_df, standings, recent_team_form)
    games    = enrich_games_with_context(games, players, pitchers, teams, bullpen_context, umpire_context)

    log(f"Players:  {len(players)}", 'ok')
    log(f"Pitchers: {len(pitchers)}", 'ok')
    log(f"Teams:    {len(teams)}", 'ok')
    log(f"Games today: {len(games)}", 'ok')

    payload = {
        'players':    players,
        'pitchers':   pitchers,
        'teams':      teams,
        'games':      games,          # today's schedule with lineups + SPs
        'umpires':    umpire_context,
        'umpireMeta': {
            'historical_count': len(historical_umpires),
            'recent_count': len(recent_umpires),
            'blended_count': len(umpire_context),
        },
        'standings':  standings,
        'notables':   notables,
        'fetchDate':  TODAY,
        'scheduleDate': FETCH_DATE,
        'fetchYear':  YEAR,
        'source':     'pybaseball + MLB-StatsAPI (Statcast · FanGraphs · Baseball Savant · MLB official)',
        'counts': {
            'players':  len(players),
            'pitchers': len(pitchers),
            'teams':    len(teams),
            'games':    len(games),
        },
    }

    out_path = OUT_DIR / 'ds_player_data.js'
    out_path.write_text(
        f"// Diamond Savant — pybaseball + MLB-StatsAPI snapshot\n"
        f"// Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"// Players: {len(players)} · Pitchers: {len(pitchers)} · Teams: {len(teams)} · Games: {len(games)}\n"
        f"window.DS_PLAYER_DATA = {json.dumps(payload, indent=2, ensure_ascii=False)};\n"
        f"if (typeof window.onDSPlayerDataReady === 'function') {{\n"
        f"  window.onDSPlayerDataReady(window.DS_PLAYER_DATA);\n"
        f"}}\n",
        encoding='utf-8'
    )

    size_kb = out_path.stat().st_size / 1024
    print(f"\n✅  Written: {out_path}  ({size_kb:.1f} KB)")
    print(f"   Place next to DiamondSavant_Ultimate.html — auto-loaded on open.\n")

    # ── Coverage summary ─────────────────────────────────────────
    def cov(lst, key):
        n = sum(1 for p in lst if p.get(key))
        return f"{n}/{len(lst)}"
    print("📊 Coverage:")
    print(f"   xwOBA:        {cov(players,'xwOBA')}")
    print(f"   Barrel%:      {cov(players,'barrel')}")
    print(f"   Sprint speed: {cov(players,'sprintSpeed')}")
    print(f"   Bat speed:    {cov(players,'batSpeedAvg')}")
    print(f"   Season OPS:   {cov(players,'ops25')}")
    print(f"   Hot badge:    {cov(players,'notable')}")
    print(f"   SP ERA:       {cov(pitchers,'era')}")
    print(f"   SP WHIP:      {cov(pitchers,'whip')}")
    print()


def fetch_confirmed_lineups(game_pk: int) -> dict:
    """
    Fetch confirmed batting orders for a game via MLB live feed API.

    Returns:
        {
          "game_pk": int,
          "state": "Preview"|"Live"|"Final",
          "confirmed": bool,  # True once state != Preview
          "home": [{"id": int, "name": str, "batting_order": int, "position": str}, ...],
          "away": [{"id": int, "name": str, "batting_order": int, "position": str}, ...],
          "home_name": str,
          "away_name": str,
        }
    """
    import ssl, json as _json
    from urllib import request as _req

    url = (
        f"https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live"
        f"?fields=gameData,status,abstractGameState,teams,teamName,shortName,"
        f"liveData,boxscore,teams,home,away,players,person,fullName,id,"
        f"battingOrder,allPositions,abbreviation"
    )
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        req = _req.Request(url, headers={"User-Agent": "DiamondSavant/1.0"})
        with _req.urlopen(req, context=ctx, timeout=10) as r:
            data = _json.loads(r.read())
    except Exception as e:
        return {"game_pk": game_pk, "confirmed": False, "error": str(e), "home": [], "away": []}

    game_data = data.get("gameData", {})
    state = game_data.get("status", {}).get("abstractGameState", "Preview")
    home_name = game_data.get("teams", {}).get("home", {}).get("teamName", "")
    away_name = game_data.get("teams", {}).get("away", {}).get("teamName", "")

    boxscore_teams = data.get("liveData", {}).get("boxscore", {}).get("teams", {})

    def parse_side(side_key: str) -> list[dict]:
        side = boxscore_teams.get(side_key, {})
        players_db = side.get("players", {})
        batting_order = side.get("battingOrder", [])
        lineup = []
        for order_idx, pid in enumerate(batting_order):
            p_data = players_db.get(f"ID{pid}", {})
            person = p_data.get("person", {})
            positions = p_data.get("allPositions", [])
            pos = positions[0].get("abbreviation", "?") if positions else "?"
            lineup.append({
                "id":            pid,
                "name":          person.get("fullName", f"Player {pid}"),
                "batting_order": order_idx + 1,
                "position":      pos,
            })
        return lineup

    return {
        "game_pk":   game_pk,
        "state":     state,
        "confirmed": state in ("Live", "Final"),
        "home_name": home_name,
        "away_name": away_name,
        "home":      parse_side("home"),
        "away":      parse_side("away"),
    }


if __name__ == '__main__':
    main()
