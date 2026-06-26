#!/usr/bin/env python3
"""
scripts/backfill_historical_features.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Retroactively computes feature columns for historical_games rows that were
inserted by grade_and_learn.py --since (which only writes outcome columns).

Phases executed in order:
  Phase 1 — Static features  (park factor, is_dome, home_field_advantage, ...)
  Phase 2 — Rolling team stats from game results  (team strength, HR rates)
  Phase 3 — StatsAPI calls  (umpire rating, is_night_game)  [--phase3 flag]

Usage:
  cd "/Users/arya/Desktop/DIAMOND SAVANT"
  .venv/bin/python3 scripts/backfill_historical_features.py
  .venv/bin/python3 scripts/backfill_historical_features.py --phase3
  .venv/bin/python3 scripts/backfill_historical_features.py --validate
"""
from __future__ import annotations

import argparse
import logging
import sqlite3
import time
from collections import defaultdict, deque
from datetime import date, timedelta
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("backfill")

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH  = BASE_DIR / "storage/db/ds_predictions.db"

# ---------------------------------------------------------------------------
# Team name normalizer → canonical 3-letter abbreviation
# ---------------------------------------------------------------------------
TEAM_NORM: dict[str, str] = {
    "Arizona Diamondbacks": "ARI", "ARI": "ARI",
    "Atlanta Braves": "ATL", "ATL": "ATL",
    "Athletics": "OAK", "Oakland Athletics": "OAK", "OAK": "OAK", "LAS VEGAS ATHLETICS": "OAK",
    "Baltimore Orioles": "BAL", "BAL": "BAL",
    "Boston Red Sox": "BOS", "BOS": "BOS",
    "Chicago Cubs": "CHC", "CHC": "CHC",
    "Chicago White Sox": "CWS", "CWS": "CWS", "CHW": "CWS",
    "Cincinnati Reds": "CIN", "CIN": "CIN",
    "Cleveland Guardians": "CLE", "CLE": "CLE",
    "Colorado Rockies": "COL", "COL": "COL",
    "Detroit Tigers": "DET", "DET": "DET",
    "Houston Astros": "HOU", "HOU": "HOU",
    "Kansas City Royals": "KC", "KC": "KC", "KCR": "KC",
    "Los Angeles Angels": "LAA", "LAA": "LAA",
    "Los Angeles Dodgers": "LAD", "LAD": "LAD",
    "Miami Marlins": "MIA", "MIA": "MIA",
    "Milwaukee Brewers": "MIL", "MIL": "MIL",
    "Minnesota Twins": "MIN", "MIN": "MIN",
    "New York Mets": "NYM", "NYM": "NYM",
    "New York Yankees": "NYY", "NYY": "NYY",
    "Philadelphia Phillies": "PHI", "PHI": "PHI",
    "Pittsburgh Pirates": "PIT", "PIT": "PIT",
    "San Diego Padres": "SD", "SD": "SD", "SDP": "SD",
    "San Francisco Giants": "SF", "SF": "SF", "SFG": "SF",
    "Seattle Mariners": "SEA", "SEA": "SEA",
    "St. Louis Cardinals": "STL", "STL": "STL",
    "Tampa Bay Rays": "TB", "TB": "TB", "TBR": "TB",
    "Texas Rangers": "TEX", "TEX": "TEX",
    "Toronto Blue Jays": "TOR", "TOR": "TOR",
    "Washington Nationals": "WSH", "WSH": "WSH", "WSN": "WSH",
}

MLB_TEAMS = set(TEAM_NORM.values())


def norm_team(name: str) -> str | None:
    return TEAM_NORM.get(str(name or "").strip())


# ---------------------------------------------------------------------------
# Phase 1 — Static per-team / per-venue features
# ---------------------------------------------------------------------------

# Multi-year average MLB park factors (HR-oriented, 2022-2024).
# 1.00 = neutral; >1.00 = hitter-friendly; <1.00 = pitcher-friendly.
# Source: Fangraphs multi-season park factors (rounded to 2 dp).
PARK_FACTOR_HR: dict[str, float] = {
    "COL": 1.39,  # Coors — extreme hitter park
    "CIN": 1.21,  # Great American Ball Park
    "PHI": 1.18,  # Citizens Bank Park
    "BOS": 1.14,  # Fenway
    "MIL": 1.12,  # American Family Field
    "NYY": 1.10,  # Yankee Stadium
    "ATL": 1.09,  # Truist Park
    "CHC": 1.08,  # Wrigley
    "HOU": 1.06,  # Minute Maid
    "MIN": 1.05,  # Target Field
    "DET": 1.04,  # Comerica
    "ARI": 1.03,  # Chase Field
    "STL": 1.02,  # Busch Stadium
    "LAD": 1.01,  # Dodger Stadium
    "KC":  1.00,  # Kauffman Stadium (neutral)
    "TOR": 1.00,  # Rogers Centre (dome — neutral)
    "MIA": 0.99,  # Marlins Park (dome)
    "WSH": 0.98,  # Nationals Park
    "CLE": 0.97,  # Progressive Field
    "NYM": 0.97,  # Citi Field (pitchers' park)
    "SF":  0.95,  # Oracle Park (ocean wind)
    "PIT": 0.95,  # PNC Park
    "LAA": 0.94,  # Angel Stadium
    "OAK": 0.94,  # Oakland / Las Vegas Ballpark
    "SEA": 0.93,  # T-Mobile Park
    "TEX": 0.93,  # Globe Life Field (dome)
    "TB":  0.92,  # Tropicana Field (dome)
    "BAL": 0.91,  # Camden Yards
    "CHW": 0.90,  # Guaranteed Rate Field
    "CWS": 0.90,
    "SD":  0.89,  # Petco Park (marine layer)
}

DOME_TEAMS: set[str] = {"TOR", "MIA", "TB", "TEX", "MIL", "ARI", "SEA"}
# Note: SEA and ARI have retractable roofs — treat as dome for simplicity.

HOME_FIELD_ADVANTAGE = 0.537  # MLB career average 2000-2023


def phase1_static(conn: sqlite3.Connection) -> int:
    """Fill in static features that require no external calls."""
    rows_updated = 0
    rows = conn.execute(
        "SELECT rowid, home_team, away_team FROM historical_games "
        "WHERE park_factor_hand IS NULL OR is_dome IS NULL"
    ).fetchall()

    log.info("Phase 1: updating %d rows with static features", len(rows))
    for rowid, home_raw, away_raw in rows:
        home = norm_team(home_raw)
        away = norm_team(away_raw)
        if not home or home not in MLB_TEAMS:
            continue  # skip non-MLB rows (spring training, exhibitions, etc.)

        pf   = PARK_FACTOR_HR.get(home, 1.00)
        dome = 1 if home in DOME_TEAMS else 0

        conn.execute(
            """UPDATE historical_games
               SET park_factor_hand     = ?,
                   is_dome              = ?,
                   is_playoff           = 0,
                   home_field_advantage = ?
               WHERE rowid = ?""",
            (pf, dome, HOME_FIELD_ADVANTAGE, rowid),
        )
        rows_updated += 1

    conn.commit()
    log.info("Phase 1 complete: %d rows updated", rows_updated)
    return rows_updated


# ---------------------------------------------------------------------------
# Phase 2 — Rolling team stats computed from existing game results
# ---------------------------------------------------------------------------

ROLLING_WIN_WINDOW   = 30   # for team_strength
RECENT_WIN_WINDOW    = 15   # for recent_strength


def _rolling_win_rate(history: deque) -> float:
    if not history:
        return 0.5
    return sum(history) / len(history)


def phase2_rolling(conn: sqlite3.Connection) -> int:
    """
    Compute per-team rolling win rate and HR rate from historical game results.
    Processes games in chronological order so each game only uses prior data.
    """
    games = conn.execute(
        """SELECT rowid, date, home_team, away_team,
                  result_home_win, hr_count
           FROM historical_games
           WHERE result_home_win IS NOT NULL
           ORDER BY date, rowid"""
    ).fetchall()

    if not games:
        log.warning("No completed games found for rolling stats")
        return 0

    # Per-team sliding windows
    win_hist:    dict[str, deque] = defaultdict(lambda: deque(maxlen=ROLLING_WIN_WINDOW))
    recent_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=RECENT_WIN_WINDOW))
    hr_scored:   dict[str, deque] = defaultdict(lambda: deque(maxlen=ROLLING_WIN_WINDOW))
    hr_allowed:  dict[str, deque] = defaultdict(lambda: deque(maxlen=ROLLING_WIN_WINDOW))

    rows_updated = 0
    batch: list[tuple] = []

    for rowid, game_date, home_raw, away_raw, result_home_win, hr_count in games:
        home = norm_team(home_raw)
        away = norm_team(away_raw)

        if not home or home not in MLB_TEAMS or not away or away not in MLB_TEAMS:
            # Advance history anyway if result is available, but skip feature write
            if home and away and result_home_win is not None:
                home_won = int(result_home_win)
                win_hist[home].append(home_won)
                win_hist[away].append(1 - home_won)
                recent_hist[home].append(home_won)
                recent_hist[away].append(1 - home_won)
            continue

        # Snapshot BEFORE appending this game (avoid future leakage)
        home_str    = _rolling_win_rate(win_hist[home])
        away_str    = _rolling_win_rate(win_hist[away])
        home_recent = _rolling_win_rate(recent_hist[home])
        away_recent = _rolling_win_rate(recent_hist[away])

        # HR rate features (use total hr_count as rough proxy; imperfect but informative)
        # home_team_hr_per_pa: avg HRs per game scored by home team (approximation from total)
        home_hr_per_game = (sum(hr_scored[home]) / len(hr_scored[home])) if hr_scored[home] else 0.12
        away_hr_per_game = (sum(hr_scored[away]) / len(hr_scored[away])) if hr_scored[away] else 0.12
        home_hr_allowed  = (sum(hr_allowed[home]) / len(hr_allowed[home])) if hr_allowed[home] else 0.12
        away_hr_allowed  = (sum(hr_allowed[away]) / len(hr_allowed[away])) if hr_allowed[away] else 0.12

        # Normalize to per-PA approximation (avg MLB PA per game ~38 each side)
        PA_PER_GAME = 38.0
        batch.append((
            home_str, away_str, home_recent, away_recent,
            home_hr_per_game / PA_PER_GAME,
            away_hr_per_game / PA_PER_GAME,
            home_hr_allowed  / PA_PER_GAME,
            away_hr_allowed  / PA_PER_GAME,
            rowid,
        ))

        # Now advance history with this game's result
        if result_home_win is not None:
            home_won = int(result_home_win)
            win_hist[home].append(home_won)
            win_hist[away].append(1 - home_won)
            recent_hist[home].append(home_won)
            recent_hist[away].append(1 - home_won)

        if hr_count is not None:
            # Approximate split: assign hr_count/2 to each side
            half = (hr_count or 0) / 2.0
            hr_scored[home].append(half)
            hr_scored[away].append(half)
            hr_allowed[home].append(half)
            hr_allowed[away].append(half)

        rows_updated += 1
        if len(batch) >= 500:
            conn.executemany(
                """UPDATE historical_games
                   SET home_team_strength       = ?,
                       away_team_strength       = ?,
                       home_recent_strength     = ?,
                       away_recent_strength     = ?,
                       home_team_hr_per_pa      = ?,
                       away_team_hr_per_pa      = ?,
                       home_team_hr_allowed_per_pa = ?,
                       away_team_hr_allowed_per_pa = ?
                   WHERE rowid = ?""",
                batch,
            )
            conn.commit()
            batch.clear()

    if batch:
        conn.executemany(
            """UPDATE historical_games
               SET home_team_strength       = ?,
                   away_team_strength       = ?,
                   home_recent_strength     = ?,
                   away_recent_strength     = ?,
                   home_team_hr_per_pa      = ?,
                   away_team_hr_per_pa      = ?,
                   home_team_hr_allowed_per_pa = ?,
                   away_team_hr_allowed_per_pa = ?
               WHERE rowid = ?""",
            batch,
        )
        conn.commit()

    log.info("Phase 2 complete: %d rows updated with rolling stats", rows_updated)
    return rows_updated


# ---------------------------------------------------------------------------
# Phase 3 — StatsAPI calls (umpire rating, is_night_game)
# ---------------------------------------------------------------------------

def phase3_statsapi(conn: sqlite3.Connection) -> int:
    """
    Fetch umpire assignments and game start times from MLB StatsAPI.
    Requires network access; rate-limited to ~1 call/sec.
    Only processes rows that still have NULL umpire_rating.
    """
    try:
        import statsapi
    except ImportError:
        log.error("statsapi not installed — skipping phase 3")
        return 0

    # Load umpire ratings from ds_player_data.js if available
    umpire_ratings: dict[str, float] = {}
    umpire_hr_rates: dict[str, float] = {}
    player_data_path = BASE_DIR / "frontend/exports/ds_player_data.js"
    if player_data_path.exists():
        import json, re
        text = player_data_path.read_text(encoding="utf-8")
        # Extract umpires section
        m = re.search(r'"umpires"\s*:\s*(\[.*?\])', text, re.DOTALL)
        if m:
            try:
                umpires = json.loads(m.group(1))
                for u in umpires:
                    name = str(u.get("name") or "").strip()
                    if name:
                        umpire_ratings[name] = float(u.get("rating") or 0.5)
                        umpire_hr_rates[name] = float(u.get("hr_rate") or 0.39)
                log.info("Loaded %d umpire ratings from ds_player_data.js", len(umpire_ratings))
            except Exception as e:
                log.warning("Could not parse umpire data: %s", e)

    rows = conn.execute(
        "SELECT rowid, game_pk, date FROM historical_games "
        "WHERE umpire_rating IS NULL AND game_pk IS NOT NULL "
        "ORDER BY date"
    ).fetchall()

    log.info("Phase 3: fetching umpire/time data for %d games via StatsAPI", len(rows))
    updated = 0

    for i, (rowid, game_pk, game_date) in enumerate(rows):
        if i > 0 and i % 100 == 0:
            log.info("  Phase 3 progress: %d / %d", i, len(rows))
            conn.commit()

        try:
            box = statsapi.boxscore_data(int(game_pk))
        except Exception as e:
            log.debug("boxscore_data failed for %s: %s", game_pk, e)
            time.sleep(0.3)
            continue

        # Umpire assignment
        officials = box.get("gameData", {}).get("officials", [])
        home_plate = next(
            (o for o in officials if "plate" in str(o.get("officialType", "")).lower()),
            None,
        )
        umpire_name = home_plate.get("official", {}).get("fullName", "") if home_plate else ""
        rating   = umpire_ratings.get(umpire_name, 0.5)
        hr_rate  = umpire_hr_rates.get(umpire_name, 0.39)

        # Night game flag from scheduled start time
        game_info  = box.get("gameData", {}).get("datetime", {})
        time_str   = game_info.get("time", "")
        am_pm      = game_info.get("ampm", "").upper()
        is_night   = 0
        if time_str and am_pm:
            try:
                hour = int(time_str.split(":")[0])
                if am_pm == "PM" and hour < 12:
                    hour += 12
                is_night = 1 if hour >= 17 else 0  # 5pm+ = night
            except ValueError:
                pass

        conn.execute(
            "UPDATE historical_games SET umpire_rating=?, umpire_hr_rate=?, is_night_game=? WHERE rowid=?",
            (rating, hr_rate, is_night, rowid),
        )
        updated += 1
        time.sleep(0.15)  # ~6-7 calls/sec — well within StatsAPI limits

    conn.commit()
    log.info("Phase 3 complete: %d rows updated", updated)
    return updated


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(conn: sqlite3.Connection) -> None:
    """Compare retroactively computed features vs live-computed 2026 rows."""
    log.info("=== Validation: 2023-2025 vs 2026 feature distributions ===")
    for col in ("home_team_strength", "away_team_strength", "home_recent_strength",
                "park_factor_hand", "is_dome", "home_team_hr_per_pa"):
        r2023 = conn.execute(
            f"SELECT AVG({col}), MIN({col}), MAX({col}) FROM historical_games "
            f"WHERE {col} IS NOT NULL AND substr(date,1,4) IN ('2023','2024','2025')"
        ).fetchone()
        r2026 = conn.execute(
            f"SELECT AVG({col}), MIN({col}), MAX({col}) FROM historical_games "
            f"WHERE {col} IS NOT NULL AND substr(date,1,4)='2026'"
        ).fetchone()
        def fmt(r):
            if r and r[0] is not None:
                return f"avg={r[0]:.3f} min={r[1]:.3f} max={r[2]:.3f}"
            return "all NULL"
        log.info("  %-32s  2023-25: %-40s  2026: %s", col, fmt(r2023), fmt(r2026))

    # NULL rate summary after backfill
    total = conn.execute("SELECT COUNT(*) FROM historical_games").fetchone()[0]
    for col in ("home_team_strength", "park_factor_hand", "umpire_rating"):
        null_cnt = conn.execute(
            f"SELECT COUNT(*) FROM historical_games WHERE {col} IS NULL"
        ).fetchone()[0]
        log.info("  NULL rate %-30s: %d / %d = %.1f%%",
                 col, null_cnt, total, 100.0 * null_cnt / total)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Backfill historical_games feature columns")
    parser.add_argument("--phase3", action="store_true", help="Also run StatsAPI phase (slow)")
    parser.add_argument("--validate", action="store_true", help="Run validation only (no writes)")
    parser.add_argument("--db", default=str(DB_PATH), help="Path to SQLite DB")
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")

    try:
        if args.validate:
            validate(conn)
            return

        t0 = time.time()
        p1 = phase1_static(conn)
        p2 = phase2_rolling(conn)
        p3 = phase3_statsapi(conn) if args.phase3 else 0

        log.info("Backfill complete in %.1fs — static:%d rolling:%d statsapi:%d",
                 time.time() - t0, p1, p2, p3)
        validate(conn)

    finally:
        conn.close()


if __name__ == "__main__":
    main()
