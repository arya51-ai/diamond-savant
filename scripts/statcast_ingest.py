#!/usr/bin/env python3
"""
statcast_ingest.py — Pull Statcast exit-velocity / barrel leaderboards via pybaseball
and persist them to SQLite for use as model features.

Tables written:
    statcast_batter_stats   — per-player-season barrel%, hard_hit%, avg_ev, sweet_spot%
    statcast_pitcher_stats  — same metrics for pitchers (allowed)

Usage:
    python scripts/statcast_ingest.py                  # current + prior 2 seasons
    python scripts/statcast_ingest.py --seasons 2023 2024 2025
    python scripts/statcast_ingest.py --min-bbe 30 --seasons 2025
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
import warnings
from datetime import date
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

warnings.filterwarnings("ignore")

DB_PATH = BASE_DIR / "storage" / "db" / "ds_predictions.db"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("statcast_ingest")

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

DDL_BATTER = """
CREATE TABLE IF NOT EXISTS statcast_batter_stats (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    season           INTEGER NOT NULL,
    player_id        INTEGER NOT NULL,
    player_name      TEXT,
    bbe              INTEGER,           -- batted-ball events
    avg_exit_velo    REAL,              -- avg_hit_speed mph
    ev50             REAL,              -- 50th-pct EV
    ev95_pct         REAL,              -- % BBE ≥ 95 mph
    barrel_pct       REAL,              -- brl_percent (%)
    barrel_per_pa    REAL,              -- brl_pa (%)
    sweet_spot_pct   REAL,              -- anglesweetspotpercent
    avg_hit_angle    REAL,
    max_exit_velo    REAL,
    fetched_at       TEXT DEFAULT (datetime('now')),
    UNIQUE(season, player_id)
);
"""

DDL_PITCHER = """
CREATE TABLE IF NOT EXISTS statcast_pitcher_stats (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    season           INTEGER NOT NULL,
    player_id        INTEGER NOT NULL,
    player_name      TEXT,
    bbe              INTEGER,
    avg_exit_velo    REAL,
    ev50             REAL,
    ev95_pct         REAL,
    barrel_pct       REAL,
    barrel_per_pa    REAL,
    sweet_spot_pct   REAL,
    avg_hit_angle    REAL,
    max_exit_velo    REAL,
    fetched_at       TEXT DEFAULT (datetime('now')),
    UNIQUE(season, player_id)
);
"""

# ---------------------------------------------------------------------------
# Fetch helpers
# ---------------------------------------------------------------------------

def fetch_batter_statcast(season: int, min_bbe: int) -> list[dict]:
    from pybaseball import statcast_batter_exitvelo_barrels
    df = statcast_batter_exitvelo_barrels(season, minBBE=min_bbe)
    if df is None or df.empty:
        return []
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "season":        season,
            "player_id":     int(r["player_id"]),
            "player_name":   str(r.get("last_name, first_name", "") or ""),
            "bbe":           int(r.get("attempts", 0) or 0),
            "avg_exit_velo": float(r.get("avg_hit_speed", 0) or 0),
            "ev50":          float(r.get("ev50", 0) or 0),
            "ev95_pct":      float(r.get("ev95percent", 0) or 0),
            "barrel_pct":    float(r.get("brl_percent", 0) or 0),
            "barrel_per_pa": float(r.get("brl_pa", 0) or 0),
            "sweet_spot_pct":float(r.get("anglesweetspotpercent", 0) or 0),
            "avg_hit_angle": float(r.get("avg_hit_angle", 0) or 0),
            "max_exit_velo": float(r.get("max_hit_speed", 0) or 0),
        })
    return rows


def fetch_pitcher_statcast(season: int, min_bbe: int) -> list[dict]:
    from pybaseball import statcast_pitcher_exitvelo_barrels
    df = statcast_pitcher_exitvelo_barrels(season, minBBE=min_bbe)
    if df is None or df.empty:
        return []
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "season":        season,
            "player_id":     int(r["player_id"]),
            "player_name":   str(r.get("last_name, first_name", "") or ""),
            "bbe":           int(r.get("attempts", 0) or 0),
            "avg_exit_velo": float(r.get("avg_hit_speed", 0) or 0),
            "ev50":          float(r.get("ev50", 0) or 0),
            "ev95_pct":      float(r.get("ev95percent", 0) or 0),
            "barrel_pct":    float(r.get("brl_percent", 0) or 0),
            "barrel_per_pa": float(r.get("brl_pa", 0) or 0),
            "sweet_spot_pct":float(r.get("anglesweetspotpercent", 0) or 0),
            "avg_hit_angle": float(r.get("avg_hit_angle", 0) or 0),
            "max_exit_velo": float(r.get("max_hit_speed", 0) or 0),
        })
    return rows


# ---------------------------------------------------------------------------
# DB persistence
# ---------------------------------------------------------------------------

UPSERT_BATTER = """
INSERT INTO statcast_batter_stats
    (season, player_id, player_name, bbe, avg_exit_velo, ev50, ev95_pct,
     barrel_pct, barrel_per_pa, sweet_spot_pct, avg_hit_angle, max_exit_velo)
VALUES
    (:season, :player_id, :player_name, :bbe, :avg_exit_velo, :ev50, :ev95_pct,
     :barrel_pct, :barrel_per_pa, :sweet_spot_pct, :avg_hit_angle, :max_exit_velo)
ON CONFLICT(season, player_id) DO UPDATE SET
    player_name    = excluded.player_name,
    bbe            = excluded.bbe,
    avg_exit_velo  = excluded.avg_exit_velo,
    ev50           = excluded.ev50,
    ev95_pct       = excluded.ev95_pct,
    barrel_pct     = excluded.barrel_pct,
    barrel_per_pa  = excluded.barrel_per_pa,
    sweet_spot_pct = excluded.sweet_spot_pct,
    avg_hit_angle  = excluded.avg_hit_angle,
    max_exit_velo  = excluded.max_exit_velo,
    fetched_at     = datetime('now')
"""

UPSERT_PITCHER = UPSERT_BATTER.replace(
    "statcast_batter_stats", "statcast_pitcher_stats"
)


def persist(con: sqlite3.Connection, rows: list[dict], table: str) -> int:
    sql = UPSERT_BATTER if table == "statcast_batter_stats" else UPSERT_PITCHER
    cur = con.cursor()
    cur.executemany(sql, rows)
    con.commit()
    return cur.rowcount


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Statcast leaderboard data via pybaseball")
    parser.add_argument(
        "--seasons", nargs="+", type=int,
        default=None,
        help="Seasons to fetch (default: current year + 2 prior)",
    )
    parser.add_argument("--min-bbe", type=int, default=25,
                        help="Minimum batted-ball events to qualify (default 25)")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()

    current_year = date.today().year
    seasons = args.seasons or [current_year - 2, current_year - 1, current_year]

    con = sqlite3.connect(args.db, timeout=60)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute(DDL_BATTER)
    con.execute(DDL_PITCHER)
    con.commit()

    for season in seasons:
        log.info("Fetching batter Statcast for %d (min_bbe=%d)…", season, args.min_bbe)
        try:
            batter_rows = fetch_batter_statcast(season, args.min_bbe)
            n = persist(con, batter_rows, "statcast_batter_stats")
            log.info("  batters: %d rows upserted", len(batter_rows))
        except Exception as exc:
            log.warning("  batter fetch failed for %d: %s", season, exc)

        log.info("Fetching pitcher Statcast for %d (min_bbe=%d)…", season, args.min_bbe)
        try:
            pitcher_rows = fetch_pitcher_statcast(season, args.min_bbe)
            n = persist(con, pitcher_rows, "statcast_pitcher_stats")
            log.info("  pitchers: %d rows upserted", len(pitcher_rows))
        except Exception as exc:
            log.warning("  pitcher fetch failed for %d: %s", season, exc)

    con.close()

    log.info("Done. Verify with:")
    log.info("  sqlite3 %s 'SELECT season, COUNT(*) FROM statcast_batter_stats GROUP BY season'", args.db)
    log.info("  sqlite3 %s 'SELECT season, COUNT(*) FROM statcast_pitcher_stats GROUP BY season'", args.db)


if __name__ == "__main__":
    main()
