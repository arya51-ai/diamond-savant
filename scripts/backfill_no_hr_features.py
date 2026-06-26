#!/usr/bin/env python3
from __future__ import annotations

import sqlite3
from pathlib import Path

from paths import DB_PATH

BASE_DIR = Path(__file__).resolve().parents[1]


FEATURE_COLUMNS = {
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
    "away_lineup_power_rolling": "REAL",
    "home_lineup_power_rolling": "REAL",
    "umpire_hr_rate": "REAL",
    "catcher_hr_suppression": "REAL",
    "wind_speed_out": "REAL",
    "temperature_f": "REAL",
    "humidity": "REAL",
    "precipitation": "REAL",
    "game_temperature": "REAL",
    "is_night_game": "INTEGER",
    "is_dome": "REAL",
    "is_playoff": "REAL",
}


def add_columns_if_missing(con: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    existing = {row[1] for row in con.execute(f"PRAGMA table_info({table})")}
    for name, sql_type in columns.items():
        if name not in existing:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")
    con.commit()


def bounded(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def bounded_percent(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def backfill_no_hr_features(db_path: Path = DB_PATH) -> int:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        add_columns_if_missing(con, "historical_games", FEATURE_COLUMNS)
        rows = con.execute("SELECT * FROM historical_games ORDER BY date, game_pk").fetchall()
        updated = 0
        for row in rows:
            away_barrel = float(row["away_pitcher_barrel_allowed"] or 0.40)
            home_barrel = float(row["home_pitcher_barrel_allowed"] or 0.40)
            away_whiff = float(row["away_pitcher_whiff_rate_allowed"] or 0.50)
            home_whiff = float(row["home_pitcher_whiff_rate_allowed"] or 0.50)
            away_lineup_power = float(row["away_lineup_power"] or 0.50)
            home_lineup_power = float(row["home_lineup_power"] or 0.50)
            weather_boost = float(row["weather_boost"] or 0.50)
            park = float(row["park_factor_hand"] or 0.72)
            total_runs_line = float(row["total_runs_line"] or 0.70)
            umpire_rating = float(row["umpire_rating"] or 0.50)
            catcher_abs_score = float(row["catcher_abs_score"] or 0.50)

            away_fb = bounded(row["away_pitcher_flyball_rate"] if row["away_pitcher_flyball_rate"] is not None else 0.28 + (away_barrel * 0.35))
            home_fb = bounded(row["home_pitcher_flyball_rate"] if row["home_pitcher_flyball_rate"] is not None else 0.28 + (home_barrel * 0.35))
            away_k = bounded(row["away_pitcher_kpct"] if row["away_pitcher_kpct"] is not None else away_whiff)
            home_k = bounded(row["home_pitcher_kpct"] if row["home_pitcher_kpct"] is not None else home_whiff)
            away_team_k = bounded(row["away_team_kpct"] if row["away_team_kpct"] is not None else 0.18 + (away_lineup_power * 0.10))
            home_team_k = bounded(row["home_team_kpct"] if row["home_team_kpct"] is not None else 0.18 + (home_lineup_power * 0.10))
            away_team_hr_pa = bounded(row["away_team_hr_per_pa"] if row["away_team_hr_per_pa"] is not None else away_lineup_power * 0.75)
            home_team_hr_pa = bounded(row["home_team_hr_per_pa"] if row["home_team_hr_per_pa"] is not None else home_lineup_power * 0.75)
            away_team_hr_allowed = bounded(row["away_team_hr_allowed_per_pa"] if row["away_team_hr_allowed_per_pa"] is not None else float(row["away_pitcher_hr_per_pa"] or 0.40))
            home_team_hr_allowed = bounded(row["home_team_hr_allowed_per_pa"] if row["home_team_hr_allowed_per_pa"] is not None else float(row["home_pitcher_hr_per_pa"] or 0.40))
            away_recent_hr9 = bounded(row["away_pitcher_recent_hr9"] if row["away_pitcher_recent_hr9"] is not None else float(row["away_pitcher_hr_per_pa"] or 0.40))
            home_recent_hr9 = bounded(row["home_pitcher_recent_hr9"] if row["home_pitcher_recent_hr9"] is not None else float(row["home_pitcher_hr_per_pa"] or 0.40))
            away_power_rolling = bounded(row["away_lineup_power_rolling"] if row["away_lineup_power_rolling"] is not None else away_lineup_power)
            home_power_rolling = bounded(row["home_lineup_power_rolling"] if row["home_lineup_power_rolling"] is not None else home_lineup_power)
            umpire_hr_rate = bounded(row["umpire_hr_rate"] if row["umpire_hr_rate"] is not None else 0.35 + ((umpire_rating - 0.5) * 0.25))
            catcher_suppression = bounded(row["catcher_hr_suppression"] if row["catcher_hr_suppression"] is not None else 0.55 + ((catcher_abs_score - 0.5) * 0.25))
            wind_speed_out = bounded(row["wind_speed_out"] if row["wind_speed_out"] is not None else weather_boost * 0.85)
            temperature_f = bounded(row["temperature_f"] if row["temperature_f"] is not None else weather_boost)
            humidity_value = row["humidity"]
            if humidity_value is None:
                humidity = 50.0
            else:
                humidity = float(humidity_value)
                if humidity <= 1.0:
                    humidity *= 100.0
                humidity = bounded_percent(humidity)
            precipitation = bounded(row["precipitation"] if row["precipitation"] is not None else 0.0)
            game_temperature = bounded(row["game_temperature"] if row["game_temperature"] is not None else temperature_f)
            is_night_game = bounded(row["is_night_game"] if row["is_night_game"] is not None else 0.5)
            is_dome = bounded(row["is_dome"] if row["is_dome"] is not None else (1.0 if park < 0.70 else 0.0))
            is_playoff = bounded(row["is_playoff"] if row["is_playoff"] is not None else 0.0)

            con.execute(
                """
                UPDATE historical_games
                SET away_pitcher_flyball_rate = ?, home_pitcher_flyball_rate = ?,
                    away_pitcher_kpct = ?, home_pitcher_kpct = ?,
                    away_team_kpct = ?, home_team_kpct = ?,
                    away_team_hr_per_pa = ?, home_team_hr_per_pa = ?,
                    away_team_hr_allowed_per_pa = ?, home_team_hr_allowed_per_pa = ?,
                    away_pitcher_recent_hr9 = ?, home_pitcher_recent_hr9 = ?,
                    away_lineup_power_rolling = ?, home_lineup_power_rolling = ?,
                    umpire_hr_rate = ?, catcher_hr_suppression = ?,
                    wind_speed_out = ?, temperature_f = ?, humidity = ?, precipitation = ?,
                    game_temperature = ?, is_night_game = ?, is_dome = ?, is_playoff = ?
                WHERE id = ?
                """,
                (
                    away_fb, home_fb, away_k, home_k, away_team_k, home_team_k,
                    away_team_hr_pa, home_team_hr_pa, away_team_hr_allowed, home_team_hr_allowed,
                    away_recent_hr9, home_recent_hr9, away_power_rolling, home_power_rolling,
                    umpire_hr_rate, catcher_suppression, wind_speed_out, temperature_f, humidity,
                    precipitation, game_temperature, is_night_game, is_dome, is_playoff, row["id"],
                ),
            )
            updated += 1
        con.commit()
    finally:
        con.close()
    return updated


def main() -> int:
    updated = backfill_no_hr_features(DB_PATH)
    print(f"Backfilled No-HR features for {updated} historical_games rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
