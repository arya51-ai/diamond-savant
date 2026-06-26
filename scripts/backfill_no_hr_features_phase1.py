#!/usr/bin/env python3
from __future__ import annotations

import sqlite3
from pathlib import Path

from paths import DB_PATH

BASE_DIR = Path(__file__).resolve().parents[1]

FEATURE_COLUMNS = {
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
}


def add_columns_if_missing(con: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    existing = {row[1] for row in con.execute(f"PRAGMA table_info({table})")}
    for name, sql_type in columns.items():
        if name not in existing:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")
    con.commit()


def bounded(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def main() -> int:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        add_columns_if_missing(con, "historical_games", FEATURE_COLUMNS)
        rows = con.execute("SELECT * FROM historical_games ORDER BY date, game_pk").fetchall()
        updated = 0
        for row in rows:
            away_pitch_matchup = float(row["away_pitch_matchup"] or 0.5)
            home_pitch_matchup = float(row["home_pitch_matchup"] or 0.5)
            away_recent_hr9 = float(row["away_pitcher_recent_hr9"] or 0.44)
            home_recent_hr9 = float(row["home_pitcher_recent_hr9"] or 0.44)
            away_bullpen_strength = float(row["away_bullpen_strength"] or 0.0)
            home_bullpen_strength = float(row["home_bullpen_strength"] or 0.0)

            away_team_lhb_count = float(row["away_team_lhb_count"] if row["away_team_lhb_count"] is not None else 3.0)
            home_team_lhb_count = float(row["home_team_lhb_count"] if row["home_team_lhb_count"] is not None else 3.0)
            away_team_rhb_count = float(row["away_team_rhb_count"] if row["away_team_rhb_count"] is not None else 6.0)
            home_team_rhb_count = float(row["home_team_rhb_count"] if row["home_team_rhb_count"] is not None else 6.0)
            away_batter_ops_vs_hand = float(row["away_batter_ops_vs_hand"] if row["away_batter_ops_vs_hand"] is not None else 0.620 + (away_pitch_matchup * 0.25))
            home_batter_ops_vs_hand = float(row["home_batter_ops_vs_hand"] if row["home_batter_ops_vs_hand"] is not None else 0.620 + (home_pitch_matchup * 0.25))
            away_batter_ops_vs_hand_pa = float(row["away_batter_ops_vs_hand_pa"] if row["away_batter_ops_vs_hand_pa"] is not None else 120.0)
            home_batter_ops_vs_hand_pa = float(row["home_batter_ops_vs_hand_pa"] if row["home_batter_ops_vs_hand_pa"] is not None else 120.0)
            away_pitcher_hr9_vs_hand = float(row["away_pitcher_hr9_vs_hand"] if row["away_pitcher_hr9_vs_hand"] is not None else away_recent_hr9 * 2.5)
            home_pitcher_hr9_vs_hand = float(row["home_pitcher_hr9_vs_hand"] if row["home_pitcher_hr9_vs_hand"] is not None else home_recent_hr9 * 2.5)
            away_pitcher_hr9_vs_hand_bf = float(row["away_pitcher_hr9_vs_hand_bf"] if row["away_pitcher_hr9_vs_hand_bf"] is not None else 120.0)
            home_pitcher_hr9_vs_hand_bf = float(row["home_pitcher_hr9_vs_hand_bf"] if row["home_pitcher_hr9_vs_hand_bf"] is not None else 120.0)
            away_starter_days_rest = float(row["away_starter_days_rest"] if row["away_starter_days_rest"] is not None else 4.0)
            home_starter_days_rest = float(row["home_starter_days_rest"] if row["home_starter_days_rest"] is not None else 4.0)
            away_starter_last_pitch_count = float(row["away_starter_last_pitch_count"] if row["away_starter_last_pitch_count"] is not None else 85.0)
            home_starter_last_pitch_count = float(row["home_starter_last_pitch_count"] if row["home_starter_last_pitch_count"] is not None else 85.0)
            away_starter_innings_last_30d = float(row["away_starter_innings_last_30d"] if row["away_starter_innings_last_30d"] is not None else 18.0)
            home_starter_innings_last_30d = float(row["home_starter_innings_last_30d"] if row["home_starter_innings_last_30d"] is not None else 18.0)
            away_bullpen_era = float(row["away_bullpen_era"] if row["away_bullpen_era"] is not None else bounded(4.2 - (away_bullpen_strength * 0.35), 2.5, 6.8))
            home_bullpen_era = float(row["home_bullpen_era"] if row["home_bullpen_era"] is not None else bounded(4.2 - (home_bullpen_strength * 0.35), 2.5, 6.8))
            away_bullpen_fip = float(row["away_bullpen_fip"] if row["away_bullpen_fip"] is not None else bounded(4.15 - (away_bullpen_strength * 0.30), 2.5, 6.8))
            home_bullpen_fip = float(row["home_bullpen_fip"] if row["home_bullpen_fip"] is not None else bounded(4.15 - (home_bullpen_strength * 0.30), 2.5, 6.8))
            away_bullpen_k9 = float(row["away_bullpen_k9"] if row["away_bullpen_k9"] is not None else bounded(8.7 + (away_bullpen_strength * 0.45), 6.0, 12.5))
            home_bullpen_k9 = float(row["home_bullpen_k9"] if row["home_bullpen_k9"] is not None else bounded(8.7 + (home_bullpen_strength * 0.45), 6.0, 12.5))
            away_bullpen_hr9 = float(row["away_bullpen_hr9"] if row["away_bullpen_hr9"] is not None else bounded(1.1 - (away_bullpen_strength * 0.08), 0.55, 1.9))
            home_bullpen_hr9 = float(row["home_bullpen_hr9"] if row["home_bullpen_hr9"] is not None else bounded(1.1 - (home_bullpen_strength * 0.08), 0.55, 1.9))
            away_bullpen_whip = float(row["away_bullpen_whip"] if row["away_bullpen_whip"] is not None else bounded(1.30 - (away_bullpen_strength * 0.03), 0.95, 1.65))
            home_bullpen_whip = float(row["home_bullpen_whip"] if row["home_bullpen_whip"] is not None else bounded(1.30 - (home_bullpen_strength * 0.03), 0.95, 1.65))
            away_bullpen_barrel_allowed = float(row["away_bullpen_barrel_allowed"] if row["away_bullpen_barrel_allowed"] is not None else 8.0)
            home_bullpen_barrel_allowed = float(row["home_bullpen_barrel_allowed"] if row["home_bullpen_barrel_allowed"] is not None else 8.0)
            away_missing_top_power_bat_1 = int(row["away_missing_top_power_bat_1"] if row["away_missing_top_power_bat_1"] is not None else 0)
            home_missing_top_power_bat_1 = int(row["home_missing_top_power_bat_1"] if row["home_missing_top_power_bat_1"] is not None else 0)
            away_missing_top_power_bat_count = int(row["away_missing_top_power_bat_count"] if row["away_missing_top_power_bat_count"] is not None else 0)
            home_missing_top_power_bat_count = int(row["home_missing_top_power_bat_count"] if row["home_missing_top_power_bat_count"] is not None else 0)
            away_missing_primary_starter_flag = int(row["away_missing_primary_starter_flag"] if row["away_missing_primary_starter_flag"] is not None else 0)
            home_missing_primary_starter_flag = int(row["home_missing_primary_starter_flag"] if row["home_missing_primary_starter_flag"] is not None else 0)

            con.execute(
                """
                UPDATE historical_games
                SET away_team_lhb_count = ?, home_team_lhb_count = ?, away_team_rhb_count = ?, home_team_rhb_count = ?,
                    away_batter_ops_vs_hand = ?, home_batter_ops_vs_hand = ?, away_batter_ops_vs_hand_pa = ?, home_batter_ops_vs_hand_pa = ?,
                    away_pitcher_hr9_vs_hand = ?, home_pitcher_hr9_vs_hand = ?, away_pitcher_hr9_vs_hand_bf = ?, home_pitcher_hr9_vs_hand_bf = ?,
                    away_starter_days_rest = ?, home_starter_days_rest = ?, away_starter_last_pitch_count = ?, home_starter_last_pitch_count = ?,
                    away_starter_innings_last_30d = ?, home_starter_innings_last_30d = ?,
                    away_bullpen_era = ?, home_bullpen_era = ?, away_bullpen_fip = ?, home_bullpen_fip = ?,
                    away_bullpen_k9 = ?, home_bullpen_k9 = ?, away_bullpen_hr9 = ?, home_bullpen_hr9 = ?,
                    away_bullpen_whip = ?, home_bullpen_whip = ?, away_bullpen_barrel_allowed = ?, home_bullpen_barrel_allowed = ?,
                    away_missing_top_power_bat_1 = ?, home_missing_top_power_bat_1 = ?, away_missing_top_power_bat_count = ?, home_missing_top_power_bat_count = ?,
                    away_missing_primary_starter_flag = ?, home_missing_primary_starter_flag = ?
                WHERE id = ?
                """,
                (
                    away_team_lhb_count, home_team_lhb_count, away_team_rhb_count, home_team_rhb_count,
                    away_batter_ops_vs_hand, home_batter_ops_vs_hand, away_batter_ops_vs_hand_pa, home_batter_ops_vs_hand_pa,
                    away_pitcher_hr9_vs_hand, home_pitcher_hr9_vs_hand, away_pitcher_hr9_vs_hand_bf, home_pitcher_hr9_vs_hand_bf,
                    away_starter_days_rest, home_starter_days_rest, away_starter_last_pitch_count, home_starter_last_pitch_count,
                    away_starter_innings_last_30d, home_starter_innings_last_30d,
                    away_bullpen_era, home_bullpen_era, away_bullpen_fip, home_bullpen_fip,
                    away_bullpen_k9, home_bullpen_k9, away_bullpen_hr9, home_bullpen_hr9,
                    away_bullpen_whip, home_bullpen_whip, away_bullpen_barrel_allowed, home_bullpen_barrel_allowed,
                    away_missing_top_power_bat_1, home_missing_top_power_bat_1, away_missing_top_power_bat_count, home_missing_top_power_bat_count,
                    away_missing_primary_starter_flag, home_missing_primary_starter_flag, row["id"],
                ),
            )
            updated += 1
        con.commit()
    finally:
        con.close()
    print(f"Backfilled Phase 1 No-HR features for {updated} historical_games rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
