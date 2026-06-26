from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from features import NO_HR_FEATURE_COLUMNS
from retrain_models import train_xgboost_artifact
from scripts.backfill_no_hr_features import FEATURE_COLUMNS, backfill_no_hr_features


def test_no_hr_feature_columns_exist_in_historical_games(tmp_path: Path) -> None:
    db_path = tmp_path / "no_hr.db"
    con = sqlite3.connect(db_path)
    try:
        con.execute(
            """
            CREATE TABLE historical_games (
                id INTEGER PRIMARY KEY,
                game_pk INTEGER,
                date TEXT,
                no_hr INTEGER,
                away_pitcher_barrel_allowed REAL,
                home_pitcher_barrel_allowed REAL,
                away_pitcher_whiff_rate_allowed REAL,
                home_pitcher_whiff_rate_allowed REAL,
                away_lineup_power REAL,
                home_lineup_power REAL,
                weather_boost REAL,
                park_factor_hand REAL,
                total_runs_line REAL,
                umpire_rating REAL,
                catcher_abs_score REAL,
                away_pitcher_hr_per_pa REAL,
                home_pitcher_hr_per_pa REAL
            )
            """
        )
        con.execute(
            """
            INSERT INTO historical_games (
                id, game_pk, date, no_hr, away_pitcher_barrel_allowed, home_pitcher_barrel_allowed,
                away_pitcher_whiff_rate_allowed, home_pitcher_whiff_rate_allowed,
                away_lineup_power, home_lineup_power, weather_boost, park_factor_hand,
                total_runs_line, umpire_rating, catcher_abs_score,
                away_pitcher_hr_per_pa, home_pitcher_hr_per_pa
            ) VALUES (1, 1001, '2026-03-30', 0, 0.4, 0.5, 0.55, 0.52, 0.48, 0.51, 0.44, 0.72, 0.68, 0.5, 0.5, 0.39, 0.41)
            """
        )
        con.commit()
    finally:
        con.close()

    updated = backfill_no_hr_features(db_path)
    assert updated == 1

    con = sqlite3.connect(db_path)
    try:
        columns = {row[1] for row in con.execute("PRAGMA table_info(historical_games)")}
        for feature in FEATURE_COLUMNS:
            assert feature in columns
        row = con.execute(
            "SELECT away_pitcher_flyball_rate, umpire_hr_rate, humidity FROM historical_games WHERE id = 1"
        ).fetchone()
        assert row is not None
        assert row[0] is not None
        assert row[1] is not None
        assert row[2] is not None
    finally:
        con.close()


def test_no_hr_training_candidate_runs_with_mock_data() -> None:
    rows = []
    for idx in range(30):
        row = {"date": f"2026-03-{(idx % 28) + 1:02d}", "no_hr": 1 if idx % 6 == 0 else 0}
        for feature_index, feature in enumerate(NO_HR_FEATURE_COLUMNS):
            base = ((idx + feature_index) % 10) / 10.0
            if row["no_hr"] == 1:
                base = max(0.0, base - 0.08)
            row[feature] = base
        rows.append(row)

    df = pd.DataFrame(rows)
    artifact = train_xgboost_artifact(
        df,
        feature_columns=NO_HR_FEATURE_COLUMNS,
        target_column="no_hr",
        neutral_defaults=set(),
        model_name="no_hr",
    )
    assert artifact["model"] is not None
    assert artifact["calibration_curve"]
    assert "auc" in artifact["metrics"]
