-- Migration 005: CLV tracking + lineup confirmation columns
-- Run: sqlite3 storage/db/ds_predictions.db < migrations/005_add_clv_and_lineup_columns.sql

-- hr_bets: add CLV columns (bets table already has them)
ALTER TABLE hr_bets ADD COLUMN closing_odds REAL;
ALTER TABLE hr_bets ADD COLUMN closing_implied_prob REAL;
ALTER TABLE hr_bets ADD COLUMN clv_pct REAL;
ALTER TABLE hr_bets ADD COLUMN closing_timestamp TEXT;

-- historical_games: track lineup source and game start time
ALTER TABLE historical_games ADD COLUMN lineup_source TEXT;
ALTER TABLE historical_games ADD COLUMN lineup_confirmed_at TEXT;
ALTER TABLE historical_games ADD COLUMN game_time TEXT;
ALTER TABLE historical_games ADD COLUMN clv_captured INTEGER DEFAULT 0;

-- CLV summary view (refreshed after each capture run)
CREATE TABLE IF NOT EXISTS clv_summary (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    engine        TEXT,
    date_range    TEXT,
    total_bets    INTEGER,
    avg_clv_pct   REAL,
    pct_positive  REAL,
    captured_at   TEXT DEFAULT (datetime('now'))
);
