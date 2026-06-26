#!/usr/bin/env python3
from __future__ import annotations

import pickle
import sqlite3
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

from features import ML_FEATURE_COLUMNS, ML_NEUTRAL_DEFAULTS, normalize_training_dataframe
from paths import DB_PATH

MODEL_PATH = Path("ds_trained_model.pkl")
FEATURE_COLUMNS = ML_FEATURE_COLUMNS


def load_training_data() -> pd.DataFrame:
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        f"""
        SELECT
            game_pk,
            date,
            result_home_win,
            {", ".join(FEATURE_COLUMNS)}
        FROM historical_games
        WHERE result_home_win IS NOT NULL
        ORDER BY date, game_pk
        """,
        con,
    )
    con.close()
    return normalize_training_dataframe(df, FEATURE_COLUMNS, ML_NEUTRAL_DEFAULTS)


def train_model(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS].fillna(0.0)
    y = df["result_home_win"].astype(int)

    model = LogisticRegression(max_iter=2000)
    model.fit(X, y)
    acc = model.score(X, y)

    artifact = {
        "model": model,
        "feature_names": FEATURE_COLUMNS,
        "training_rows": len(df),
        "accuracy": acc,
    }
    with MODEL_PATH.open("wb") as fh:
        pickle.dump(artifact, fh)

    print("\n📊 MODEL RESULTS")
    print(f"Rows: {len(df)}")
    print(f"Features: {len(FEATURE_COLUMNS)}")
    print(f"Train accuracy: {acc:.3f}")
    print(f"Saved: {MODEL_PATH.resolve()}")

    return artifact


def main():
    print("💎 Diamond Savant — ML Trainer\n")

    df = load_training_data()

    if df.empty:
        print("❌ No historical feature data found.")
        print("Run the betting engine across completed games first so `historical_games` fills up.")
        return

    print(f"✅ Loaded {len(df)} historical games")
    train_model(df)


if __name__ == "__main__":
    main()
