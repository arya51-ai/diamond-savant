#!/usr/bin/env python3
"""
backfill_pitcher_names.py
--------------------------
One-time script: populate home_sp / away_sp in historical_games for all
rows that currently have NULL pitcher names.

Strategy: batch by calendar month → one statsapi.schedule() call per month
(~36 calls for 3 seasons) instead of one boxscore call per game (~15 k calls).

For completed games, statsapi returns the actual starting pitcher in the
home_probable_pitcher / away_probable_pitcher fields.

Usage:
    python3 backfill_pitcher_names.py
    python3 backfill_pitcher_names.py --dry-run
"""
from __future__ import annotations

import argparse
import sqlite3
import time
import unicodedata
from datetime import date, timedelta
from pathlib import Path

try:
    import statsapi
except ImportError:
    raise SystemExit("mlb-statsapi not installed: pip install mlb-statsapi")

DB_PATH = Path(__file__).parent / "storage/db/ds_predictions.db"


def _strip_accents(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s)
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


def _month_ranges(start: date, end: date):
    """Yield (month_start, month_end) pairs covering start..end."""
    cur = start.replace(day=1)
    while cur <= end:
        # last day of month
        if cur.month == 12:
            nxt = cur.replace(year=cur.year + 1, month=1, day=1)
        else:
            nxt = cur.replace(month=cur.month + 1, day=1)
        month_end = nxt - timedelta(days=1)
        yield cur, min(month_end, end)
        cur = nxt


def run(dry_run: bool = False) -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    # Build a set of game_pks that still need pitcher names
    rows = conn.execute(
        "SELECT game_pk, date FROM historical_games WHERE home_sp IS NULL OR away_sp IS NULL"
    ).fetchall()

    if not rows:
        print("Nothing to backfill — all rows already have pitcher names.")
        conn.close()
        return

    # Group game_pks by date for quick lookup
    dates_needing = sorted({r["date"] for r in rows})
    print(f"Dates needing backfill: {len(dates_needing)}  ({dates_needing[0]} → {dates_needing[-1]})")

    start_d = date.fromisoformat(dates_needing[0])
    end_d   = date.fromisoformat(dates_needing[-1])

    # Map game_pk → (home_sp, away_sp) gathered from statsapi
    sp_map: dict[str, tuple[str, str]] = {}

    for month_start, month_end in _month_ranges(start_d, end_d):
        ms = month_start.isoformat()
        me = month_end.isoformat()
        print(f"  Fetching schedule {ms} → {me} …", end=" ", flush=True)
        try:
            games = statsapi.schedule(start_date=ms, end_date=me)
        except Exception as exc:
            print(f"ERROR: {exc}")
            time.sleep(1)
            continue

        found = 0
        for g in games:
            pk = str(g.get("game_id", ""))
            if not pk:
                continue
            home_sp = g.get("home_probable_pitcher", "") or ""
            away_sp = g.get("away_probable_pitcher", "") or ""
            if home_sp or away_sp:
                sp_map[pk] = (home_sp, away_sp)
                found += 1

        print(f"{found} games with pitcher data")
        time.sleep(0.15)   # be polite to the API

    # Write to DB
    updated = 0
    for pk_str, (home_sp, away_sp) in sp_map.items():
        if dry_run:
            updated += 1
            continue
        conn.execute(
            """
            UPDATE historical_games
            SET home_sp = COALESCE(NULLIF(?, ''), home_sp),
                away_sp = COALESCE(NULLIF(?, ''), away_sp)
            WHERE game_pk = ?
              AND (home_sp IS NULL OR away_sp IS NULL)
            """,
            (home_sp, away_sp, pk_str),
        )
        updated += conn.execute(
            "SELECT changes()"
        ).fetchone()[0]  # type: ignore[index]

    if not dry_run:
        conn.commit()

    conn.close()

    total = conn.execute if dry_run else None  # already closed
    print(f"\n{'DRY RUN — ' if dry_run else ''}Updated {updated} rows in historical_games.")

    # Quick sanity check
    if not dry_run:
        conn2 = sqlite3.connect(DB_PATH)
        null_remaining = conn2.execute(
            "SELECT COUNT(*) FROM historical_games WHERE home_sp IS NULL"
        ).fetchone()[0]
        total_rows = conn2.execute("SELECT COUNT(*) FROM historical_games").fetchone()[0]
        conn2.close()
        filled = total_rows - null_remaining
        pct = filled / total_rows * 100 if total_rows else 0
        print(f"Coverage: {filled}/{total_rows} rows ({pct:.1f}%) now have pitcher names")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    run(dry_run=args.dry_run)
