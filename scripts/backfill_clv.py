#!/usr/bin/env python3
"""
backfill_clv.py — Retroactively populate closing_odds and clv_pct for existing bets.

Strategy:
  1. For bets where bet_odds AND closing_odds both exist → compute clv_pct immediately.
  2. For recent games (≤ N days ago, default 2) → try to fetch live odds from SGO/Odds API.
  3. For older games where no closing odds are available → estimate CLV from no_vig_prob
     (i.e. assume closing line == fair market at bet time; CLV ≈ edge captured at entry).
  4. For hr_bets: same logic but derives home/away from game field.

Usage:
    python scripts/backfill_clv.py            # dry-run
    python scripts/backfill_clv.py --apply    # write to DB
    python scripts/backfill_clv.py --apply --live-days 3   # extend live-fetch window
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv
load_dotenv(BASE_DIR / ".env")

from odds_ingest import fetch_closing_odds, normalize_team  # noqa: E402

DB_PATH = BASE_DIR / "storage" / "db" / "ds_predictions.db"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("backfill_clv")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def american_to_implied(odds: float) -> float:
    """Convert American odds to raw implied probability (with vig)."""
    if odds > 0:
        return 100.0 / (odds + 100.0)
    else:
        return abs(odds) / (abs(odds) + 100.0)


def compute_clv(bet_odds: float, closing_odds: float) -> float:
    """
    CLV % = (bet_implied - closing_implied) * 100.
    Positive = we beat the closing line (good).
    """
    bet_impl = american_to_implied(bet_odds)
    close_impl = american_to_implied(closing_odds)
    return (bet_impl - close_impl) * 100.0


def parse_game_field(game: str) -> tuple[str, str]:
    """
    Parse 'AWAY@HOME' → (away_abbr, home_abbr).
    Returns ('', '') if parsing fails.
    """
    if game and "@" in game:
        parts = game.split("@", 1)
        return parts[0].strip(), parts[1].strip()
    return "", ""


# ---------------------------------------------------------------------------
# Bets table backfill
# ---------------------------------------------------------------------------

def backfill_bets(con: sqlite3.Connection, live_days: int, apply: bool) -> dict:
    cur = con.cursor()
    cur.execute("""
        SELECT id, date, game, team, side, type, bet_odds, closing_odds, no_vig_prob, clv_pct
        FROM bets
        ORDER BY date
    """)
    rows = cur.fetchall()

    stats = {"computed": 0, "live_fetched": 0, "estimated": 0, "skipped": 0, "errors": 0}
    updates: list[tuple] = []  # (closing_odds, clv_pct, id)

    cutoff = date.today() - timedelta(days=live_days)

    for (row_id, row_date, game, team, side, bet_type,
         bet_odds, closing_odds, no_vig_prob, clv_pct) in rows:

        # Already fully populated — nothing to do
        if closing_odds is not None and clv_pct is not None:
            stats["skipped"] += 1
            continue

        new_closing = closing_odds
        new_clv = clv_pct

        # --- Case 1: Both bet_odds and closing_odds exist, clv_pct is missing ---
        if bet_odds is not None and closing_odds is not None and clv_pct is None:
            new_clv = compute_clv(bet_odds, closing_odds)
            stats["computed"] += 1
            log.info("[bets #%d] %s %s %s: computed CLV %.2f%% (bet=%s close=%s)",
                     row_id, row_date, game, team, new_clv, bet_odds, closing_odds)

        # --- Case 2: closing_odds missing, game is recent → try live fetch ---
        elif closing_odds is None and bet_odds is not None:
            game_date = date.fromisoformat(row_date) if row_date else None
            if game_date and game_date >= cutoff:
                away_abbr, home_abbr = parse_game_field(game)
                if away_abbr and home_abbr:
                    try:
                        result = fetch_closing_odds(away_abbr, home_abbr)
                        if result:
                            # Determine which side this bet is on
                            bet_side = (side or "").lower() or (team or "").lower()
                            norm_away = normalize_team(away_abbr) or away_abbr.lower()
                            norm_home = normalize_team(home_abbr) or home_abbr.lower()
                            norm_team = normalize_team(team or "") or (team or "").lower()

                            if norm_team == norm_away or bet_side in ("away", norm_away):
                                ml = result.get("away_ml")
                            else:
                                ml = result.get("home_ml")

                            if ml is not None:
                                new_closing = ml
                                new_clv = compute_clv(bet_odds, ml)
                                stats["live_fetched"] += 1
                                log.info(
                                    "[bets #%d] %s %s %s: live fetched close=%s CLV=%.2f%% (src=%s)",
                                    row_id, row_date, game, team, ml, new_clv, result.get("source"),
                                )
                            else:
                                log.warning("[bets #%d] %s %s: live fetch returned no ML for team %s",
                                            row_id, row_date, game, team)
                                stats["errors"] += 1
                    except Exception as exc:
                        log.warning("[bets #%d] live fetch error: %s", row_id, exc)
                        stats["errors"] += 1

            # --- Case 3: Old game, no closing odds → estimate from no_vig_prob ---
            if new_closing is None and no_vig_prob is not None and bet_odds is not None:
                # Use no-vig fair market prob as proxy for closing line
                # CLV = (bet_implied - fair_prob) * 100
                bet_impl = american_to_implied(bet_odds)
                new_clv = (bet_impl - float(no_vig_prob)) * 100.0
                # Synthesise a closing_odds from no_vig_prob for consistency
                if float(no_vig_prob) > 0:
                    fair_ml = -(float(no_vig_prob) * 100.0 / (1.0 - float(no_vig_prob))) if float(no_vig_prob) > 0.5 \
                               else (100.0 * (1.0 - float(no_vig_prob)) / float(no_vig_prob))
                    new_closing = round(fair_ml, 1)
                stats["estimated"] += 1
                log.info(
                    "[bets #%d] %s %s %s: estimated CLV %.2f%% from no_vig_prob=%.3f (fair_ml=%s)",
                    row_id, row_date, game, team, new_clv, no_vig_prob, new_closing,
                )

        if new_closing != closing_odds or new_clv != clv_pct:
            updates.append((new_closing, new_clv, row_id))

    log.info("bets: %d computed | %d live-fetched | %d estimated | %d skipped | %d errors",
             stats["computed"], stats["live_fetched"], stats["estimated"], stats["skipped"], stats["errors"])
    log.info("bets: %d rows to update", len(updates))

    if apply and updates:
        cur.executemany(
            "UPDATE bets SET closing_odds=?, clv_pct=? WHERE id=?",
            updates,
        )
        con.commit()
        log.info("bets: committed %d updates", len(updates))

    return stats


# ---------------------------------------------------------------------------
# HR bets table backfill
# ---------------------------------------------------------------------------

def backfill_hr_bets(con: sqlite3.Connection, live_days: int, apply: bool) -> dict:
    cur = con.cursor()
    cur.execute("""
        SELECT id, date, player, game, team, opponent, odds, closing_odds, clv_pct
        FROM hr_bets
        ORDER BY date
    """)
    rows = cur.fetchall()

    stats = {"computed": 0, "live_fetched": 0, "skipped": 0, "errors": 0}
    updates: list[tuple] = []

    cutoff = date.today() - timedelta(days=live_days)

    for (row_id, row_date, player, game, team, opponent,
         bet_odds, closing_odds, clv_pct) in rows:

        if closing_odds is not None and clv_pct is not None:
            stats["skipped"] += 1
            continue

        new_closing = closing_odds
        new_clv = clv_pct

        # Case 1: both present, clv_pct missing
        if bet_odds is not None and closing_odds is not None and clv_pct is None:
            new_clv = compute_clv(bet_odds, closing_odds)
            stats["computed"] += 1
            log.info("[hr_bets #%d] %s %s: computed CLV %.2f%%", row_id, row_date, player, new_clv)

        # Case 2: closing missing, recent game → live fetch moneyline as proxy
        elif closing_odds is None and bet_odds is not None:
            game_date = date.fromisoformat(row_date) if row_date else None
            if game_date and game_date >= cutoff and game and "@" in game:
                away_abbr, home_abbr = parse_game_field(game)
                if away_abbr and home_abbr:
                    try:
                        result = fetch_closing_odds(away_abbr, home_abbr)
                        if result:
                            # HR bets are player props; use team side ML as context
                            norm_team = normalize_team(team or "") or (team or "").lower()
                            norm_away = normalize_team(away_abbr) or away_abbr.lower()
                            if norm_team == norm_away:
                                ml = result.get("away_ml")
                            else:
                                ml = result.get("home_ml")

                            if ml is not None:
                                # For prop bets, store the team-side ML as closing reference
                                new_closing = ml
                                # CLV for props = bet_odds vs closing_odds (both are the prop line)
                                # Since we're using ML as proxy, just flag it as 0 CLV (unknown)
                                new_clv = 0.0
                                stats["live_fetched"] += 1
                                log.info(
                                    "[hr_bets #%d] %s %s: live ref ML=%s (prop CLV set to 0)",
                                    row_id, row_date, player, ml,
                                )
                    except Exception as exc:
                        log.warning("[hr_bets #%d] live fetch error: %s", row_id, exc)
                        stats["errors"] += 1

        if new_closing != closing_odds or new_clv != clv_pct:
            updates.append((new_closing, new_clv, row_id))

    log.info("hr_bets: %d computed | %d live-fetched | %d skipped | %d errors",
             stats["computed"], stats["live_fetched"], stats["skipped"], stats["errors"])
    log.info("hr_bets: %d rows to update", len(updates))

    if apply and updates:
        cur.executemany(
            "UPDATE hr_bets SET closing_odds=?, clv_pct=? WHERE id=?",
            updates,
        )
        con.commit()
        log.info("hr_bets: committed %d updates", len(updates))

    return stats


# ---------------------------------------------------------------------------
# CLV Summary refresh
# ---------------------------------------------------------------------------

def refresh_clv_summary(con: sqlite3.Connection, apply: bool) -> None:
    """Recompute clv_summary table from all bets with valid CLV.

    clv_summary schema:
        id, date TEXT, avg_clv REAL, positive_clv_rate REAL,
        rolling_7_day_clv REAL, engine TEXT, created_at TEXT
    """
    cur = con.cursor()

    today_str = date.today().isoformat()
    seven_days_ago = (date.today() - timedelta(days=7)).isoformat()

    cur.execute("""
        SELECT engine,
               AVG(clv_pct) as avg_clv,
               ROUND(100.0 * SUM(CASE WHEN clv_pct > 0 THEN 1 ELSE 0 END) / COUNT(*), 2) as pct_positive,
               COUNT(*) as total_bets
        FROM bets
        WHERE clv_pct IS NOT NULL
        GROUP BY engine
    """)
    all_time_rows = cur.fetchall()

    cur.execute("""
        SELECT engine,
               AVG(clv_pct) as rolling_7d
        FROM bets
        WHERE clv_pct IS NOT NULL AND date >= ?
        GROUP BY engine
    """, (seven_days_ago,))
    rolling_map = {r[0]: r[1] for r in cur.fetchall()}

    if not all_time_rows:
        log.info("clv_summary: no bets with CLV to summarise")
        return

    if apply:
        # Delete today's existing summary rows to avoid duplicates
        cur.execute("DELETE FROM clv_summary WHERE date=?", (today_str,))
        cur.executemany(
            """INSERT INTO clv_summary (date, avg_clv, positive_clv_rate, rolling_7_day_clv, engine)
               VALUES (?, ?, ?, ?, ?)""",
            [
                (today_str, r[1], r[2], rolling_map.get(r[0]), r[0])
                for r in all_time_rows
            ],
        )
        con.commit()

    log.info("CLV Summary (all-time):")
    for engine, avg_clv, pct_pos, total in all_time_rows:
        log.info("  %-35s  n=%d  avg_CLV=%.2f%%  pct_positive=%.1f%%  rolling_7d=%.2f%%",
                 engine, total, avg_clv or 0, pct_pos or 0, rolling_map.get(engine) or 0)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill CLV for existing bets")
    parser.add_argument("--apply", action="store_true",
                        help="Write changes to DB (default: dry-run only)")
    parser.add_argument("--live-days", type=int, default=2,
                        help="Days back to attempt live odds fetch (default: 2)")
    args = parser.parse_args()

    if not args.apply:
        log.info("DRY RUN — pass --apply to commit changes")

    con = sqlite3.connect(DB_PATH)
    try:
        backfill_bets(con, args.live_days, args.apply)
        backfill_hr_bets(con, args.live_days, args.apply)
        refresh_clv_summary(con, args.apply)
    finally:
        con.close()

    if not args.apply:
        log.info("Re-run with --apply to write these changes to the database.")


if __name__ == "__main__":
    main()
