"""
grade_and_learn.py
------------------
Bidirectional learning engine.

Backward learning:
    Grades all ungraded predictions against actual MLB game results via
    mlb-statsapi, writes outcome columns back to the predictions table, and
    appends completed game rows to historical_games.

Forward learning (triggered automatically after grading):
    Once enough new graded rows accumulate, retriggers retrain_models_v2.py
    so the models continuously improve.

Usage:
    python grade_and_learn.py              # grade yesterday + trigger retrain
    python grade_and_learn.py --date 2026-04-01
    python grade_and_learn.py --no-retrain
    python grade_and_learn.py --since 2026-03-01   # batch-grade a range
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

try:
    import statsapi  # pip install mlb-statsapi
    HAS_STATSAPI = True
except ImportError:
    HAS_STATSAPI = False
    logging.warning("mlb-statsapi not installed — install with: pip install mlb-statsapi")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
DB_PATH  = BASE_DIR / "storage/db/ds_predictions.db"
RETRAIN_SCRIPT = BASE_DIR / "retrain_models_v2.py"

# Retrain when at least this many new graded rows have accumulated
RETRAIN_THRESHOLD = 5


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _get_ungraded_dates() -> list[str]:
    """Return distinct prediction_dates that have at least one ungraded prediction."""
    with _conn() as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT prediction_date
            FROM predictions
            WHERE (actual_result IS NULL OR actual_result = '')
              AND prediction_date < date('now')
            ORDER BY prediction_date
            """
        ).fetchall()
    return [r["prediction_date"] for r in rows]


# ---------------------------------------------------------------------------
# MLB StatsAPI fetching
# ---------------------------------------------------------------------------

def _fetch_game_results(game_date: str) -> dict[str, Any]:
    """
    Returns {game_pk: {home_team, away_team, home_score, away_score,
                        winning_pitcher, losing_pitcher, save_pitcher,
                        nrfi (bool), game_over (bool)}}
    """
    if not HAS_STATSAPI:
        return {}

    results: dict[str, Any] = {}
    try:
        sched = statsapi.schedule(start_date=game_date, end_date=game_date)
    except Exception as exc:
        logger.warning("StatsAPI schedule fetch failed for %s: %s", game_date, exc)
        return {}

    for g in sched:
        if g.get("status") != "Final":
            continue
        pk = str(g["game_id"])
        home_score = g.get("home_score", 0) or 0
        away_score = g.get("away_score", 0) or 0
        results[pk] = {
            "home_team":         g.get("home_name", ""),
            "away_team":         g.get("away_name", ""),
            "home_score":        home_score,
            "away_score":        away_score,
            "result_home_win":   1 if home_score > away_score else 0,
            "game_over":         True,
            "hr_count":          0,
            "no_hr":             0,
        }

        # Single boxscore fetch — covers NRFI, pitcher decisions, and HR totals
        try:
            box = statsapi.boxscore_data(g["game_id"])

            # NRFI (first-inning runs)
            innings = box.get("linescore", {}).get("innings", [])
            if innings:
                first = innings[0]
                runs_1st = (first.get("away", {}).get("runs") or 0) + \
                           (first.get("home", {}).get("runs") or 0)
                results[pk]["nrfi"] = runs_1st == 0

            # Winning/losing/save pitcher
            decisions = box.get("decisions", {})
            results[pk]["winning_pitcher"] = decisions.get("winner", {}).get("fullName", "")
            results[pk]["losing_pitcher"]  = decisions.get("loser",  {}).get("fullName", "")
            results[pk]["save_pitcher"]    = decisions.get("save",   {}).get("fullName", "")

            # HR totals — needed for no_hr model training
            away_hr = int(box.get("away", {}).get("teamStats", {}).get("batting", {}).get("homeRuns", 0) or 0)
            home_hr = int(box.get("home", {}).get("teamStats", {}).get("batting", {}).get("homeRuns", 0) or 0)
            results[pk]["hr_count"] = away_hr + home_hr
            results[pk]["no_hr"]    = 1 if results[pk]["hr_count"] == 0 else 0

            # Actual starting pitchers (first pitcher listed for each side)
            for side in ("home", "away"):
                side_data = box.get(side, {})
                pitchers  = side_data.get("pitchers", [])
                players   = side_data.get("players", {})
                sp_name   = ""
                if pitchers:
                    sp_id  = pitchers[0]
                    sp_key = f"ID{sp_id}"
                    player = players.get(sp_key, {})
                    sp_name = (
                        player.get("person", {}).get("fullName", "")
                        or player.get("fullName", "")
                    )
                results[pk][f"{side}_sp"] = sp_name

        except Exception as exc:
            logger.debug("Boxscore fetch failed for game %s: %s", pk, exc)

    return results


def _fetch_player_stats(game_date: str) -> dict[str, dict[str, Any]]:
    """
    Returns {player_full_name: {hits, hr, rbi, k (strikeouts as batter), tb}}
    for every player with plate appearances on game_date.
    """
    if not HAS_STATSAPI:
        return {}

    player_stats: dict[str, dict[str, Any]] = {}
    try:
        sched = statsapi.schedule(start_date=game_date, end_date=game_date)
    except Exception as exc:
        logger.warning("StatsAPI player schedule failed for %s: %s", game_date, exc)
        return {}

    for g in sched:
        if g.get("status") != "Final":
            continue
        try:
            box = statsapi.boxscore_data(g["game_id"])
        except Exception:
            continue

        for side in ("away", "home"):
            batters = box.get(side, {}).get("batters", [])
            players_dict = box.get(side, {}).get("players", {})
            for pid in batters:
                p = players_dict.get(f"ID{pid}", {})
                name = p.get("person", {}).get("fullName", "")
                stats = p.get("stats", {}).get("batting", {})
                if not name or not stats:
                    continue
                player_stats[name] = {
                    "hits": int(stats.get("hits", 0)),
                    "hr":   int(stats.get("homeRuns", 0)),
                    "rbi":  int(stats.get("rbi", 0)),
                    "k":    int(stats.get("strikeOuts", 0)),
                    "tb":   int(stats.get("totalBases", 0)),
                    "ab":   int(stats.get("atBats", 0)),
                }

        # Pitchers (Ks thrown)
        for side in ("away", "home"):
            pitchers = box.get(side, {}).get("pitchers", [])
            players_dict = box.get(side, {}).get("players", {})
            for pid in pitchers:
                p = players_dict.get(f"ID{pid}", {})
                name = p.get("person", {}).get("fullName", "")
                stats = p.get("stats", {}).get("pitching", {})
                if not name or not stats:
                    continue
                if name not in player_stats:
                    player_stats[name] = {}
                player_stats[name]["pitcher_k"] = int(stats.get("strikeOuts", 0))
                player_stats[name]["ip"] = stats.get("inningsPitched", "0.0")

    return player_stats


# ---------------------------------------------------------------------------
# Grading logic
# ---------------------------------------------------------------------------

def grade_all_pending(target_date: str | None = None, no_retrain: bool = False) -> int:
    """
    Grade all ungraded predictions for target_date (or all pending dates).
    Returns number of rows graded.
    """
    dates = [target_date] if target_date else _get_ungraded_dates()
    if not dates:
        logger.info("No ungraded predictions found.")
        return 0

    total_graded = 0
    for d in dates:
        logger.info("Grading predictions for %s …", d)
        game_results = _fetch_game_results(d)
        player_stats = _fetch_player_stats(d)

        if not game_results and not player_stats:
            logger.warning("No final game data for %s — skipping", d)
            continue

        graded = _grade_date(d, game_results, player_stats)
        total_graded += graded
        logger.info("Graded %d predictions for %s", graded, d)

        # Append completed games to historical_games
        if game_results:
            _update_historical_games(d, game_results, player_stats)

    if total_graded >= RETRAIN_THRESHOLD and not no_retrain:
        trigger_retrain()

    return total_graded


def _grade_date(
    game_date: str,
    game_results: dict[str, Any],
    player_stats: dict[str, dict[str, Any]],
) -> int:
    """Write actual outcomes back into predictions rows."""
    try:
        with _conn() as conn:
            # Support both 'prediction_date' (legacy) and 'date' (current schema)
            cols = {r[1] for r in conn.execute("PRAGMA table_info(predictions)").fetchall()}
            date_col = "prediction_date" if "prediction_date" in cols else "date"
            if "actual_result" not in cols:
                # Current predictions schema doesn't store player prop grading columns
                logger.debug("predictions table has no actual_result column — skipping prop grading")
                return 0
            rows = conn.execute(
                f"SELECT rowid, * FROM predictions WHERE {date_col} = ? AND (actual_result IS NULL OR actual_result = '')",
                (game_date,),
            ).fetchall()
    except Exception as exc:
        logger.debug("_grade_date query failed for %s: %s", game_date, exc)
        return 0

    graded = 0
    with _conn() as conn:
        for row in rows:
            prop_type = (row["prop_type"] or "").lower()
            player    = row["player_name"] or ""
            pstats    = player_stats.get(player, {})

            actual: int | None = None
            correct: int | None = None
            predicted = row["prediction"]

            if prop_type == "hr":
                actual  = pstats.get("hr")
                correct = int(actual >= 1) if actual is not None else None
            elif prop_type == "hits":
                line    = float(row["line"] or 0.5)
                actual  = pstats.get("hits")
                correct = int(actual > line) if actual is not None else None
            elif prop_type in ("k", "strikeouts"):
                # Could be batter K or pitcher K
                actual  = pstats.get("pitcher_k") or pstats.get("k")
                line    = float(row["line"] or 4.5)
                correct = int(actual > line) if actual is not None else None
            elif prop_type == "rbi":
                line    = float(row["line"] or 0.5)
                actual  = pstats.get("rbi")
                correct = int(actual > line) if actual is not None else None
            elif prop_type == "nrfi":
                # Match game by team name
                nrfi_val = None
                for _pk, gr in game_results.items():
                    teams = {gr.get("home_team", "").lower(), gr.get("away_team", "").lower()}
                    team_check = (row["team"] or "").lower()
                    if team_check and any(team_check in t for t in teams):
                        nrfi_val = gr.get("nrfi")
                        break
                actual  = int(nrfi_val) if nrfi_val is not None else None
                correct = int(int(predicted or 0) == actual) if actual is not None else None

            if actual is None:
                continue

            conn.execute(
                """
                UPDATE predictions
                SET actual_result = ?,
                    was_correct   = ?,
                    graded_at     = datetime('now')
                WHERE rowid = ?
                """,
                (actual, correct, row["rowid"]),
            )
            graded += 1
        conn.commit()

    return graded


# ---------------------------------------------------------------------------
# historical_games update
# ---------------------------------------------------------------------------

def _update_historical_games(
    game_date: str,
    game_results: dict[str, Any],
    player_stats: dict[str, dict[str, Any]],
) -> None:
    """Upsert completed game outcome columns into historical_games.

    For rows that already exist (written by the prediction pipeline) we UPDATE
    the outcome columns only (result_home_win, hr_count, no_hr).  For games
    that Diamond Savant never predicted we INSERT a sparse row — the retrain
    script will median-fill the NULL feature columns automatically.
    """
    with _conn() as conn:
        for pk, gr in game_results.items():
            existing = conn.execute(
                "SELECT rowid FROM historical_games WHERE game_pk = ?", (pk,)
            ).fetchone()

            result_home_win = gr.get("result_home_win", 0)
            hr_count        = gr.get("hr_count", 0)
            no_hr           = gr.get("no_hr", 1 if hr_count == 0 else 0)

            home_sp = gr.get("home_sp") or ""
            away_sp = gr.get("away_sp") or ""

            if existing:
                # Update outcome columns + pitcher names
                conn.execute(
                    """
                    UPDATE historical_games
                    SET result_home_win = ?,
                        hr_count        = ?,
                        no_hr           = ?,
                        home_sp         = COALESCE(NULLIF(?, ''), home_sp),
                        away_sp         = COALESCE(NULLIF(?, ''), away_sp)
                    WHERE game_pk = ?
                    """,
                    (result_home_win, hr_count, no_hr, home_sp, away_sp, pk),
                )
            else:
                # Insert sparse row: only populate what we have from the API.
                # All other 100+ feature columns remain NULL and will be
                # median-filled by _prepare_features() during retrain.
                conn.execute(
                    """
                    INSERT OR IGNORE INTO historical_games
                        (game_pk, date, home_team, away_team,
                         result_home_win, hr_count, no_hr, home_sp, away_sp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pk, game_date,
                        gr.get("home_team"), gr.get("away_team"),
                        result_home_win, hr_count, no_hr, home_sp, away_sp,
                    ),
                )
        conn.commit()
    logger.info("historical_games updated for %s (%d games)", game_date, len(game_results))


# ---------------------------------------------------------------------------
# Retrain trigger
# ---------------------------------------------------------------------------

def trigger_retrain() -> None:
    if not RETRAIN_SCRIPT.exists():
        logger.warning("retrain_models_v2.py not found — skipping retrain")
        return
    logger.info("Triggering retrain via retrain_models_v2.py …")
    try:
        subprocess.run(
            [sys.executable, str(RETRAIN_SCRIPT), "--all"],
            check=True,
            timeout=600,
        )
        logger.info("Retrain complete.")
    except subprocess.CalledProcessError as exc:
        logger.error("Retrain failed (exit %d)", exc.returncode)
    except subprocess.TimeoutExpired:
        logger.error("Retrain timed out after 10 minutes")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Grade predictions and trigger forward learning")
    p.add_argument("--date",       default=None, help="Grade specific date (YYYY-MM-DD); default: all pending")
    p.add_argument("--since",      default=None, help="Grade all dates from YYYY-MM-DD to yesterday")
    p.add_argument("--no-retrain", action="store_true", help="Skip retrain even if threshold met")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.since:
        start = date.fromisoformat(args.since)
        yesterday = date.today() - timedelta(days=1)
        d = start
        total = 0
        while d <= yesterday:
            total += grade_all_pending(d.isoformat(), no_retrain=True)
            d += timedelta(days=1)
        logger.info("Batch grading complete: %d total predictions graded", total)
        if total >= RETRAIN_THRESHOLD and not args.no_retrain:
            trigger_retrain()
    else:
        n = grade_all_pending(args.date, no_retrain=args.no_retrain)
        logger.info("Done. %d predictions graded.", n)
