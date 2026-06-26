#!/usr/bin/env python3
"""
grade_historical_props.py — Grade K, RBI, and HR prop predictions using StatsAPI
box scores, then rebuild the training datasets with real outcomes.

Usage:
    python scripts/grade_historical_props.py              # grade all ungraded predictions
    python scripts/grade_historical_props.py --rebuild    # also rebuild CSV datasets
    python scripts/grade_historical_props.py --date 2026-03-29  # specific date only
    python scripts/grade_historical_props.py --dry-run    # show what would be graded
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import statsapi

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

DB_PATH      = BASE_DIR / "storage" / "db" / "ds_predictions.db"
DATASET_DIR  = BASE_DIR / "storage" / "datasets"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("grade_props")


# ─────────────────────────────────────────────────────────────────────────────
# StatsAPI helpers
# ─────────────────────────────────────────────────────────────────────────────

_BOXSCORE_CACHE: dict[int, dict] = {}
_SCHEDULE_CACHE: dict[str, list[dict]] = {}


def get_boxscore(game_pk: int) -> dict | None:
    if game_pk in _BOXSCORE_CACHE:
        return _BOXSCORE_CACHE[game_pk]
    try:
        box = statsapi.boxscore_data(game_pk)
        _BOXSCORE_CACHE[game_pk] = box
        return box
    except Exception as exc:
        log.warning("boxscore fetch failed for game_pk=%s: %s", game_pk, exc)
        return None


def get_games_on_date(date_str: str) -> list[dict]:
    """Returns list of {game_id, away_name, home_name, status} for a date."""
    if date_str in _SCHEDULE_CACHE:
        return _SCHEDULE_CACHE[date_str]
    try:
        sched = statsapi.schedule(start_date=date_str, end_date=date_str)
        _SCHEDULE_CACHE[date_str] = sched
        return sched
    except Exception as exc:
        log.warning("schedule fetch failed for %s: %s", date_str, exc)
        return []


def _name_matches(name_a: str, name_b: str) -> bool:
    """Fuzzy last-name match: 'Max Fried' matches 'Fried' or 'M. Fried'."""
    a = name_a.lower().strip()
    b = name_b.lower().strip()
    if not a or not b:
        return False
    if a == b:
        return True
    # Check if last name matches
    a_last = a.split()[-1]
    b_last = b.split()[-1]
    if a_last == b_last and len(a_last) > 3:
        return True
    # Partial containment for short displays like "Alvarez" vs "Yordan Alvarez"
    return a_last in b or b_last in a


def find_pitcher_stats(box: dict, pitcher_name: str) -> dict | None:
    """Find a pitcher's line in a boxscore by name. Returns pitcher row or None."""
    for side in ("awayPitchers", "homePitchers"):
        for p in box.get(side, []):
            if _name_matches(pitcher_name, p.get("name", "")):
                return p
    return None


def find_batter_stats(box: dict, player_name: str) -> dict | None:
    """Find a batter's line in a boxscore by name. Returns batter row or None."""
    for side in ("awayBatters", "homeBatters"):
        for b in box.get(side, []):
            if _name_matches(player_name, b.get("name", "")):
                return b
    return None


def find_batter_in_any_game(date_str: str, player_name: str) -> dict | None:
    """Search all games on a date for a batter. Used for HR props lacking game_pk."""
    games = get_games_on_date(date_str)
    for game in games:
        gp = game.get("game_id")
        if not gp:
            continue
        box = get_boxscore(gp)
        if not box:
            continue
        row = find_batter_stats(box, player_name)
        if row is not None:
            return row
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Grading logic
# ─────────────────────────────────────────────────────────────────────────────

def _safe_int(val) -> int:
    try:
        return int(val or 0)
    except (ValueError, TypeError):
        return 0


def grade_k_prediction(pred: sqlite3.Row) -> tuple[int | None, str]:
    """Grade a K (strikeout) prediction. Returns (correct 0/1, note)."""
    game_pk = pred["game_pk"]
    if not game_pk:
        return None, "no game_pk"

    # Pitcher name from title: "Max Fried Strikeouts" → "Max Fried"
    title = pred["title"] or ""
    pitcher_name = title.replace(" Strikeouts", "").strip()
    if not pitcher_name or pitcher_name == "None":
        # Try to get from detail JSON
        try:
            d = json.loads(pred["detail"] or "{}")
            pitcher_name = d.get("pitcher") or ""
        except Exception:
            pass
    if not pitcher_name:
        return None, "no pitcher name"

    # Projected strikeouts from detail JSON
    try:
        d = json.loads(pred["detail"] or "{}")
        proj_ks = float(d.get("projected_strikeouts") or 0)
    except Exception:
        proj_ks = 4.5  # default line

    # The binary target: did pitcher hit or exceed projected Ks?
    line = round(proj_ks)  # round to nearest integer

    box = get_boxscore(int(game_pk))
    if not box:
        return None, f"boxscore unavailable for game_pk={game_pk}"

    p_row = find_pitcher_stats(box, pitcher_name)
    if p_row is None:
        return None, f"pitcher '{pitcher_name}' not found in boxscore"

    actual_ks = _safe_int(p_row.get("k"))
    correct = 1 if actual_ks >= line else 0
    return correct, f"K: {actual_ks} (line {line})"


def grade_rbi_prediction(pred: sqlite3.Row) -> tuple[int | None, str]:
    """Grade an RBI prediction (Over 0.5 RBI = at least 1 RBI)."""
    game_pk = pred["game_pk"]
    if not game_pk:
        return None, "no game_pk"

    # Player name from title: "Aaron Judge Over 0.5 RBI" → "Aaron Judge"
    title = pred["title"] or ""
    player_name = title.split(" Over")[0].strip()
    if not player_name:
        return None, "no player name"

    box = get_boxscore(int(game_pk))
    if not box:
        return None, f"boxscore unavailable for game_pk={game_pk}"

    b_row = find_batter_stats(box, player_name)
    if b_row is None:
        return None, f"player '{player_name}' not found in boxscore"

    actual_rbi = _safe_int(b_row.get("rbi"))
    correct = 1 if actual_rbi >= 1 else 0
    return correct, f"RBI: {actual_rbi} (line 0.5)"


def grade_hr_prediction(pred: sqlite3.Row) -> tuple[int | None, str]:
    """Grade an HR prediction: did the player hit a HR?"""
    # Title: "Yordan Alvarez to Hit HR" → "Yordan Alvarez"
    title = pred["title"] or ""
    player_name = title.replace(" to Hit HR", "").strip()
    if not player_name:
        return None, "no player name"

    game_pk = pred["game_pk"]
    date_str = pred["date"]

    if game_pk:
        box = get_boxscore(int(game_pk))
        if not box:
            return None, f"boxscore unavailable for game_pk={game_pk}"
        b_row = find_batter_stats(box, player_name)
    else:
        # No game_pk — search all games on the date
        b_row = find_batter_in_any_game(date_str, player_name)

    if b_row is None:
        return None, f"player '{player_name}' not found in any game on {date_str}"

    actual_hr = _safe_int(b_row.get("hr"))
    correct = 1 if actual_hr >= 1 else 0
    return correct, f"HR: {actual_hr}"


# ─────────────────────────────────────────────────────────────────────────────
# Main grading loop
# ─────────────────────────────────────────────────────────────────────────────

GRADERS = {
    "K":   grade_k_prediction,
    "RBI": grade_rbi_prediction,
    "HR":  grade_hr_prediction,
}


def grade_all(
    conn: sqlite3.Connection,
    date_filter: str | None = None,
    dry_run: bool = False,
) -> dict[str, dict[str, int]]:
    """
    Grade all ungraded K, RBI, HR predictions.
    Returns stats: {type: {graded: N, correct: N, skip: N}}
    """
    where = "p.type IN ('K','RBI','HR') AND r.correct IS NULL"
    params: list = []
    if date_filter:
        where += " AND p.date = ?"
        params.append(date_filter)

    preds = conn.execute(
        f"""
        SELECT p.* FROM predictions p
        LEFT JOIN results r ON r.prediction_id = p.id
        WHERE {where}
        ORDER BY p.date, p.type, p.game_pk
        """,
        params,
    ).fetchall()

    log.info("Found %d ungraded predictions to process", len(preds))

    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"graded": 0, "correct": 0, "skip": 0})

    for pred in preds:
        ptype = pred["type"]
        grader = GRADERS.get(ptype)
        if not grader:
            continue

        correct, note = grader(pred)

        if correct is None:
            log.debug("SKIP  %s id=%s: %s", ptype, pred["id"], note)
            stats[ptype]["skip"] += 1
            continue

        log.info("GRADE %s id=%s '%s' → %s (%s)",
                 ptype, pred["id"], (pred["title"] or "")[:40], correct, note)
        stats[ptype]["graded"] += 1
        if correct:
            stats[ptype]["correct"] += 1

        if not dry_run:
            conn.execute(
                """
                INSERT INTO results (prediction_id, correct, actual_value, live_status, graded_at)
                VALUES (?, ?, ?, 'final', datetime('now'))
                ON CONFLICT(prediction_id) DO UPDATE SET
                    correct      = excluded.correct,
                    actual_value = excluded.actual_value,
                    live_status  = 'final',
                    graded_at    = excluded.graded_at
                """,
                (pred["id"], correct, note),
            )

    if not dry_run:
        conn.commit()

    return stats


def grade_hr_bets(
    conn: sqlite3.Connection,
    date_filter: str | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Grade unresolved rows in hr_bets table using statsapi."""
    where = "result IS NULL AND selected = 1"
    params: list = []
    if date_filter:
        where += " AND date = ?"
        params.append(date_filter)

    rows = conn.execute(
        f"SELECT id, player, game_pk, date FROM hr_bets WHERE {where}",
        params,
    ).fetchall()

    log.info("Found %d ungraded hr_bets rows", len(rows))
    stats = {"graded": 0, "win": 0}

    for row in rows:
        player_name = row["player"] or ""
        game_pk = row["game_pk"]
        date_str = row["date"]

        if game_pk:
            box = get_boxscore(int(game_pk))
            b_row = find_batter_stats(box, player_name) if box else None
        else:
            b_row = find_batter_in_any_game(date_str, player_name)

        if b_row is None:
            log.debug("SKIP hr_bet id=%s player='%s': not found", row["id"], player_name)
            continue

        actual_hr = _safe_int(b_row.get("hr"))
        result = "WIN" if actual_hr >= 1 else "LOSS"
        log.info("GRADE hr_bet id=%s '%s' → %s (HR=%s)", row["id"], player_name, result, actual_hr)
        stats["graded"] += 1
        if result == "WIN":
            stats["win"] += 1

        if not dry_run:
            conn.execute(
                "UPDATE hr_bets SET result = ? WHERE id = ?",
                (result, row["id"]),
            )

    if not dry_run:
        conn.commit()

    return stats


# ─────────────────────────────────────────────────────────────────────────────
# Dataset rebuild
# ─────────────────────────────────────────────────────────────────────────────

def rebuild_k_dataset(conn: sqlite3.Connection) -> int:
    """
    Build k_dataset.csv from graded K predictions in the predictions table.
    Features come from the detail JSON column.
    """
    import pandas as pd

    rows = conn.execute(
        """
        SELECT p.id, p.date, p.title, p.detail, r.correct
        FROM predictions p
        JOIN results r ON r.prediction_id = p.id
        WHERE p.type = 'K' AND r.correct IS NOT NULL
        ORDER BY p.date
        """
    ).fetchall()

    records = []
    for row in rows:
        try:
            d = json.loads(row["detail"] or "{}")
        except Exception:
            d = {}
        records.append({
            "prediction_date": row["date"],
            "pitcher":         d.get("pitcher") or (row["title"] or "").replace(" Strikeouts", ""),
            "opponent":        d.get("opponent"),
            "score":           d.get("score"),
            "calibrated_prob": d.get("calibrated_prob"),
            "projected_strikeouts": d.get("projected_strikeouts"),
            "proj_k":          d.get("projected_strikeouts"),
            "k9":              d.get("k9"),
            "k_pct":           d.get("k_pct"),
            "opp_k_pct":       d.get("opp_k_pct") or d.get("opponent_k_pct"),
            "barrel_pct":      d.get("barrel_pct"),
            "avg_ev":          d.get("avg_ev"),
            "k":               int(row["correct"]),
        })

    if not records:
        log.warning("No graded K predictions found — k_dataset not rebuilt")
        return 0

    df = pd.DataFrame(records)
    out = DATASET_DIR / "k_dataset.csv"
    df.to_csv(out, index=False)
    log.info("Rebuilt k_dataset.csv: %d rows (%d positive)", len(df), df["k"].sum())
    return len(df)


def rebuild_rbi_dataset(conn: sqlite3.Connection) -> int:
    """Build rbi_dataset.csv from graded RBI predictions."""
    import pandas as pd

    rows = conn.execute(
        """
        SELECT p.id, p.date, p.title, p.detail, r.correct
        FROM predictions p
        JOIN results r ON r.prediction_id = p.id
        WHERE p.type = 'RBI' AND r.correct IS NOT NULL
        ORDER BY p.date
        """
    ).fetchall()

    records = []
    for row in rows:
        try:
            d = json.loads(row["detail"] or "{}")
        except Exception:
            d = {}

        # Extract model_features if present
        mf = d.get("model_features") or {}

        records.append({
            "prediction_date":         row["date"],
            "title":                   row["title"],
            "pitcher_hit_rate":        mf.get("pitcher_hit_rate") or d.get("pitcher_hit_rate"),
            "platoon_advantage":       mf.get("platoon_advantage") or d.get("platoon_advantage"),
            "pitch_matchup":           mf.get("pitch_matchup") or d.get("pitch_matchup"),
            "lineup_spot":             mf.get("lineup_spot") or d.get("lineup_spot"),
            "team_obp":                mf.get("team_obp") or d.get("team_obp"),
            "park_factor":             mf.get("park_factor") or d.get("park_factor"),
            "pitch_type_avg":          mf.get("pitch_type_avg") or d.get("pitch_type_avg"),
            "pitch_type_matchup_confidence": mf.get("pitch_type_matchup_confidence"),
            "pitcher_barrel_allowed":  mf.get("pitcher_barrel_allowed") or d.get("pitcher_barrel_allowed"),
            "pitcher_hard_hit_allowed": mf.get("pitcher_hard_hit_allowed") or d.get("pitcher_hard_hit_allowed"),
            "rbi":                     int(row["correct"]),
        })

    if not records:
        log.warning("No graded RBI predictions found — rbi_dataset not rebuilt")
        return 0

    df = pd.DataFrame(records)
    out = DATASET_DIR / "rbi_dataset.csv"
    df.to_csv(out, index=False)
    log.info("Rebuilt rbi_dataset.csv: %d rows (%d positive)", len(df), df["rbi"].sum())
    return len(df)


def _parse_hr_text_detail(text: str) -> dict:
    """
    Extract numeric features from legacy HR detail text like:
    'OPS: 0.991 · Barrel: 20.2% · EV: 95.1 · xwOBA: 0.438 · Park: 1.05 · ...'

    Returns partial model_features dict mapped to HR_PROP_FEATURE_COLUMNS.
    """
    import re
    mf: dict = {}
    patterns = {
        "ops_score":      r"OPS:\s*([\d.]+)",
        "component_barrel": r"Barrel:\s*([\d.]+)%?",
        "component_ev":   r"EV:\s*([\d.]+)",
        "component_xwoba": r"xwOBA:\s*([\d.]+)",
        "park_factor":    r"Park:\s*([\d.]+)",
        "wind_mph":       r"Wind:\s*([\d.]+)",
        "temp_f":         r"Temp:\s*([\d.]+)",
    }
    for feat, pat in patterns.items():
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                val = float(m.group(1))
                # Normalize barrel% from percent to 0-1
                if feat == "component_barrel":
                    val = val / 100.0
                # Normalize EV to 0-1 range (85-98 mph)
                elif feat == "component_ev":
                    val = max(0.0, min(1.0, (val - 85.0) / 13.0))
                # ops_score: normalize from raw OPS to 0-1
                elif feat == "ops_score":
                    val = max(0.0, min(1.0, (val - 0.650) / 0.350))
                mf[feat] = round(val, 6)
            except ValueError:
                pass
    return mf


def rebuild_hr_dataset(conn: sqlite3.Connection) -> int:
    """
    Build hr_dataset.csv from:
    1. Graded hr_bets rows (have full model_features JSON)
    2. Graded HR predictions with JSON detail (new format, from fix)
    3. Graded HR predictions with text detail (old format — parse what we can)
    """
    import pandas as pd
    from features import HR_PROP_FEATURE_COLUMNS

    records = []

    # ── Source 1: hr_bets with proper model_features ──────────────────
    hr_rows = conn.execute(
        """
        SELECT player, date, model_prob, raw_prob, result, detail
        FROM hr_bets
        WHERE result IN ('WIN', 'LOSS') AND selected = 1
        ORDER BY date
        """
    ).fetchall()

    for row in hr_rows:
        try:
            d = json.loads(row["detail"] or "{}")
        except Exception:
            d = {}
        mf = d.get("model_features") or {}
        if not mf:
            mf = {k: d.get(k) for k in HR_PROP_FEATURE_COLUMNS if k in d}

        record = {"game_date": row["date"], "player": row["player"]}
        for col in HR_PROP_FEATURE_COLUMNS:
            record[col] = mf.get(col)
        record["hit_hr"] = 1 if row["result"] == "WIN" else 0
        records.append(record)

    # ── Source 2+3: graded HR predictions ─────────────────────────────
    pred_rows = conn.execute(
        """
        SELECT p.date, p.title, p.detail, r.correct
        FROM predictions p
        JOIN results r ON r.prediction_id = p.id
        WHERE p.type = 'HR' AND r.correct IS NOT NULL
        ORDER BY p.date
        """
    ).fetchall()

    for row in pred_rows:
        player = (row["title"] or "").replace(" to Hit HR", "").strip()
        detail_raw = row["detail"] or ""
        mf: dict = {}

        if detail_raw.strip().startswith("{"):
            # JSON detail (new format — has model_features)
            try:
                d = json.loads(detail_raw)
                mf = d.get("model_features") or {}
                if not mf:
                    mf = {k: d.get(k) for k in HR_PROP_FEATURE_COLUMNS if k in d}
            except Exception:
                pass
        else:
            # Text detail (old format) — parse numeric features
            mf = _parse_hr_text_detail(detail_raw)

        record = {"game_date": row["date"], "player": player}
        for col in HR_PROP_FEATURE_COLUMNS:
            record[col] = mf.get(col)
        record["hit_hr"] = int(row["correct"])
        records.append(record)

    if not records:
        log.warning("No graded HR data found — hr_dataset not rebuilt")
        return 0

    df = pd.DataFrame(records)
    # Keep rows that have at least some feature data
    feature_cols = [c for c in HR_PROP_FEATURE_COLUMNS if c in df.columns]
    if feature_cols:
        has_any_feature = df[feature_cols].notna().any(axis=1)
        df = df[has_any_feature]

    out = DATASET_DIR / "hr_dataset.csv"
    df.to_csv(out, index=False)
    pos = int(df["hit_hr"].sum()) if len(df) else 0
    log.info("Rebuilt hr_dataset.csv: %d rows (%d positive, %d negative)", len(df), pos, len(df) - pos)
    return len(df)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Grade historical prop predictions and rebuild datasets")
    p.add_argument("--date", default=None, help="Only grade predictions on this date (YYYY-MM-DD)")
    p.add_argument("--rebuild", action="store_true", help="Rebuild training CSVs after grading")
    p.add_argument("--dry-run", action="store_true", help="Print what would be graded, don't write")
    args = p.parse_args()

    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")

    # Grade predictions table (K, RBI, HR)
    stats = grade_all(conn, date_filter=args.date, dry_run=args.dry_run)

    # Grade hr_bets table
    hr_bet_stats = grade_hr_bets(conn, date_filter=args.date, dry_run=args.dry_run)

    print("\n── Grading Summary ──────────────────────────")
    for ptype, s in sorted(stats.items()):
        rate = f"{s['correct']/s['graded']*100:.0f}%" if s["graded"] else "—"
        print(f"  {ptype:<5}  graded={s['graded']:>4}  correct={s['correct']:>4}  win%={rate:>6}  skipped={s['skip']}")
    if hr_bet_stats["graded"]:
        rate = f"{hr_bet_stats['win']/hr_bet_stats['graded']*100:.0f}%"
        print(f"  HR_BETS  graded={hr_bet_stats['graded']:>4}  win={hr_bet_stats['win']:>4}  win%={rate:>6}")
    print()

    if args.rebuild and not args.dry_run:
        print("── Rebuilding Datasets ──────────────────────")
        n_k   = rebuild_k_dataset(conn)
        n_rbi = rebuild_rbi_dataset(conn)
        n_hr  = rebuild_hr_dataset(conn)
        print(f"  k_dataset:   {n_k} rows")
        print(f"  rbi_dataset: {n_rbi} rows")
        print(f"  hr_dataset:  {n_hr} rows")
        print()
        print("Run 'python retrain_models_v2.py --all --trials 40' to retrain with new data.")

    conn.close()


if __name__ == "__main__":
    main()
