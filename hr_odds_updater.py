#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sqlite3
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib import error, request

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from odds_ingest import (
    DEFAULT_HR_ODDS_PATH,
    fetch_all_books,
    filter_valid_bettable_props,
    normalize_player_name,
)
from paths import DB_PATH, EXPORT_JSON_PATH


BASE_DIR = Path(__file__).resolve().parent
EXPORT_PATH = EXPORT_JSON_PATH
REFRESH_INTERVAL = 180
MOVEMENT_TABLE = "hr_line_movements"

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger("diamond_savant.hr_odds_updater")


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def payload_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def book_prop_count(payload: dict[str, Any]) -> int:
    return sum(len(book.get("props") or []) for book in payload.get("books") or [])


def clean_market_payload(payload: dict[str, Any]) -> dict[str, Any]:
    books = []
    removed = 0
    for book in payload.get("books") or []:
        raw_props = book.get("props") or []
        cleaned_props = filter_valid_bettable_props(raw_props, context=f"{book.get('book')}_updater")
        removed += len(raw_props) - len(cleaned_props)
        if cleaned_props:
            books.append({
                "book": book.get("book"),
                "props": cleaned_props,
            })
    cleaned_payload = dict(payload)
    cleaned_payload["books"] = books
    if removed:
        logger.info("Removed %s invalid/inactive HR props before persistence", removed)
    return cleaned_payload


def market_index(payload: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    indexed = {}
    for book in payload.get("books") or []:
        book_name = str(book.get("book") or "").lower()
        for prop in book.get("props") or []:
            player_key = normalize_player_name(prop.get("player"))
            if not player_key:
                continue
            indexed[(book_name, player_key)] = {
                "player": prop.get("player"),
                "book": book_name,
                "team": prop.get("team"),
                "opponent": prop.get("opponent"),
                "game_pk": prop.get("game_pk"),
                "odds": prop.get("odds"),
            }
    return indexed


def compute_movements(previous_payload: dict[str, Any] | None, current_payload: dict[str, Any]) -> list[dict[str, Any]]:
    previous = market_index(previous_payload or {})
    current = market_index(current_payload)
    movements = []
    timestamp = current_payload.get("timestamp") or datetime.now().isoformat()
    for key, row in current.items():
        old_row = previous.get(key)
        if not old_row:
            continue
        old_odds = old_row.get("odds") if old_row else None
        new_odds = row.get("odds")
        if old_odds == new_odds or new_odds is None:
            continue
        movement = int(new_odds) - int(old_odds) if old_odds is not None else None
        movements.append({
            "player": row.get("player"),
            "book": row.get("book"),
            "team": row.get("team"),
            "opponent": row.get("opponent"),
            "game_pk": row.get("game_pk"),
            "old_odds": old_odds,
            "new_odds": new_odds,
            "movement": movement,
            "timestamp": timestamp,
        })
    movements.sort(key=lambda item: (item.get("book") or "", item.get("player") or ""))
    return movements


def ensure_movement_schema(connection: sqlite3.Connection):
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {MOVEMENT_TABLE} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            player TEXT NOT NULL,
            book TEXT NOT NULL,
            team TEXT,
            opponent TEXT,
            game_pk INTEGER,
            old_odds INTEGER,
            new_odds INTEGER,
            movement INTEGER,
            timestamp TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
        """
    )
    connection.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{MOVEMENT_TABLE}_player ON {MOVEMENT_TABLE}(player)"
    )
    connection.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{MOVEMENT_TABLE}_timestamp ON {MOVEMENT_TABLE}(timestamp)"
    )
    connection.commit()


def log_line_movements(db_path: Path, movements: list[dict[str, Any]]):
    if not movements:
        return
    connection = sqlite3.connect(db_path)
    ensure_movement_schema(connection)
    for row in movements:
        connection.execute(
            f"""
            INSERT INTO {MOVEMENT_TABLE} (
                player, book, team, opponent, game_pk, old_odds, new_odds, movement, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row.get("player"),
                row.get("book"),
                row.get("team"),
                row.get("opponent"),
                row.get("game_pk"),
                row.get("old_odds"),
                row.get("new_odds"),
                row.get("movement"),
                row.get("timestamp"),
            ),
        )
    connection.commit()
    connection.close()


def write_market(path: Path, payload: dict[str, Any]):
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp_path.replace(path)


def run_model():
    result = subprocess.run(
        [str(BASE_DIR / ".venv/bin/python3"), "make_predictions.py", "--skip-odds"],
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip())
    return result.returncode


def send_webhook_alert(message: str):
    webhook_url = os.getenv("HR_ALERT_WEBHOOK_URL", "").strip()
    if not webhook_url:
        return
    data = json.dumps({"content": message}).encode("utf-8")
    req = request.Request(
        webhook_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        request.urlopen(req, timeout=10).read()
    except (error.URLError, TimeoutError):
        pass


def send_alert(bet: dict[str, Any]):
    player = bet.get("player") or "Unknown"
    edge = bet.get("edge")
    odds = bet.get("best_odds") or bet.get("odds")
    book = bet.get("sportsbook") or bet.get("best_book") or "market"
    disagreement = bool(bet.get("is_disagreement_opportunity") or bet.get("disagreement"))
    odds_label = f"{int(round(odds)):+d}" if isinstance(odds, (int, float)) else "odds?"
    parts = [f"HR ALERT | {player} {odds_label} via {book}"]
    if edge is not None:
        parts.append(f"edge {edge * 100:.1f}%")
    if disagreement:
        parts.append("market disagreement")
    message = " | ".join(parts)
    print(message)
    send_webhook_alert(message)


def alert_on_hr_edges(export_path: Path):
    payload = load_json(export_path) or {}
    for bet in payload.get("hr_props") or []:
        edge = bet.get("edge")
        disagreement = bool(bet.get("is_disagreement_opportunity") or bet.get("disagreement"))
        if (edge is not None and edge > 0.05) or disagreement:
            send_alert(bet)


def fetch_and_refresh(odds_path: Path, db_path: Path, run_model_after_update: bool = True) -> bool:
    # Also refresh free public odds cache on every cycle
    try:
        from make_predictions import refresh_free_odds_cache
        date_str = datetime.utcnow().strftime("%Y-%m-%d")
        refresh_free_odds_cache(date_str)
        logger.debug("Free public odds cache refreshed for %s", date_str)
    except Exception as exc:
        logger.debug("Free odds cache refresh skipped: %s", exc)

    previous_payload = load_json(odds_path)
    new_payload = clean_market_payload(fetch_all_books())
    if book_prop_count(new_payload) == 0:
        logger.warning("No valid HR props fetched; preserving last valid market state.")
        print("No valid HR props fetched; preserving last valid market state.")
        return False

    old_hash = payload_hash(previous_payload) if previous_payload else None
    new_hash = payload_hash(new_payload)
    if old_hash == new_hash:
        print("HR odds unchanged; skipping model run.")
        return False

    movements = compute_movements(previous_payload, new_payload)
    write_market(odds_path, new_payload)
    log_line_movements(db_path, movements)
    logger.info(
        "Persisted %s HR props across %s books from %s",
        book_prop_count(new_payload),
        len(new_payload.get("books") or []),
        new_payload.get("source"),
    )

    print(
        f"HR odds updated at {new_payload.get('timestamp')} "
        f"({book_prop_count(new_payload)} props across {len(new_payload.get('books') or [])} books)"
    )
    for move in movements[:10]:
        if move.get("movement") is not None:
            print(
                f"LINE MOVE | {move['book']} | {move['player']} | "
                f"{move['old_odds']} -> {move['new_odds']} ({move['movement']:+d})"
            )

    if run_model_after_update:
        run_model()
        alert_on_hr_edges(EXPORT_PATH)
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continuously refresh HR prop odds and rerun the engine.")
    parser.add_argument("--interval", type=int, default=REFRESH_INTERVAL, help="Refresh interval in seconds")
    parser.add_argument("--once", action="store_true", help="Run a single refresh cycle and exit")
    parser.add_argument("--skip-model", action="store_true", help="Refresh odds without rerunning make_predictions.py")
    parser.add_argument("--odds-file", type=Path, default=DEFAULT_HR_ODDS_PATH, help="Target HR odds JSON file")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite DB for line-movement logging")
    return parser.parse_args()


def main():
    args = parse_args()
    while True:
        try:
            fetch_and_refresh(args.odds_file, args.db, run_model_after_update=not args.skip_model)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            print(f"Odds update failed: {exc}")

        if args.once:
            break
        time.sleep(max(30, int(args.interval)))


if __name__ == "__main__":
    main()
