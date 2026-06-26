#!/usr/bin/env python3
"""
props_lab.py — Diamond Savant prop research enrichment.

Enriches raw prop odds data (from free_odds_ingest) with:
 - L5 / L10 / L20 hit rates from MLB StatsAPI game logs
 - L5 / L10 stat averages per game
 - Current consecutive-hit streak
 - DS Score v1 (L10/L5 weighted, Homer Alignment bonus)
 - DS Score v2 (9-factor explainable confidence — EV, barrel, matchup, park, trend, etc.)
 - Per-factor breakdown for the explainability modal
 - Player position from MLB people search

Write output to frontend/exports/props_lab.json.

Usage (standalone):
    python3 scripts/props_lab.py [--date 2026-05-31] [--out frontend/exports/props_lab.json]

Usage (as module):
    from scripts.props_lab import enrich_props
    rows = enrich_props("2026-05-31")
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import ssl
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import certifi
    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    _SSL_CTX = ssl.create_default_context()

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH   = BASE_DIR / "storage" / "db" / "ds_predictions.db"
CACHE_DIR = BASE_DIR / "storage" / "cache" / "gamelogs"
OUT_PATH  = BASE_DIR / "frontend" / "exports" / "props_lab.json"
MLB_API   = "https://statsapi.mlb.com/api/v1"

sys.path.insert(0, str(BASE_DIR))
HTTP_TIMEOUT   = 12
CURRENT_SEASON = 2026
MAX_SANE_ODDS  = 4999   # filter out placeholder/suspended odds
MAX_WORKERS    = 10     # parallel game-log fetches

log = logging.getLogger("diamond_savant.props_lab")

# ── Prop type definitions ────────────────────────────────────────────────────

PROP_STAT: dict[str, str] = {
    "player_home_run_over":   "homeRuns",
    "player_hits_over":       "hits",
    "player_total_bases_over":"totalBases",
    "player_rbi_over":        "rbi",
    "player_strikeouts_over": "strikeOuts",
    "player_walks_over":      "baseOnBalls",
}

PROP_LABEL: dict[str, str] = {
    "player_home_run_over":   "HR",
    "player_hits_over":       "Hits",
    "player_total_bases_over":"Total Bases",
    "player_rbi_over":        "RBI",
    "player_strikeouts_over": "K",
    "player_walks_over":      "BB",
}

# Map prop_type → key returned by get_all_free_odds()
_FREE_ODDS_KEY: dict[str, str] = {
    "player_home_run_over":   "hr_props",
    "player_hits_over":       "hits_props",
    "player_total_bases_over":"total_bases_props",
    "player_rbi_over":        "rbi_props",
    "player_strikeouts_over": "k_props",
}

# ── MLB StatsAPI helpers ─────────────────────────────────────────────────────

def _mlb_get(path: str) -> dict:
    url = f"{MLB_API}{path}"
    req = urllib.request.Request(url, headers={"User-Agent": "DiamondSavant/2.1"})
    with urllib.request.urlopen(req, context=_SSL_CTX, timeout=HTTP_TIMEOUT) as r:
        return json.loads(r.read())


# ── Player ID cache (SQLite) ─────────────────────────────────────────────────

def _ensure_id_cache_table():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.execute("""
        CREATE TABLE IF NOT EXISTS player_id_cache (
            name       TEXT PRIMARY KEY,
            mlb_id     INTEGER,
            position   TEXT,
            updated_at TEXT
        )
    """)
    con.commit()
    con.close()


def _api_lookup(name: str) -> tuple[int | None, str | None]:
    """Call MLB people/search for a single player name."""
    try:
        data = _mlb_get(f"/people/search?names={urllib.parse.quote(name)}&sportId=1")
        people = data.get("people") or []
        if people:
            p = people[0]
            pos = (p.get("primaryPosition") or {}).get("abbreviation")
            return int(p["id"]), pos
    except Exception as exc:
        log.debug("MLB lookup failed for %r: %s", name, exc)
    return None, None


_ID_CACHE_TTL_DAYS = 7   # re-resolve after 7 days (handles trades, name corrections)


def resolve_player_ids(names: list[str]) -> dict[str, tuple[int | None, str | None]]:
    """
    Batch-resolve player names → (mlb_id, position).
    Results are cached in player_id_cache table for up to _ID_CACHE_TTL_DAYS days.
    Expired entries are re-fetched so trades/corrections are picked up automatically.
    """
    _ensure_id_cache_table()
    result: dict[str, tuple[int | None, str | None]] = {}
    to_fetch: list[str] = []

    con = sqlite3.connect(DB_PATH, timeout=10)
    for name in names:
        row = con.execute(
            "SELECT mlb_id, position, updated_at FROM player_id_cache WHERE name=?", (name,)
        ).fetchone()
        if row:
            # Check cache age — re-fetch if stale
            try:
                age_days = (datetime.now(timezone.utc) - datetime.fromisoformat(row[2])).days \
                    if row[2] else _ID_CACHE_TTL_DAYS + 1
            except Exception:
                age_days = _ID_CACHE_TTL_DAYS + 1
            if age_days <= _ID_CACHE_TTL_DAYS:
                result[name] = (row[0], row[1])
                continue
        to_fetch.append(name)
    con.close()

    if to_fetch:
        log.info("Looking up %d new player IDs…", len(to_fetch))
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(_api_lookup, n): n for n in to_fetch}
            for fut in as_completed(futures):
                name = futures[fut]
                try:
                    mlb_id, pos = fut.result()
                except Exception:
                    mlb_id, pos = None, None
                result[name] = (mlb_id, pos)

        now = datetime.now(timezone.utc).isoformat()
        con = sqlite3.connect(DB_PATH, timeout=10)
        con.executemany(
            "INSERT OR REPLACE INTO player_id_cache(name,mlb_id,position,updated_at) VALUES(?,?,?,?)",
            [(n, result[n][0], result[n][1], now) for n in to_fetch],
        )
        con.commit()
        con.close()

    return result


# ── Game log fetching (daily file cache) ─────────────────────────────────────

def _fetch_game_log_raw(mlb_id: int, season: int) -> list[dict]:
    try:
        data = _mlb_get(
            f"/people/{mlb_id}/stats"
            f"?stats=gameLog&season={season}&group=hitting&sportId=1"
        )
        stats = data.get("stats") or []
        if stats:
            return stats[0].get("splits") or []
    except Exception as exc:
        log.debug("Game log fetch failed id=%d: %s", mlb_id, exc)
    return []


_GAMELOG_MIN_FETCH_HOUR_ET = 6   # don't use a cache file written before 6 AM ET


def get_game_log(mlb_id: int, season: int = CURRENT_SEASON) -> list[dict]:
    """Return game log splits, using a daily file cache.

    Cache is invalidated before 6 AM ET so that yesterday's night-game stats
    are fully populated before we trust the cached data.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    now_et    = datetime.now(timezone.utc) - __import__("datetime").timedelta(hours=4)
    today_str = now_et.strftime("%Y%m%d")
    cache_file = CACHE_DIR / f"{mlb_id}_hit_{today_str}.json"

    if cache_file.exists() and now_et.hour >= _GAMELOG_MIN_FETCH_HOUR_ET:
        try:
            return json.loads(cache_file.read_text())
        except Exception:
            pass

    splits = _fetch_game_log_raw(mlb_id, season)
    try:
        if now_et.hour >= _GAMELOG_MIN_FETCH_HOUR_ET:
            cache_file.write_text(json.dumps(splits))
    except Exception:
        pass
    return splits


# ── Stat computation ──────────────────────────────────────────────────────────

def compute_splits(splits: list[dict], stat_field: str, line: float) -> dict[str, Any]:
    """
    Build L5/L10/L20 hit rates + averages from a game log split list.
    MLB API returns splits oldest-first, so we take the tail for recency.
    """
    vals: list[float] = []
    for s in splits:
        v = (s.get("stat") or {}).get(stat_field)
        if v is not None:
            try:
                vals.append(float(v))
            except (TypeError, ValueError):
                pass

    recent = vals[-20:]  # last 20 values, most recent last

    def _rate(n: int) -> float | None:
        if len(recent) < n:
            return None
        chunk = recent[-n:]
        return round(sum(1 for v in chunk if v > line) / n, 3)

    def _avg(n: int) -> float | None:
        if len(recent) < n:
            return None
        chunk = recent[-n:]
        return round(sum(chunk) / n, 2)

    # Streak: consecutive games from end where stat > line
    streak = 0
    for v in reversed(recent):
        if v > line:
            streak += 1
        else:
            break

    return {
        "l5_hit_rate":  _rate(5),
        "l10_hit_rate": _rate(10),
        "l20_hit_rate": _rate(20),
        "l5_avg":       _avg(5),
        "l10_avg":      _avg(10),
        "games_played": len(vals),
        "streak":       streak,
        "recent_vals":  recent,
    }


# ── DS Score v1 (legacy, kept for reference) ──────────────────────────────────

def ds_score(splits: dict, prop_type: str, homer_align: dict | None = None) -> int:
    """L10/L5 weighted score (0-100). Used as ds_score_v1."""
    l10 = splits.get("l10_hit_rate")
    l5  = splits.get("l5_hit_rate")
    if l10 is None:
        return 50
    base = round(l10 * 65 + (l5 if l5 is not None else l10) * 35)
    if prop_type == "player_home_run_over" and homer_align:
        ha = float(homer_align.get("score", 50))
        bonus = round((ha - 50) * 0.20)
        base = max(0, min(100, base + bonus))
    return max(0, min(100, base))


# ── Game → pitcher lookup cache ───────────────────────────────────────────────

def _load_game_pitcher_map() -> dict[int, dict]:
    """Return {game_pk: {home, away, home_sp, away_sp, home_team, away_team}}."""
    try:
        con = sqlite3.connect(DB_PATH, timeout=10)
        rows = con.execute(
            "SELECT game_pk, away, home, away_sp, home_sp FROM games"
        ).fetchall()
        con.close()
        return {
            r[0]: {"away": r[1], "home": r[2], "away_sp": r[3] or "", "home_sp": r[4] or ""}
            for r in rows if r[0]
        }
    except Exception as exc:
        log.warning("Game pitcher map load error: %s", exc)
        return {}


# ── Homer Alignment board ─────────────────────────────────────────────────────

def _load_homer_board() -> dict[str, dict]:
    ha_file = BASE_DIR / "frontend" / "exports" / "homer_alignment.json"
    if not ha_file.exists():
        return {}
    try:
        d = json.loads(ha_file.read_text())
        board = d.get("board") or []
        if not board:
            return {}
        max_score = max((b.get("score") or 0) for b in board) or 1
        return {
            b.get("batter_name", ""): {
                "score": round((b.get("score") or 0) / max_score * 100)
            }
            for b in board if b.get("batter_name")
        }
    except Exception:
        return {}


# ── Main enrichment function ──────────────────────────────────────────────────

def enrich_props(date_str: str) -> list[dict]:
    """
    Fetch props for date_str, enrich with L5/L10/L20 data and DS Score v1 + v2.
    Returns a list of enriched prop dicts sorted by ds_score_v2 descending.
    """
    from free_odds_ingest import get_all_free_odds  # noqa: PLC0415
    try:
        from scripts.confidence_scorer_v2 import score_prop as _score_prop_v2
    except ImportError:
        try:
            from confidence_scorer_v2 import score_prop as _score_prop_v2
        except ImportError:
            _score_prop_v2 = None

    log.info("Fetching free odds for %s…", date_str)
    raw = get_all_free_odds(date_str)

    # Collect all prop rows across supported types
    all_rows: list[dict] = []
    for ptype, key in _FREE_ODDS_KEY.items():
        rows = raw.get(key) or []
        for r in rows:
            odds_val = r.get("odds")
            # Filter suspended/placeholder odds (e.g. +20000)
            if odds_val is not None and abs(int(odds_val)) > MAX_SANE_ODDS:
                continue
            r = dict(r)
            r["prop_type"] = ptype
            all_rows.append(r)

    if not all_rows:
        log.warning("No prop rows found for %s", date_str)
        return []

    log.info("Collected %d prop rows across %d types", len(all_rows),
             len({r["prop_type"] for r in all_rows}))

    # Resolve MLB player IDs
    unique_names = list({r["player"] for r in all_rows if r.get("player")})
    id_map = resolve_player_ids(unique_names)

    # Fetch game logs in parallel (only for players we resolved)
    unique_ids = {mlb_id for name in unique_names
                  for mlb_id, _ in [id_map.get(name, (None, None))]
                  if mlb_id}

    log.info("Fetching game logs for %d players…", len(unique_ids))
    log_map: dict[int, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(get_game_log, mid): mid for mid in unique_ids}
        for fut in as_completed(futures):
            mid = futures[fut]
            try:
                log_map[mid] = fut.result()
            except Exception as exc:
                log.debug("Game log error id=%d: %s", mid, exc)
                log_map[mid] = []

    homer_board      = _load_homer_board()
    game_pitcher_map = _load_game_pitcher_map()

    # Enrich each row
    result: list[dict] = []
    for row in all_rows:
        name    = row.get("player") or ""
        mlb_id, pos = id_map.get(name, (None, None))
        ptype   = row["prop_type"]
        line    = float(row.get("line") or 0.5)
        stat_field = PROP_STAT.get(ptype, "hits")
        player_team = row.get("team") or ""
        game_pk     = row.get("game_pk")

        splits_data: dict[str, Any] = {}
        if mlb_id and mlb_id in log_map and log_map[mlb_id]:
            splits_data = compute_splits(log_map[mlb_id], stat_field, line)

        ha = homer_board.get(name) if ptype == "player_home_run_over" else None
        score_v1 = ds_score(splits_data, ptype, ha)

        # ── v2 enhanced scoring ──────────────────────────────────────────────
        pitcher_name: str | None = None
        home_team:    str | None = None
        if game_pk and game_pk in game_pitcher_map:
            g = game_pitcher_map[game_pk]
            home_team = g["home"]
            team_upper = player_team.upper()
            if team_upper == g["home"].upper():
                pitcher_name = g["away_sp"] or None
            elif team_upper == g["away"].upper():
                pitcher_name = g["home_sp"] or None
            else:
                # fallback: assume first SP found
                pitcher_name = g["home_sp"] or g["away_sp"] or None

        v2_result: dict[str, Any] = {}
        if _score_prop_v2:
            try:
                v2_result = _score_prop_v2(
                    player_name  = name,
                    prop_type    = ptype,
                    line         = line,
                    pitcher_name = pitcher_name,
                    home_team    = home_team,
                    l5_rate      = splits_data.get("l5_hit_rate"),
                    l10_rate     = splits_data.get("l10_hit_rate"),
                    recent_vals  = splits_data.get("recent_vals") or [],
                )
            except Exception as exc:
                log.debug("v2 score error for %s: %s", name, exc)

        score_v2 = v2_result.get("ds_score_v2", score_v1)
        # Primary sort score: v2 if available, else v1
        primary_score = score_v2

        result.append({
            "player":        name,
            "mlb_id":        mlb_id,
            "position":      pos,
            "team":          player_team,
            "game_pk":       game_pk,
            "prop_type":     ptype,
            "prop_label":    PROP_LABEL.get(ptype, ptype),
            "line":          line,
            "odds":          row.get("odds"),
            "sportsbook":    row.get("sportsbook"),
            "all_books":     row.get("all_books") or [],
            # Scores
            "ds_score":      primary_score,      # primary (v2 or v1 fallback)
            "ds_score_v1":   score_v1,
            "ds_score_v2":   score_v2,
            # v2 explainability
            "breakdown":     v2_result.get("breakdown") or [],
            "recommendation":v2_result.get("recommendation") or "",
            "signals":       v2_result.get("signals") or "unknown",
            "concerns":      v2_result.get("concerns") or [],
            "pitcher":       pitcher_name or "",
            # Game log stats
            "l5_hit_rate":   splits_data.get("l5_hit_rate"),
            "l10_hit_rate":  splits_data.get("l10_hit_rate"),
            "l20_hit_rate":  splits_data.get("l20_hit_rate"),
            "l5_avg":        splits_data.get("l5_avg"),
            "l10_avg":       splits_data.get("l10_avg"),
            "games_played":  splits_data.get("games_played", 0),
            "streak":        splits_data.get("streak", 0),
            "recent_vals":   splits_data.get("recent_vals") or [],
        })

    result.sort(key=lambda x: x.get("ds_score") or 0, reverse=True)
    log.info("Enriched %d props for %s", len(result), date_str)
    return result


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    ap = argparse.ArgumentParser(description="Enrich player props with L5/L10/L20 stats")
    ap.add_argument("--date", default=None, help="YYYY-MM-DD (default: today)")
    ap.add_argument("--out",  default=str(OUT_PATH), help="Output JSON file")
    args = ap.parse_args()

    date_str = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_path = Path(args.out)

    t0 = time.monotonic()
    rows = enrich_props(date_str)
    elapsed = round(time.monotonic() - t0, 1)

    payload = {
        "date":         date_str,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s":    elapsed,
        "count":        len(rows),
        "props":        rows,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"✅ {len(rows)} props written to {out_path}  ({elapsed}s)")


if __name__ == "__main__":
    main()
