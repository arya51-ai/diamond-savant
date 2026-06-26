#!/usr/bin/env python3
"""
scripts/backfill_pitcher_features.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Retroactively computes POINT-IN-TIME starting-pitcher and bullpen features for
historical_games rows that only have outcome + team-strength columns.

This is the #1 model lever: ~8,300 of 9,635 training games had NULL
home_starter_strength / away_starter_strength / bullpen_strength, so the model
literally could not see who was pitching. We rebuild those features from MLB
StatsAPI box scores, processed in chronological order so each game only uses
data available BEFORE first pitch (no leakage).

Consistency: we call the SAME starter_rating() / bullpen_rating() functions the
live engine (make_predictions.build_model) uses, so backfilled 2023-2025 rows
land on the identical scale as live 2026 predictions.

Sources per game (one box-score call, cached to disk):
  - starter   = pitchers[0] each side  -> season-to-date ERA/K%-BB%/WHIP + last-3 form
  - bullpen   = pitchers[1:] each side  -> rolling 7-day ERA/FIP/WHIP/IP

Usage:
  .venv/bin/python3 scripts/backfill_pitcher_features.py --limit 400   # sample/test
  .venv/bin/python3 scripts/backfill_pitcher_features.py               # full run
  .venv/bin/python3 scripts/backfill_pitcher_features.py --validate    # distribution check
"""
from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
import time
from collections import defaultdict, deque
from datetime import date as _date
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("bf_pitcher")

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "storage/db/ds_predictions.db"
CACHE_DIR = BASE_DIR / "storage/cache/boxscores"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE_DIR))
# Reuse the EXACT live rating functions for scale consistency.
from make_predictions import starter_rating, bullpen_rating, safe_float  # noqa: E402

try:
    import statsapi
except ImportError:
    log.error("statsapi not installed in this venv — cannot fetch box scores")
    raise

FIP_CONSTANT = 3.10  # league-ish FIP constant; only relative ordering matters here

# Empirical-Bayes shrinkage: blend point-in-time stats toward league average with
# an innings/batters prior. Kills absurd early-season values (e.g. 7 IP, 15 ERA)
# that a raw computation produces, keeping the distribution on the live scale.
PRIOR_IP = 20.0      # innings of league-average prior for ERA/WHIP
PRIOR_BF = 60.0      # batters-faced prior for K%/BB%
LEAGUE_ERA = 4.10
LEAGUE_WHIP = 1.30
LEAGUE_KPCT = 22.0
LEAGUE_BBPCT = 8.0
# Live starter_strength was observed in [-2.9, 4.4]; clamp slightly wider so
# backfilled rows never exceed the range the model will see at predict time.
RATING_LO, RATING_HI = -4.5, 5.0


def _clamp_rating(x: float) -> float:
    return max(RATING_LO, min(RATING_HI, x))


# ── box-score fetch with disk cache ────────────────────────────────────────
def get_boxscore(game_pk: int) -> dict | None:
    import json
    cache = CACHE_DIR / f"{game_pk}.json"
    if cache.exists():
        try:
            return json.loads(cache.read_text())
        except Exception:
            pass
    for attempt in range(3):
        try:
            box = statsapi.boxscore_data(int(game_pk))
            cache.write_text(json.dumps(box))
            return box
        except Exception as e:
            if attempt == 2:
                log.debug("boxscore %s failed: %s", game_pk, e)
                return None
            time.sleep(0.4 * (attempt + 1))
    return None


def ip_to_float(ip) -> float:
    """MLB innings string '5.2' = 5 + 2/3 innings."""
    if ip is None:
        return 0.0
    s = str(ip)
    whole, _, frac = s.partition(".")
    try:
        return float(whole or 0) + (int(frac) / 3.0 if frac else 0.0)
    except ValueError:
        return 0.0


def pitcher_line(box: dict, side: str, person_id: int) -> dict | None:
    pl = box.get(side, {}).get("players", {}).get(f"ID{person_id}", {})
    st = pl.get("stats", {}).get("pitching", {})
    if not st:
        return None
    ip = ip_to_float(st.get("inningsPitched"))
    er = safe_float(st.get("earnedRuns"), 0.0) or 0.0
    k = safe_float(st.get("strikeOuts"), 0.0) or 0.0
    bb = safe_float(st.get("baseOnBalls"), 0.0) or 0.0
    h = safe_float(st.get("hits"), 0.0) or 0.0
    hr = safe_float(st.get("homeRuns"), 0.0) or 0.0
    hbp = safe_float(st.get("hitByPitch"), 0.0) or 0.0
    bf = safe_float(st.get("battersFaced"))
    if bf is None or bf <= 0:
        bf = round(ip * 3) + h + bb + hbp  # outs + baserunners reached
    return {"ip": ip, "er": er, "k": k, "bb": bb, "h": h, "hr": hr, "bf": bf}


# ── starter season-to-date accumulator -> live pitcher dict ────────────────
def starter_dict(acc: dict) -> dict | None:
    ip = acc["ip"]
    if ip < 1.0:
        return None  # no prior appearances -> starter_rating(None)=0.0 (== live "no data")
    bf = acc["bf"] or (ip * 3 + acc["h"] + acc["bb"])
    # Empirical-Bayes shrinkage toward league average (PRIOR_IP innings / PRIOR_BF batters).
    era = 9.0 * (acc["er"] + LEAGUE_ERA / 9.0 * PRIOR_IP) / (ip + PRIOR_IP)
    whip = (acc["h"] + acc["bb"] + LEAGUE_WHIP * PRIOR_IP) / (ip + PRIOR_IP)
    kpct = 100.0 * (acc["k"] + LEAGUE_KPCT / 100.0 * PRIOR_BF) / (bf + PRIOR_BF)
    bbpct = 100.0 * (acc["bb"] + LEAGUE_BBPCT / 100.0 * PRIOR_BF) / (bf + PRIOR_BF)
    kbb = kpct - bbpct
    # recent-3-start form, lighter 6-IP prior; fall back to season if no starts logged
    l3 = list(acc["last3"])  # each: (ip, er, h, bb)
    l3_ip = sum(x[0] for x in l3)
    if l3_ip:
        recent3_era = 9.0 * (sum(x[1] for x in l3) + LEAGUE_ERA / 9.0 * 6.0) / (l3_ip + 6.0)
        recent3_whip = (sum(x[2] for x in l3) + sum(x[3] for x in l3) + LEAGUE_WHIP * 6.0) / (l3_ip + 6.0)
    else:
        recent3_era, recent3_whip = era, whip
    return {
        "era": round(era, 4), "whip": round(whip, 4), "kbb": round(kbb, 4),
        "recent3_era": round(recent3_era, 4), "recent3_whip": round(recent3_whip, 4),
    }


def starter_hr_per_pa(acc: dict) -> float | None:
    bf = acc["bf"]
    return round(acc["hr"] / bf, 6) if bf else None


# ── bullpen rolling-7-day window -> live team_info dict ────────────────────
def bullpen_dict(window: deque, as_of: _date) -> dict:
    ip = er = h = bb = k = hr = 0.0
    for (d, lip, ler, lh, lbb, lk, lhr) in window:
        if (as_of - d).days <= 7:
            ip += lip; er += ler; h += lh; bb += lbb; k += lk; hr += lhr
    if ip < 1.0:
        return {}  # bullpen_rating falls back to neutral defaults
    # linear shrink rate stats toward league avg (7-day windows are small); IP7 stays raw
    P = 10.0
    w = ip / (ip + P)
    era7 = w * (9.0 * er / ip) + (1 - w) * LEAGUE_ERA
    whip = w * ((h + bb) / ip) + (1 - w) * LEAGUE_WHIP
    fip = w * ((13 * hr + 3 * bb - 2 * k) / ip + FIP_CONSTANT) + (1 - w) * 4.15
    return {"bullpenERA7": round(era7, 4), "teamFIP": round(fip, 4),
            "teamWHIP": round(whip, 4), "bullpenIP7": round(ip, 2)}


def run_backfill(conn: sqlite3.Connection, limit: int | None) -> int:
    # Full run: reset target cols so the chronological recompute is uniform across all
    # rows and any fetch-failure ends up NULL (median-filled at train time), not stale.
    if not limit:
        conn.execute("""UPDATE historical_games SET
            home_starter_strength=NULL, away_starter_strength=NULL,
            home_bullpen_strength=NULL, away_bullpen_strength=NULL,
            home_pitcher_hr_per_pa=NULL, away_pitcher_hr_per_pa=NULL
            WHERE game_pk IS NOT NULL AND game_pk != ''""")
        conn.commit()
    cur = conn.execute(
        """SELECT rowid, game_pk, date, home_team, away_team
           FROM historical_games
           WHERE game_pk IS NOT NULL AND game_pk != ''
           ORDER BY date, game_pk"""
    )
    games = cur.fetchall()
    if limit:
        games = games[:limit]
    log.info("Backfilling pitcher/bullpen features for %d games", len(games))

    # season-keyed accumulators
    sp_acc: dict = defaultdict(lambda: {"ip": 0.0, "er": 0.0, "k": 0.0, "bb": 0.0,
                                        "h": 0.0, "hr": 0.0, "bf": 0.0,
                                        "last3": deque(maxlen=3)})
    bp_win: dict = defaultdict(deque)  # (team, season) -> deque of dated reliever totals

    batch: list = []
    updated = 0
    fetched = 0
    t0 = time.time()

    for i, (rowid, game_pk, datestr, home_raw, away_raw) in enumerate(games):
        if i and i % 250 == 0:
            conn.executemany(_UPDATE_SQL, batch); conn.commit(); batch.clear()
            rate = fetched / max(time.time() - t0, 1e-9)
            log.info("  %d/%d  (updated=%d, fetched=%d, %.1f fetch/s)",
                     i, len(games), updated, fetched, rate)

        try:
            gdate = _date.fromisoformat(str(datestr)[:10])
        except ValueError:
            continue
        season = gdate.year
        box = get_boxscore(game_pk)
        if box is None:
            continue
        fetched += 1

        rec = {}
        for side, team in (("home", home_raw), ("away", away_raw)):
            pitchers = box.get(side, {}).get("pitchers", []) or []
            if not pitchers:
                continue
            sp_id = pitchers[0]
            sp_key = (sp_id, season)
            bp_key = (str(team), season)

            # SNAPSHOT before this game (no leakage); clamp to the live-observed scale
            rec[f"{side}_starter_strength"] = round(_clamp_rating(starter_rating(starter_dict(sp_acc[sp_key]))), 4)
            rec[f"{side}_pitcher_hr_per_pa"] = starter_hr_per_pa(sp_acc[sp_key])
            rec[f"{side}_bullpen_strength"] = round(_clamp_rating(bullpen_rating(bullpen_dict(bp_win[bp_key], gdate))), 4)

            # advance starter accumulator
            sl = pitcher_line(box, side, sp_id)
            if sl:
                a = sp_acc[sp_key]
                a["ip"] += sl["ip"]; a["er"] += sl["er"]; a["k"] += sl["k"]
                a["bb"] += sl["bb"]; a["h"] += sl["h"]; a["hr"] += sl["hr"]; a["bf"] += sl["bf"]
                a["last3"].append((sl["ip"], sl["er"], sl["h"], sl["bb"]))

            # advance bullpen window with relievers (pitchers[1:])
            r_ip = r_er = r_h = r_bb = r_k = r_hr = 0.0
            for rid in pitchers[1:]:
                rl = pitcher_line(box, side, rid)
                if rl:
                    r_ip += rl["ip"]; r_er += rl["er"]; r_h += rl["h"]
                    r_bb += rl["bb"]; r_k += rl["k"]; r_hr += rl["hr"]
            if r_ip > 0:
                bp_win[bp_key].append((gdate, r_ip, r_er, r_h, r_bb, r_k, r_hr))

        if rec:
            batch.append((
                rec.get("home_starter_strength"), rec.get("away_starter_strength"),
                rec.get("home_bullpen_strength"), rec.get("away_bullpen_strength"),
                rec.get("home_pitcher_hr_per_pa"), rec.get("away_pitcher_hr_per_pa"),
                rowid,
            ))
            updated += 1

    if batch:
        conn.executemany(_UPDATE_SQL, batch); conn.commit()
    log.info("Backfill complete: updated %d games, fetched %d box scores in %.0fs",
             updated, fetched, time.time() - t0)
    return updated


_UPDATE_SQL = """UPDATE historical_games SET
    home_starter_strength = ?,
    away_starter_strength = ?,
    home_bullpen_strength = ?,
    away_bullpen_strength = ?,
    home_pitcher_hr_per_pa = ?,
    away_pitcher_hr_per_pa = ?
    WHERE rowid = ?"""


def validate(conn: sqlite3.Connection) -> None:
    log.info("=== Distribution check (backfilled vs live 2026 scale) ===")
    for col in ("home_starter_strength", "away_starter_strength",
                "home_bullpen_strength", "away_bullpen_strength"):
        r = conn.execute(
            f"SELECT COUNT({col}),MIN({col}),AVG({col}),MAX({col}) FROM historical_games WHERE {col} IS NOT NULL"
        ).fetchone()
        log.info("  %-26s n=%-5d min=%+.3f avg=%+.3f max=%+.3f", col, r[0], r[1], r[2], r[3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="Only process first N games (test)")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--db", default=str(DB_PATH))
    args = ap.parse_args()

    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=30000")  # wait out the server's CLV poller writes
    try:
        if args.validate:
            validate(conn); return
        run_backfill(conn, args.limit)
        validate(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
