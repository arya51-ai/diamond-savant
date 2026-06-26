#!/usr/bin/env python3
"""
scripts/ingest_pitches.py  —  Phase 0 + Phase 1 of the ABS/Umpire plan
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
PHASE 0  (--ingest):   Pull pitch-level Statcast per day (cached), link each game to its
                       home-plate umpire (from the cached box-score gameBoxInfo), and roll
                       up per-game umpire-call metrics into `umpire_game_calls`.
PHASE 1  (--features): Walk umpire_game_calls chronologically, build POINT-IN-TIME per-umpire
                       tendencies (CSAE, call accuracy, run env), shrink low-sample umps to
                       league average, and write them onto historical_games (umpire_rating +
                       new umpire_csae / umpire_consistency cols) + a serve-time `umpires` table.

CSAE = Called-Strikes-Above-Expected: for every taken pitch, compare the umpire's call to the
rulebook zone (|plate_x|<=0.83ft, sz_bot<=plate_z<=sz_top). +CSAE = bigger ("pitcher") zone.
Also captures ABS overturns via `automatic_ball`/`automatic_strike` descriptions.

Usage:
  .venv/bin/python3 scripts/ingest_pitches.py --ingest --start 2026-03-01 --end 2026-05-29
  .venv/bin/python3 scripts/ingest_pitches.py --features
  .venv/bin/python3 scripts/ingest_pitches.py --validate
"""
from __future__ import annotations
import argparse, json, logging, re, sqlite3, ssl, time, urllib.request
from collections import defaultdict
from datetime import date, timedelta
from io import StringIO
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pitches")

BASE = Path(__file__).resolve().parent.parent
DB = BASE / "storage/db/ds_predictions.db"
PCACHE = BASE / "storage/cache/pitches"; PCACHE.mkdir(parents=True, exist_ok=True)
BOX = BASE / "storage/cache/boxscores"

HALF_PLATE = 0.83            # ft: 8.5in plate half + ball radius
TAKES = {"called_strike", "ball", "blocked_ball", "automatic_ball", "automatic_strike"}
PRIOR_CALLS = 200            # empirical-Bayes shrinkage strength (calls of league-avg prior)
LG_CSAE, LG_ACC = 0.030, 0.945   # rough league priors (from observed 2026 data)
SAVANT = ("https://baseballsavant.mlb.com/statcast_search/csv?all=true&type=details"
          "&game_date_gt={d}&game_date_lt={d}&min_pitches=0&group_by=name"
          "&sort_col=pitches&player_event_sort=api_p_release_speed&sort_order=desc")

# SSL: prefer certifi's CA bundle; fall back to unverified for this public data
# (matches the project's existing HR_ALLOW_INSECURE_SSL posture).
try:
    import certifi
    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    _SSL_CTX = ssl._create_unverified_context()


def fetch_day(d: str) -> pd.DataFrame | None:
    cache = PCACHE / f"{d}.csv"
    if cache.exists():
        try: return pd.read_csv(cache, low_memory=False)
        except Exception: pass
    try:
        req = urllib.request.Request(SAVANT.format(d=d), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=90, context=_SSL_CTX) as r:
            text = r.read().decode("utf-8", "replace")
        if len(text) < 200:  # empty / no games
            cache.write_text(text); return None
        cache.write_text(text)
        return pd.read_csv(StringIO(text), low_memory=False)
    except Exception as e:
        log.warning("fetch %s failed: %s", d, e); return None


_UMP_CACHE: dict[int, str | None] = {}
def hp_umpire(game_pk: int) -> str | None:
    if game_pk in _UMP_CACHE: return _UMP_CACHE[game_pk]
    name = None
    p = BOX / f"{int(game_pk)}.json"
    if p.exists():
        try:
            for e in json.load(open(p)).get("gameBoxInfo", []):
                if str(e.get("label", "")).lower().startswith("umpire"):
                    m = re.search(r"HP:\s*([^.]+)", e.get("value", "")); name = m.group(1).strip() if m else None
                    break
        except Exception: pass
    _UMP_CACHE[game_pk] = name
    return name


def game_metrics(g: pd.DataFrame) -> dict | None:
    t = g[g.description.isin(TAKES) & g.plate_x.notna() & g.plate_z.notna()
          & g.sz_top.notna() & g.sz_bot.notna()]
    if len(t) < 20: return None
    in_zone = (t.plate_x.abs() <= HALF_PLATE) & (t.plate_z >= t.sz_bot) & (t.plate_z <= t.sz_top)
    called_strike = t.description.isin(["called_strike", "automatic_strike"])
    n = len(t)
    return {
        "n_calls": n,
        "n_strike": int(called_strike.sum()),
        "n_inzone": int(in_zone.sum()),
        "n_correct": int((called_strike.values == in_zone.values).sum()),
        "run_impact": float(t.loc[called_strike.values != in_zone.values, "delta_run_exp"].abs().sum())
                       if "delta_run_exp" in t else 0.0,
        "auto_balls": int((t.description == "automatic_ball").sum()),
        "auto_strikes": int((t.description == "automatic_strike").sum()),
    }


def ensure_schema(c: sqlite3.Connection):
    c.execute("""CREATE TABLE IF NOT EXISTS umpire_game_calls(
        game_pk INTEGER PRIMARY KEY, game_date TEXT, umpire TEXT, n_calls INT, n_strike INT,
        n_inzone INT, n_correct INT, run_impact REAL, auto_balls INT, auto_strikes INT)""")
    c.execute("""CREATE TABLE IF NOT EXISTS umpires(
        umpire TEXT PRIMARY KEY, season INT, n_games INT, n_calls INT, csae REAL,
        consistency REAL, rating REAL, updated TEXT)""")
    cols = {r[1] for r in c.execute("PRAGMA table_info(historical_games)")}
    for col in ("umpire_csae", "umpire_consistency"):
        if col not in cols:
            c.execute(f"ALTER TABLE historical_games ADD COLUMN {col} REAL")
    c.commit()


def cmd_ingest(start: str, end: str):
    c = sqlite3.connect(DB); c.execute("PRAGMA busy_timeout=30000"); ensure_schema(c)
    d, e = date.fromisoformat(start), date.fromisoformat(end)
    days = (e - d).days + 1
    rows = fetched = 0; t0 = time.time()
    while d <= e:
        ds = d.isoformat(); d += timedelta(days=1)
        df = fetch_day(ds)
        if df is None or "game_pk" not in df or df.empty:
            continue
        fetched += 1
        batch = []
        for gpk, g in df.groupby("game_pk"):
            m = game_metrics(g)
            if not m: continue
            ump = hp_umpire(gpk)
            if not ump: continue
            batch.append((int(gpk), ds, ump, m["n_calls"], m["n_strike"], m["n_inzone"],
                          m["n_correct"], m["run_impact"], m["auto_balls"], m["auto_strikes"]))
        if batch:
            c.executemany("""INSERT OR REPLACE INTO umpire_game_calls VALUES (?,?,?,?,?,?,?,?,?,?)""", batch)
            c.commit(); rows += len(batch)
        if fetched % 10 == 0:
            log.info("  ingested %d days, %d games (%.0fs)", fetched, rows, time.time() - t0)
    log.info("INGEST done: %d game-umpire rows over %d fetched days (%.0fs)", rows, fetched, time.time() - t0)
    c.close()


def cmd_features():
    """Point-in-time per-umpire tendencies → historical_games + umpires table."""
    c = sqlite3.connect(DB); c.execute("PRAGMA busy_timeout=30000"); ensure_schema(c)
    rows = c.execute("""SELECT game_pk, game_date, umpire, n_calls, n_strike, n_inzone, n_correct
                        FROM umpire_game_calls ORDER BY game_date, game_pk""").fetchall()
    if not rows:
        log.warning("no umpire_game_calls — run --ingest first"); return
    acc: dict = defaultdict(lambda: {"calls": 0, "strike": 0, "inzone": 0, "correct": 0, "games": 0})
    updates = []; latest: dict = {}
    for gpk, gdate, ump, n, ns, nz, nc in rows:
        season = int(str(gdate)[:4]); key = (ump, season); a = acc[key]
        # SNAPSHOT season-to-date BEFORE this game (no leakage), with EB shrinkage to league avg
        tc = a["calls"]
        csae = ((a["strike"] - a["inzone"]) + LG_CSAE * PRIOR_CALLS) / (tc + PRIOR_CALLS)
        cons = (a["correct"] + LG_ACC * PRIOR_CALLS) / (tc + PRIOR_CALLS)
        rating = max(0.1, min(0.9, 0.5 + csae * 4.0))   # +CSAE = bigger zone = pitcher-friendly
        updates.append((round(rating, 4), round(csae, 5), round(cons, 4), gpk))
        latest[ump] = (season, a["games"], tc, round(csae, 5), round(cons, 4), round(rating, 4))
        # advance accumulator with THIS game
        a["calls"] += n; a["strike"] += ns; a["inzone"] += nz; a["correct"] += nc; a["games"] += 1
    c.executemany("""UPDATE historical_games SET umpire_rating=?, umpire_csae=?, umpire_consistency=?
                     WHERE game_pk=?""", updates)
    for ump, (season, games, calls, csae, cons, rating) in latest.items():
        c.execute("""INSERT OR REPLACE INTO umpires VALUES (?,?,?,?,?,?,?,datetime('now'))""",
                  (ump, season, games + 1, calls, csae, cons, rating))
    c.commit()
    log.info("FEATURES: updated %d historical_games rows; %d umpires profiled", len(updates), len(latest))
    cmd_validate(c)
    c.close()


def cmd_validate(c=None):
    own = c is None
    if own: c = sqlite3.connect(DB)
    log.info("=== validation ===")
    for q, label in [
        ("SELECT COUNT(*), MIN(game_date), MAX(game_date) FROM umpire_game_calls", "umpire_game_calls"),
        ("SELECT COUNT(*) FROM umpires", "umpires profiled"),
    ]:
        log.info("  %s: %s", label, c.execute(q).fetchone())
    log.info("  top zones (umpires by CSAE):")
    for r in c.execute("SELECT umpire, n_games, csae, consistency, rating FROM umpires ORDER BY csae DESC LIMIT 5"):
        log.info("    %-22s games=%-3s csae=%+.4f cons=%.3f rating=%.3f", *r)
    nn = c.execute("SELECT COUNT(umpire_csae) FROM historical_games WHERE umpire_csae IS NOT NULL").fetchone()[0]
    log.info("  historical_games with umpire_csae: %d", nn)
    if own: c.close()


def cmd_arsenal():
    """Roll up per-pitcher pitch-type LOCATION profiles from cached pitches →
    frontend/exports/pitcher_arsenal.json (keyed by pitcher id → match homeSPId/awaySPId).
    Powers the interactive strike-zone Matchup Lab. Reads cache only (no network)."""
    files = sorted(PCACHE.glob("*.csv"))
    if not files:
        log.warning("no cached pitch CSVs — run --ingest first"); return
    cols = ["pitch_type", "pitch_name", "release_speed", "player_name", "pitcher",
            "plate_x", "plate_z", "sz_top", "sz_bot"]
    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(f, low_memory=False, usecols=lambda c: c in cols))
        except Exception:
            pass
    df = pd.concat(frames, ignore_index=True)
    df = df[df.pitch_type.notna() & df.pitcher.notna() & df.plate_x.notna() & df.plate_z.notna()]
    log.info("arsenal: %d pitches, %d pitchers", len(df), df.pitcher.nunique())
    out = {}
    for pid, g in df.groupby("pitcher"):
        total = len(g)
        if total < 50:
            continue
        # NOTE: player_name in this Savant export is the BATTER, not the pitcher — do not use it
        # as the SP name. We key by pitcher id; the frontend supplies the real SP name via id.
        nm = ""
        pitches = []
        for ptype, pg in g.groupby("pitch_type"):
            n = len(pg)
            if n < 8:
                continue
            inz = None
            if pg.sz_top.notna().any():
                inz = float(((pg.plate_x.abs() <= HALF_PLATE) & (pg.plate_z >= pg.sz_bot) & (pg.plate_z <= pg.sz_top)).mean())
            pitches.append({
                "type": str(ptype),
                "label": str(pg.pitch_name.dropna().iloc[0]) if pg.pitch_name.notna().any() else str(ptype),
                "usage": round(n / total, 3), "n": int(n),
                "px": round(float(pg.plate_x.mean()), 3), "pz": round(float(pg.plate_z.mean()), 3),
                "spread": round(float((float(pg.plate_x.std() or 0) + float(pg.plate_z.std() or 0)) / 2), 3),
                "velo": round(float(pg.release_speed.mean()), 1) if pg.release_speed.notna().any() else None,
                "zone": round(inz, 3) if inz is not None else None,
            })
        pitches.sort(key=lambda x: -x["usage"])
        if pitches:
            out[str(int(pid))] = {"name": nm, "n": total, "pitches": pitches}
    path = BASE / "frontend/exports/pitcher_arsenal.json"
    path.write_text(json.dumps(out))
    log.info("arsenal export: %d pitchers → %s (%d KB)", len(out), path.name, path.stat().st_size // 1024)


def cmd_batterzones():
    """Per-batter hot/cold map by Statcast zone (1-9 = 3x3 strike zone) using mean
    delta_run_exp (run value TO the batter). → frontend/exports/batter_zones.json
    keyed by batter id. Powers the Pitch-Zone Lab hot-zone overlay. Cache-only."""
    files = sorted(PCACHE.glob("*.csv"))
    if not files:
        log.warning("no cached pitches — run --ingest first"); return
    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(f, low_memory=False, usecols=lambda c: c in ("batter", "zone", "delta_run_exp")))
        except Exception:
            pass
    df = pd.concat(frames, ignore_index=True)
    df = df[df.batter.notna() & df.zone.notna() & df.delta_run_exp.notna() & df.zone.between(1, 9)]
    out = {}
    for bid, g in df.groupby("batter"):
        if len(g) < 60:
            continue
        zmap = {}
        for z, zg in g.groupby("zone"):
            if len(zg) >= 8:
                zmap[f"z{int(z)}"] = round(float(zg.delta_run_exp.mean()), 4)
        if len(zmap) >= 5:
            out[str(int(bid))] = zmap
    path = BASE / "frontend/exports/batter_zones.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    log.info("batter zones: %d batters → %s (%d KB)", len(out), path.name, path.stat().st_size // 1024)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ingest", action="store_true")
    ap.add_argument("--features", action="store_true")
    ap.add_argument("--arsenal", action="store_true", help="Build pitcher_arsenal.json from cached pitches")
    ap.add_argument("--batterzones", action="store_true", help="Build batter_zones.json (hot/cold by zone)")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--start", default="2026-03-01")
    ap.add_argument("--end", default=date.today().isoformat())
    a = ap.parse_args()
    if a.ingest: cmd_ingest(a.start, a.end)
    if a.features: cmd_features()
    if a.arsenal: cmd_arsenal()
    if a.batterzones: cmd_batterzones()
    if a.validate: cmd_validate()
    if not (a.ingest or a.features or a.arsenal or a.batterzones or a.validate):
        ap.print_help()


if __name__ == "__main__":
    main()
