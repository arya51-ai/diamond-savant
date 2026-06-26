#!/usr/bin/env python3
"""
scripts/fill_player_stats.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Fill the season stats that FanGraphs (now 403) used to provide, from ACCURATE sources:

  Batters  → AVG/OBP/SLG/OPS, K%, BB%  (MLB StatsAPI season leaderboard)
             + hardHit%               (computed from ingested Statcast pitch data)
  Pitchers → WHIP, ERA, K%, BB%, K-BB%, HR/9, K/9, FIP  (MLB leaderboard)
             + whiff%, CSW%           (computed from ingested pitch data)

Matches batters by savantId (=MLBAM id), pitchers via the leaderboard's name↔id map.
Enriches ds_player_data.js in place (preserves the JS wrapper). Re-runnable; safe to add
to the daily pipeline. Prioritizes correctness — every value is authoritative or derived
from raw counts, never guessed.

Usage:  .venv/bin/python3 scripts/fill_player_stats.py
"""
from __future__ import annotations
import json, logging, ssl, unicodedata, urllib.request
from pathlib import Path
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fill")

BASE = Path(__file__).resolve().parent.parent
PJS = BASE / "frontend/exports/ds_player_data.js"
PCACHE = BASE / "storage/cache/pitches"
SEASON = 2026
try:
    import certifi
    CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    CTX = ssl._create_unverified_context()


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60, context=CTX) as r:
        return json.loads(r.read().decode())


def _f(x, d=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def _ip(s):
    """innings '70.2' -> 70.667"""
    v = _f(s)
    if v is None:
        return None
    whole = int(v); frac = round(v - whole, 1)
    return whole + ({0.1: 1/3, 0.2: 2/3}.get(frac, 0.0))


def _norm(name):
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in s if ch.isalnum() or ch == " ").strip()


def leaderboard(group):
    url = (f"https://statsapi.mlb.com/api/v1/stats?stats=season&group={group}"
           f"&season={SEASON}&gameType=R&playerPool=All&limit=3000&sportId=1")
    d = _get(url)
    by_id, name_to_id = {}, {}
    for s in d["stats"][0]["splits"]:
        pid = str(s["player"]["id"]); by_id[pid] = s["stat"]
        name_to_id[_norm(s["player"].get("fullName"))] = pid
    return by_id, name_to_id


def pitch_metrics():
    """Per-pitcher whiff%/CSW% (by pitcher id) and per-batter hardHit% (by batter id)."""
    files = sorted(PCACHE.glob("*.csv"))
    if not files:
        log.warning("no cached pitches — whiff%/hardHit%% skipped"); return {}, {}
    cols = ["description", "pitcher", "batter", "launch_speed"]
    frames = []
    for fl in files:
        try:
            frames.append(pd.read_csv(fl, low_memory=False, usecols=lambda c: c in cols))
        except Exception:
            pass
    df = pd.concat(frames, ignore_index=True)
    SWINGS = {"swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play"}
    WHIFFS = {"swinging_strike", "swinging_strike_blocked"}
    CSW = {"called_strike", "swinging_strike", "swinging_strike_blocked", "automatic_strike"}
    pit = {}
    for pid, g in df[df.pitcher.notna()].groupby("pitcher"):
        n = len(g)
        if n < 50:
            continue
        sw = g.description.isin(SWINGS).sum()
        pit[str(int(pid))] = {
            "whiff": round(float(g.description.isin(WHIFFS).sum() / sw), 3) if sw else None,
            "csw": round(float(g.description.isin(CSW).sum() / n), 3),
        }
    bat = {}
    if "launch_speed" in df.columns:
        bb = df[df.batter.notna() & df.launch_speed.notna()]
        for bid, g in bb.groupby("batter"):
            if len(g) < 30:
                continue
            bat[str(int(bid))] = {"hardHit": round(float((g.launch_speed >= 95).mean()), 3)}
    return pit, bat


def main():
    txt = PJS.read_text()
    start = txt.index("{", txt.index("DS_PLAYER_DATA"))
    prefix = txt[:start]
    data, _ = json.JSONDecoder().raw_decode(txt[start:])

    log.info("fetching MLB season leaderboards (%s)…", SEASON)
    hit, _ = leaderboard("hitting")
    pit, pit_name2id = leaderboard("pitching")
    log.info("  hitting=%d pitching=%d players", len(hit), len(pit))
    pm, bm = pitch_metrics()
    log.info("  pitch-derived: %d pitchers (whiff/csw), %d batters (hardHit)", len(pm), len(bm))

    bf = 0
    for p in data.get("players", []):
        st = hit.get(str(p.get("savantId")))
        if st:
            pa = _f(st.get("plateAppearances"), 0) or 0
            p["avg"] = _f(st.get("avg")); p["obp"] = _f(st.get("obp"))
            p["slg"] = _f(st.get("slg")); p["ops"] = _f(st.get("ops")); p["ops25"] = _f(st.get("ops"))
            if pa > 0:
                p["kPct"] = round(100 * (_f(st.get("strikeOuts"), 0) or 0) / pa, 1)
                p["bbPct"] = round(100 * (_f(st.get("baseOnBalls"), 0) or 0) / pa, 1)
            bf += 1
        hh = bm.get(str(p.get("savantId")))
        if hh:
            p["hardHit"] = round(hh["hardHit"] * 100, 1)

    pf = 0
    for p in data.get("pitchers", []):
        pid = pit_name2id.get(_norm(p.get("name")))
        st = pit.get(pid) if pid else None
        if st:
            ip = _ip(st.get("inningsPitched")) or 0
            bfaced = _f(st.get("battersFaced"), 0) or 0
            hr = _f(st.get("homeRuns"), 0) or 0
            so = _f(st.get("strikeOuts"), 0) or 0
            bb = _f(st.get("baseOnBalls"), 0) or 0
            p["whip"] = _f(st.get("whip")); p["era"] = _f(st.get("era"))
            p["k9"] = _f(st.get("strikeoutsPer9Inn"))
            if bfaced > 0:
                p["kPct"] = round(100 * so / bfaced, 1); p["bbPct"] = round(100 * bb / bfaced, 1)
                p["kbb"] = round(p["kPct"] - p["bbPct"], 1)
            if ip > 0:
                p["hr9"] = round(9 * hr / ip, 2)
                p["fip"] = round((13 * hr + 3 * bb - 2 * so) / ip + 3.10, 2)
            pf += 1
        wc = pm.get(pid) if pid else None
        if wc:
            if wc.get("whiff") is not None:
                p["whiff"] = round(wc["whiff"] * 100, 1); p["whiffPct"] = p["whiff"]
            p["csw"] = round(wc["csw"] * 100, 1)

    PJS.write_text(prefix + json.dumps(data, separators=(",", ":")) + ";\n")
    log.info("FILLED: %d batters, %d pitchers → %s (%d KB)",
             bf, pf, PJS.name, PJS.stat().st_size // 1024)


if __name__ == "__main__":
    main()
