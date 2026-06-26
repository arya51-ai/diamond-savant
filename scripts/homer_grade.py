#!/usr/bin/env python3
"""
scripts/homer_grade.py  —  close the loop on Homer Alignment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The backtest validated alignment→HR at the pitch level. This grades it the way you'd
actually BET it — top daily signals vs whether the batter homered in that game — and logs
today's signals so a real production track record accumulates.

  --validate : point-in-time per-game sim. Maps from < cutoff; for each test day, rank that
               day's (batter vs the SP he mostly faced) matchups by alignment, take top-N,
               grade "did the batter homer in that game". Reports top-N HR% vs base + lift.
  --log-today: append today's homer_alignment board top signals to storage/homer_signals_log.csv (pending).
  --grade    : grade logged signals whose game day is past, from the ingested pitch data; print the
               cumulative LIVE record (top-pick HR% vs base).

Usage: .venv/bin/python3 scripts/homer_grade.py --validate [--cutoff 2026-05-01] [--topn 10]
       .venv/bin/python3 scripts/homer_grade.py --log-today
       .venv/bin/python3 scripts/homer_grade.py --grade
"""
from __future__ import annotations
import argparse, csv, json, logging, sys
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from homer_alignment import load_pitches, build_maps, alignment  # reuse the engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("homer_grade")
BASE = Path(__file__).resolve().parent.parent
PCACHE = BASE / "storage/cache/pitches"
LOG_CSV = BASE / "storage/homer_signals_log.csv"


def cmd_validate(cutoff, topn):
    df = load_pitches(["game_date", "game_pk", "batter", "pitcher", "zone",
                       "events", "estimated_woba_using_speedangle"])
    df["game_date"] = df.game_date.astype(str)
    pf, bp, _ = build_maps(df[df.game_date < cutoff])
    test = df[df.game_date >= cutoff]
    # per (game, batter): the SP he mostly faced + did he homer that game
    g = (test.groupby(["game_date", "game_pk", "batter"])
             .agg(pitcher=("pitcher", lambda s: s.value_counts().index[0]),
                  hr=("events", lambda s: int((s == "home_run").any())))
             .reset_index())
    g["align"] = [alignment(p, b, pf, bp) for p, b in zip(g.pitcher, g.batter)]
    g = g.dropna(subset=["align"])
    base = g.hr.mean()
    # rank within each day, flag top-N signals
    g["rank"] = g.groupby("game_date")["align"].rank(ascending=False, method="first")
    signals = g[g["rank"] <= topn]
    print("\n" + "=" * 64)
    print(f"  HOMER BOARD — PER-GAME PICK SIM (train <{cutoff} → test ≥{cutoff})")
    print(f"  'did the batter homer in that game' · top-{topn} alignment signals per day")
    print("=" * 64)
    print(f"  test batter-games scored : {len(g)}   base HR/game = {base*100:.2f}%")
    print(f"  top-{topn} daily signals    : {len(signals)} bets   HR rate = {signals.hr.mean()*100:.2f}%   "
          f"LIFT = {signals.hr.mean()/base:.2f}x")
    for k in (3, 5):
        pk = g[g["rank"] <= k]
        print(f"  top-{k} daily signals      : {len(pk)} bets   HR rate = {pk.hr.mean()*100:.2f}%   "
              f"LIFT = {pk.hr.mean()/base:.2f}x")
    # rough break-even reference: typical HR prop ~ +350 (≈22% implied)
    print(f"\n  reference: HR props price ~+300/+400 (≈20-25% implied). Top-{topn} hit "
          f"{signals.hr.mean()*100:.1f}% — {'ABOVE' if signals.hr.mean()>0.22 else 'below'} a +350 break-even.")
    print("=" * 64)


def cmd_log_today():
    ha = BASE / "frontend/exports/homer_alignment.json"
    if not ha.exists():
        log.warning("no homer_alignment.json — run homer_alignment.py --today first"); return
    board = (json.loads(ha.read_text()).get("board") or [])[:15]
    today = date.today().isoformat()
    LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if LOG_CSV.exists():
        for r in csv.DictReader(LOG_CSV.open()):
            existing.add((r["date"], r["batter_id"], str(r["pitcher"])))
    new = 0
    write_header = not LOG_CSV.exists()
    with LOG_CSV.open("a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["date", "batter", "batter_id", "pitcher", "game", "score", "result"])
        for m in board:
            key = (today, str(m["batter_id"]), str(m["pitcher"]))
            if key in existing:
                continue
            w.writerow([today, m["batter"], m["batter_id"], m["pitcher"], m["game"], m["score"], "pending"])
            new += 1
    log.info("logged %d Homer signals for %s → %s", new, today, LOG_CSV.name)


def cmd_grade():
    if not LOG_CSV.exists():
        log.warning("no signal log yet"); return
    rows = list(csv.DictReader(LOG_CSV.open()))
    today = date.today().isoformat()
    # HR sets by date from cached pitches (batter ids who homered that day)
    hr_by_date = {}
    def hr_set(d):
        # Returns (resolved, hr_id_set). resolved=False means the pitch cache for that day is
        # absent/unreadable, so we must NOT grade — marking a signal "no" on missing data would
        # permanently corrupt the live record with false misses.
        if d in hr_by_date:
            return hr_by_date[d]
        p = PCACHE / f"{d}.csv"
        resolved, s = False, set()
        if p.exists():
            try:
                df = pd.read_csv(p, low_memory=False, usecols=lambda c: c in ("batter", "events"))
                s = set(df[df.events == "home_run"].batter.dropna().astype(int).astype(str))
                resolved = True
            except Exception as e:
                log.warning("could not read pitch cache for %s (%s) — leaving signals pending", d, e)
        hr_by_date[d] = (resolved, s)
        return hr_by_date[d]
    graded = 0
    skipped = 0
    for r in rows:
        if r["result"] == "pending" and r["date"] < today:
            resolved, hrs = hr_set(r["date"])
            if not resolved:
                skipped += 1
                continue  # cache not ingested yet — stay pending, grade on a later run
            r["result"] = "HR" if r["batter_id"] in hrs else "no"
            graded += 1
    if skipped:
        log.warning("%d pick(s) left pending — no pitch cache yet for their game day "
                    "(run scripts/ingest_pitches.py --ingest for those dates)", skipped)
    with LOG_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "batter", "batter_id", "pitcher", "game", "score", "result"])
        w.writeheader(); w.writerows(rows)
    settled = [r for r in rows if r["result"] in ("HR", "no")]
    if settled:
        hr = sum(1 for r in settled if r["result"] == "HR")
        print(f"LIVE Homer-board record: {hr}/{len(settled)} signals homered = {100*hr/len(settled):.1f}%"
              f"  (graded {graded} new today)")
    else:
        print(f"graded {graded}; no settled signals yet (need a past game day in the log)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--log-today", action="store_true")
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--cutoff", default="2026-05-01")
    ap.add_argument("--topn", type=int, default=10)
    a = ap.parse_args()
    if a.validate: cmd_validate(a.cutoff, a.topn)
    if getattr(a, "log_today"): cmd_log_today()
    if a.grade: cmd_grade()
    if not (a.validate or a.log_today or a.grade):
        ap.print_help()


if __name__ == "__main__":
    main()
