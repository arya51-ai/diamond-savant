#!/usr/bin/env python3
"""
backtest_ev_gt_p.py — Does the "EV > P" rule actually print?

"EV > P" is algebraically identical to P > 1/b (b = net odds): it ONLY fires on
longshots and gets easier the longer the price. So the real question is simply:
do long-priced HR bets earn money? Tested on REAL prices (hr_market_odds) vs REAL
outcomes (pitch cache, events==home_run).

Part A — market-wide: every real HR prop on dates we have both odds + outcomes,
         deduped per player-day (median price), binned by price. Max sample, no
         model dependency. Reveals the favorite-longshot bias directly.
Part B — our Homer signals only (leakage-free: maps train <2026-04-01, test after),
         same bins + the explicit EV>P split.
"""
import sqlite3, glob, re, os, statistics, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from homer_alignment import load_pitches, build_maps, alignment

BASE = Path(__file__).resolve().parent.parent
DB = BASE / "storage/db/ds_predictions.db"
PCACHE = BASE / "storage/cache/pitches"

def norm(name: str) -> str:
    n = name.strip()
    if "," in n:
        a, b = n.split(",", 1); n = f"{b.strip()} {a.strip()}"
    n = n.lower(); n = re.sub(r"[.’']", "", n)
    n = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", n)
    n = re.sub(r"[^a-z ]", " ", n)
    return re.sub(r"\s+", " ", n).strip()

def dec(o): o = float(o); return o/100 + 1 if o > 0 else 100/(-o) + 1

con = sqlite3.connect(DB)
pitch_dates = {os.path.basename(f)[:10] for f in glob.glob(str(PCACHE / "*.csv"))}
DERIV = ("&", " and ", "+", "combined", "combine")

# ── REAL ODDS per (date, player): median decimal across books/snapshots ──
odds_raw = {}
for date, player, o in con.execute("SELECT date, player, odds FROM hr_market_odds WHERE odds IS NOT NULL"):
    d = str(date)[:10]
    if d not in pitch_dates: continue
    pl = (player or "").lower()
    if any(x in pl for x in DERIV) or float(o) <= 0: continue
    odds_raw.setdefault((d, norm(player)), []).append(dec(o))
def anytime_price(decs):
    # A player-day mixes the anytime-HR line (~short) with 2+HR / season-leader
    # derivative lines (much longer). Keep only the anytime cluster: shortest price
    # plus anything within 2.5x of it; the derivatives sit far above that.
    m = min(decs)
    return statistics.median([d for d in decs if d <= m * 2.5])
odds = {k: anytime_price(v) for k, v in odds_raw.items()}
test_dates = sorted({k[0] for k in odds})
print(f"test dates (odds AND outcomes): {len(test_dates)}  -> {test_dates[0]}..{test_dates[-1]}")

# ── REAL OUTCOMES per (date, name): did the batter homer that day ──
outcome = {}
for d in test_dates:
    df = pd.read_csv(PCACHE / f"{d}.csv", usecols=["batter", "player_name", "events"])
    grp = df.groupby("batter").agg(name=("player_name", lambda s: s.value_counts().index[0]),
                                    hr=("events", lambda s: int((s == "home_run").any())))
    for _, r in grp.iterrows():
        outcome[(d, norm(r["name"]))] = r["hr"]

def report(rows, label):
    n = len(rows);
    if not n: return
    hr = sum(h for _, h in rows)/n
    avgdec = sum(dd for dd, _ in rows)/n
    roi = sum((dd*h - 1) for dd, h in rows)/n
    impl = sum(1/dd for dd, _ in rows)/n
    print(f"  {label:<22} n={n:<5} HR%={hr*100:4.1f}  impl%={impl*100:4.1f}  "
          f"avg=+{(avgdec-1)*100:4.0f}  flatROI={roi*100:+6.1f}%")

BUCKETS = [(1,3,"<+200"),(3,4,"+200-300"),(4,5.5,"+300-450"),
           (5.5,8,"+450-700"),(8,12,"+700-1100"),(12,99,"+1100+")]

# ── PART A: market-wide (every prop on a player who actually played) ──
paired = [(odds[k], outcome[k]) for k in odds if k in outcome]
print(f"\n=== PART A — ALL real HR props, {len(paired)} graded player-days ===")
print(f"  overall: HR%={sum(h for _,h in paired)/len(paired)*100:.1f}  "
      f"flatROI={sum(d*h-1 for d,h in paired)/len(paired)*100:+.1f}%   (vig makes ~ -5% the 'fair' baseline)")
for lo,hi,lab in BUCKETS:
    report([(d,h) for d,h in paired if lo<=d<hi], lab)
print("  ^ longshots (+450 and up) are the region where the EV>P rule fires.")

# ── PART B: Homer signals only, leakage-free (train Mar+Apr <2026-05-01) ──
CUT = "2026-05-01"
allp = load_pitches(["game_date","game_pk","batter","player_name","pitcher","zone",
                     "events","estimated_woba_using_speedangle"])
allp["game_date"] = allp.game_date.astype(str)
pf, bp, _ = build_maps(allp[allp.game_date < CUT])
btest = allp[allp.game_date.isin([d for d in test_dates if d >= CUT])].copy()
nameof = btest.groupby("batter")["player_name"].agg(lambda s: s.value_counts().index[0]).to_dict()
g = (btest.groupby(["game_date","game_pk","batter"])
        .agg(pitcher=("pitcher", lambda s: s.value_counts().index[0]),
             hr=("events", lambda s: int((s=="home_run").any()))).reset_index())
g["align"] = [alignment(p,b,pf,bp) for p,b in zip(g.pitcher,g.batter)]
g = g.dropna(subset=["align"])
g["rank"] = g.groupby("game_date")["align"].rank(ascending=False, method="first")
g["name"] = g.batter.map(lambda b: norm(nameof.get(b,"")))
g["dec"] = [odds.get((d,n)) for d,n in zip(g.game_date,g.name)]
print(f"\n[Part B diag] test dates {[d for d in test_dates if d>=CUT]} | batter-games {len(g)} | "
      f"top-15 signals {len(g[g['rank']<=15])} | matched to odds {len(g[(g['rank']<=15)&g['dec'].notna()])}")
signals = g[(g["rank"]<=15) & g["dec"].notna()]
pr = [(r.dec, r.hr) for r in signals.itertuples()]
print(f"=== PART B — top-15/day HOMER signals w/ a real price (leakage-free, test {CUT}+): {len(pr)} bets ===")
for lo,hi,lab in BUCKETS:
    report([(d,h) for d,h in pr if lo<=d<hi], lab)
# explicit EV>P split: top-pick model P ~22% -> EV>P at odds > ~+355 (b>4.55)
print("  -- EV>P split (model P~22% -> rule fires above ~+355):")
report([(d,h) for d,h in pr if d<=4.55], "EV<=P (<=+355)")
report([(d,h) for d,h in pr if d>4.55], "EV>P  (>+355) RULE")
