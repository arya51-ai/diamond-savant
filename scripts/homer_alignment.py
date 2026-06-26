#!/usr/bin/env python3
"""
scripts/homer_alignment.py  —  "Homer Alignment" module (new; does not touch umpire/ABS work)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Idea: a pitcher who LIVES where a batter does DAMAGE = elevated HR risk.

  pitcher location map  : per pitcher, share of pitches by Statcast zone (1-9)         -> where he throws
  batter power map      : per batter, xwOBACON (est. wOBA on contact) by zone (1-9)     -> where he crushes
  ALIGNMENT(B,P)        : weighted dot product  Σ_z  pitcher_freq[z] · batter_power[z]   -> HR-danger exposure

The honest question: does ALIGNMENT predict HR *beyond* "good power hitters homer a lot"?
The backtest answers it with a TRAIN/TEST time split (no leakage) + a confound control
(does alignment add signal within batter-power tiers?).

Usage:
  .venv/bin/python3 scripts/homer_alignment.py --backtest [--cutoff 2026-05-01]
  .venv/bin/python3 scripts/homer_alignment.py --today        # ranked matchups + export (TODO wires after backtest)
"""
from __future__ import annotations
import argparse, json, logging
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("homer")

BASE = Path(__file__).resolve().parent.parent
PCACHE = BASE / "storage/cache/pitches"
ZONES = list(range(1, 10))
LG_XWOBACON = 0.370          # league-ish xwOBA on contact
PRIOR_LG = 40                # batted-ball prior toward league (sparse batters)
PRIOR_ZONE = 12              # per-zone prior toward batter's own overall (sparse zones)


def load_pitches(cols):
    files = sorted(PCACHE.glob("*.csv"))
    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(f, low_memory=False, usecols=lambda c: c in cols))
        except Exception:
            pass
    return pd.concat(frames, ignore_index=True)


def build_maps(df):
    """Returns (pitcher_freq{pid:{z:freq}}, batter_power{bid:{z:xwobacon}}, batter_overall{bid:xwobacon})."""
    inz = df[df.zone.isin(ZONES)]
    # pitcher location: share of in-zone pitches per zone
    pf = {}
    for pid, g in inz.groupby("pitcher"):
        if len(g) < 100:
            continue
        vc = g.zone.value_counts(normalize=True)
        pf[int(pid)] = {int(z): float(vc.get(z, 0.0)) for z in ZONES}
    # batter power: xwOBACON by zone, shrunk
    bb = inz[inz.estimated_woba_using_speedangle.notna()]
    overall = {}
    for bid, g in bb.groupby("batter"):
        n = len(g)
        overall[int(bid)] = (g.estimated_woba_using_speedangle.sum() + LG_XWOBACON * PRIOR_LG) / (n + PRIOR_LG)
    bp = {}
    for bid, g in bb.groupby("batter"):
        ov = overall.get(int(bid), LG_XWOBACON)
        zmap = {}
        for z in ZONES:
            zg = g[g.zone == z].estimated_woba_using_speedangle
            zmap[z] = float((zg.sum() + ov * PRIOR_ZONE) / (len(zg) + PRIOR_ZONE))
        if g.shape[0] >= 25:   # need a real batted-ball sample
            bp[int(bid)] = zmap
    return pf, bp, {int(k): float(v) for k, v in overall.items()}


def alignment(pid, bid, pf, bp):
    P, B = pf.get(int(pid)), bp.get(int(bid))
    if not P or not B:
        return None
    return float(sum(P[z] * B[z] for z in ZONES))


def backtest(cutoff):
    df = load_pitches(["game_date", "game_pk", "at_bat_number", "batter", "pitcher",
                       "zone", "events", "estimated_woba_using_speedangle"])
    df["game_date"] = df.game_date.astype(str)
    train = df[df.game_date < cutoff]
    test = df[df.game_date >= cutoff]
    log.info("train pitches=%d (<%s)  test pitches=%d", len(train), cutoff, len(test))
    pf, bp, overall = build_maps(train)
    log.info("train maps: %d pitchers, %d batters", len(pf), len(bp))

    # one row per TEST plate appearance
    pa = (test.groupby(["game_pk", "at_bat_number"])
              .agg(batter=("batter", "first"), pitcher=("pitcher", "first"),
                   hr=("events", lambda s: int((s == "home_run").any())))
              .reset_index())
    pa["align"] = [alignment(p, b, pf, bp) for p, b in zip(pa.pitcher, pa.batter)]
    pa["bpow"] = pa.batter.map(overall)
    pa = pa.dropna(subset=["align", "bpow"])
    n, hr = len(pa), int(pa.hr.sum())
    base = hr / n
    log.info("scored test PAs=%d  HRs=%d  base HR/PA=%.4f", n, hr, base)

    # point-biserial correlation align vs HR
    r = float(np.corrcoef(pa["align"].to_numpy(), pa["hr"].to_numpy())[0, 1])
    r_pow = float(np.corrcoef(pa["bpow"].to_numpy(), pa["hr"].to_numpy())[0, 1])
    print("\n" + "=" * 64)
    print(f"  HOMER ALIGNMENT BACKTEST  (train <{cutoff}  →  test ≥{cutoff})")
    print("=" * 64)
    print(f"  test PAs={n}  HRs={hr}  base={base*100:.2f}% HR/PA")
    print(f"  corr(alignment, HR) = {r:+.4f}   corr(batter_power, HR) = {r_pow:+.4f}")

    def bins(col, label):
        q = pd.qcut(pa[col], 5, labels=False, duplicates="drop")
        print(f"\n  HR rate by {label} quintile (1=low … 5=high):")
        for b in sorted(pd.unique(q.dropna())):
            m = q == b
            print(f"    Q{int(b)+1}: n={int(m.sum()):5d}  HR%={pa.hr[m].mean()*100:5.2f}  (lift {pa.hr[m].mean()/base:.2f}x)")
    bins("align", "ALIGNMENT")
    bins("bpow", "batter power (confound)")

    # CONFOUND CONTROL: does alignment add signal WITHIN batter-power tiers?
    print("\n  CONFOUND CONTROL — HR% by alignment tertile, within batter-power tertile:")
    pa["pow_t"] = pd.qcut(pa.bpow, 3, labels=["lowPow", "midPow", "hiPow"], duplicates="drop")
    pa["aln_t"] = pd.qcut(pa["align"], 3, labels=["lowAln", "midAln", "hiAln"], duplicates="drop")
    tab = pa.pivot_table(index="pow_t", columns="aln_t", values="hr", aggfunc="mean", observed=True) * 100
    print(tab.round(2).to_string())
    print("  → if HR% rises left→right WITHIN each power row, alignment adds real signal beyond power.")

    # logistic: HR ~ power + alignment  (does alignment survive controlling for power?)
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        X = pa[["bpow", "align"]].to_numpy(); y = pa.hr.to_numpy()
        Xs = (X - X.mean(0)) / X.std(0)
        lr = LogisticRegression().fit(Xs, y)
        auc_both = roc_auc_score(y, lr.predict_proba(Xs)[:, 1])
        auc_pow = roc_auc_score(y, LogisticRegression().fit(Xs[:, [0]], y).predict_proba(Xs[:, [0]])[:, 1])
        auc_aln = roc_auc_score(y, LogisticRegression().fit(Xs[:, [1]], y).predict_proba(Xs[:, [1]])[:, 1])
        print(f"\n  AUC(HR):  power-only={auc_pow:.4f}  alignment-only={auc_aln:.4f}  both={auc_both:.4f}")
        print(f"  logistic coefs (standardized): power={lr.coef_[0][0]:+.3f}  alignment={lr.coef_[0][1]:+.3f}")
        print(f"  → alignment coef >0 controlling for power = it adds independent HR signal.")
    except Exception as e:
        print("  (logistic step skipped:", e, ")")
    print("=" * 64)


def _norm(s):
    import unicodedata
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    return "".join(c for c in s if c.isalnum() or c == " ").strip()


SC2GAME = {"AZ": "ARI", "ATH": "OAK"}   # Statcast → game abbreviation


def batter_teams(df):
    """Map batter id → game-style team abbrev, from pitch data (inning_topbot + home/away_team)."""
    bteam = np.where(df.inning_topbot == "Top", df.away_team, df.home_team)
    s = pd.Series(bteam, index=df.index).map(lambda t: SC2GAME.get(t, t))
    tmp = pd.DataFrame({"batter": df.batter, "team": s}).dropna()
    return {int(b): g.team.mode().iloc[0] for b, g in tmp.groupby("batter") if len(g)}


def cmd_today():
    """Export homer_alignment.json = {pairs:{sp:{bat:score}}, board:[ranked matchups]}.
    pairs powers the Pitch-Zone Lab badge for any batter; board is the live, full-roster
    Top Homer Signals list (each row → click → the Lab graphic for that pitcher×batter)."""
    df = load_pitches(["game_date", "game_pk", "at_bat_number", "batter", "pitcher", "zone",
                       "events", "estimated_woba_using_speedangle", "inning_topbot", "home_team", "away_team"])
    pf, bp, overall = build_maps(df)
    bteam = batter_teams(df)
    log.info("season maps: %d pitchers, %d batters; team map: %d batters", len(pf), len(bp), len(bteam))
    txt = (BASE / "frontend/exports/ds_player_data.js").read_text()
    pdata, _ = json.JSONDecoder().raw_decode(txt[txt.index("{", txt.index("DS_PLAYER_DATA")):])
    games, players = pdata.get("games", []), pdata.get("players", [])
    id2name = {int(p["savantId"]): p["name"] for p in players if p.get("savantId") and p.get("name")}

    sp_ids = {int(g[k]) for g in games for k in ("homeSPId", "awaySPId") if g.get(k)}
    pairs = [(sp, bid, alignment(sp, bid, pf, bp)) for sp in sp_ids for bid in bp]
    pairs = [(sp, bid, a) for sp, bid, a in pairs if a is not None]
    if not pairs:
        log.warning("no scorable pairs (SP ids not in pitch maps?)"); return
    raws = np.array([a for _, _, a in pairs])
    out, score_of = {}, {}
    for sp, bid, a in pairs:
        s = round(float((raws < a).mean() * 100))
        out.setdefault(str(sp), {})[str(bid)] = s
        score_of[(sp, bid)] = s

    # full-roster ranked board: each today's SP × opposing-team qualified batters
    board = []
    for g in games:
        gpk = g.get("gamePk"); glabel = f"{g.get('away')}@{g.get('home')}"
        for sp_id, sp_name, opp in [(g.get("homeSPId"), g.get("homeSP"), g.get("away")),
                                    (g.get("awaySPId"), g.get("awaySP"), g.get("home"))]:
            if not sp_id:
                continue
            for bid in bp:
                if bteam.get(bid) != opp:
                    continue
                s = score_of.get((int(sp_id), bid))
                if s is None or bid not in id2name:
                    continue
                board.append({"batter": id2name[bid], "batter_id": int(bid), "pitcher": sp_name,
                              "pitcher_id": int(sp_id), "team": opp, "game": glabel,
                              "gamePk": gpk, "score": s})
    board.sort(key=lambda m: -m["score"])
    payload = {"pairs": out, "board": board[:60]}
    (BASE / "frontend/exports/homer_alignment.json").write_text(json.dumps(payload, separators=(",", ":")))
    log.info("exported homer_alignment.json: %d SP×batter pairs, %d board matchups", len(pairs), len(board))

    print("\n" + "=" * 66)
    print("  TOP HOMER-ALIGNMENT PICKS — TODAY (full rosters · elevated HR probability)")
    print("=" * 66)
    print(f"  {'BATTER':20s} {'vs PITCHER':20s} {'GAME':10s} {'ALIGN':>6s}")
    for m in board[:18]:
        print(f"  {m['batter'][:20]:20s} {m['pitcher'][:20]:20s} {m['game']:10s} {m['score']:5.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--today", action="store_true")
    ap.add_argument("--cutoff", default="2026-05-01")
    a = ap.parse_args()
    if a.backtest:
        backtest(a.cutoff)
    if a.today:
        cmd_today()
    if not (a.backtest or a.today):
        ap.print_help()


if __name__ == "__main__":
    main()
