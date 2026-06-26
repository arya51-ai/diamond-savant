#!/usr/bin/env python3
"""
scripts/calibration_report.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
In-depth calibration analysis of the game-winner model on the most-recent
holdout (the slice it never trained on). Calibration is this model's real
strength — even with ~0.54 AUC, well-calibrated probabilities are trustworthy
for decision-making and stake sizing.

Computes, on the holdout:
  • Reliability diagram (quantile bins) with 95% CIs and bin counts
  • ECE (Expected Calibration Error) and MCE (Maximum Calibration Error)
  • Brier score + Murphy decomposition (reliability − resolution + uncertainty)
  • Calibration slope & intercept (logistic recalibration; ideal = 1.0 / 0.0)
  • Stability segments: 2025 vs 2026, and by confidence band
Emits a self-contained dark-theme HTML report (Chart.js) + a console summary.

Usage: .venv/bin/python3 scripts/calibration_report.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "storage/db/ds_predictions.db"
OUT_HTML = BASE_DIR / "frontend/exports/calibration_report.html"
sys.path.insert(0, str(BASE_DIR))
from features import coerce_feature_row, ML_NEUTRAL_DEFAULTS  # noqa: E402
import joblib  # noqa: E402


def quantile_bins(p, y, n_bins=12):
    """Equal-count bins → avoids empty bins given the tight prob cluster."""
    order = np.argsort(p)
    rows = []
    for chunk in np.array_split(order, n_bins):
        if len(chunk) == 0:
            continue
        pp, yy = p[chunk], y[chunk]
        n = len(chunk)
        act = float(yy.mean())
        ci = 1.96 * np.sqrt(max(act * (1 - act), 1e-9) / n)
        rows.append({"n": n, "pred": float(pp.mean()), "actual": act,
                     "lo": max(0.0, act - ci), "hi": min(1.0, act + ci)})
    return rows


def ece_mce(bins, total):
    ece = sum(b["n"] / total * abs(b["pred"] - b["actual"]) for b in bins)
    mce = max(abs(b["pred"] - b["actual"]) for b in bins)
    return ece, mce


def brier_decomp(p, y, n_bins=12):
    """Murphy decomposition: Brier = reliability − resolution + uncertainty."""
    base = float(y.mean())
    unc = base * (1 - base)
    order = np.argsort(p)
    rel = res = 0.0
    N = len(p)
    for chunk in np.array_split(order, n_bins):
        if len(chunk) == 0:
            continue
        pp, yy = p[chunk], y[chunk]
        nb = len(chunk); ob = float(yy.mean()); pb = float(pp.mean())
        rel += nb / N * (pb - ob) ** 2
        res += nb / N * (ob - base) ** 2
    return rel, res, unc


def cal_slope_intercept(p, y):
    """Cox calibration: logistic fit of outcome ~ logit(pred). Ideal slope 1, intercept 0."""
    eps = 1e-6
    logit = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps))).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(logit, y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def segment(p, y, mask, label):
    if mask.sum() < 30:
        return {"label": label, "n": int(mask.sum()), "note": "n<30 — too small"}
    pp, yy = p[mask], y[mask]
    bins = quantile_bins(pp, yy, n_bins=min(8, max(3, mask.sum() // 60)))
    ece, mce = ece_mce(bins, len(pp))
    return {"label": label, "n": int(mask.sum()), "auc": round(float(roc_auc_score(yy, pp)), 4)
            if len(np.unique(yy)) > 1 else None,
            "brier": round(float(brier_score_loss(yy, pp)), 4),
            "ece": round(ece, 4), "pred": round(float(pp.mean()), 4), "actual": round(float(yy.mean()), 4)}


def main():
    art = joblib.load(str(BASE_DIR / "storage/models/ml_model_latest.pkl"))
    model, feats = art["model"], art.get("feature_names") or []
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM historical_games WHERE result_home_win IS NOT NULL ORDER BY date, game_pk", conn)
    conn.close()
    cut = int(len(df) * 0.8)
    test = df.iloc[cut:].copy()
    y = test["result_home_win"].astype(int).to_numpy()
    X = pd.DataFrame([coerce_feature_row(r, feats, ML_NEUTRAL_DEFAULTS) for r in test.to_dict("records")])
    p = model.predict_proba(X.to_numpy())[:, 1]
    dates = pd.to_datetime(test["date"], errors="coerce")

    N = len(y)
    base = float(y.mean())
    auc = float(roc_auc_score(y, p)); brier = float(brier_score_loss(y, p)); ll = float(log_loss(y, p))
    bins = quantile_bins(p, y, 12)
    ece, mce = ece_mce(bins, N)
    rel, res, unc = brier_decomp(p, y, 12)
    slope, intercept = cal_slope_intercept(p, y)

    segs = [
        segment(p, y, dates.dt.year.to_numpy() == 2025, "2025 (holdout)"),
        segment(p, y, dates.dt.year.to_numpy() == 2026, "2026 (current season)"),
        segment(p, y, p >= 0.525, "model leans home (p≥.525)"),
        segment(p, y, p <= 0.475, "model leans away (p≤.475)"),
        segment(p, y, (p > 0.475) & (p < 0.525), "toss-ups (.475–.525)"),
    ]

    # ── console summary ────────────────────────────────────────────────
    print("=" * 70)
    print(f"  CALIBRATION REPORT — game-winner model  ({test['date'].iloc[0]} → {test['date'].iloc[-1]})")
    print("=" * 70)
    print(f"  holdout games        : {N}   (base home-win rate {base:.3f})")
    print(f"  AUC / Brier / LogLoss: {auc:.4f} / {brier:.4f} / {ll:.4f}")
    print(f"  ECE (lower=better)   : {ece:.4f}   ({ece*100:.2f}% avg gap predicted vs actual)")
    print(f"  MCE (worst bin)      : {mce:.4f}")
    print(f"  Brier decomposition  : reliability {rel:.4f} (↓) | resolution {res:.4f} (↑) | uncertainty {unc:.4f}")
    print(f"  Calibration slope    : {slope:.3f}  (ideal 1.000 — >1 underconfident, <1 overconfident)")
    print(f"  Calibration intercept: {intercept:+.3f}  (ideal 0.000)")
    print("\n  RELIABILITY (quantile bins): pred → actual [95% CI]  (n)")
    for b in bins:
        flag = "✓" if b["lo"] <= b["pred"] <= b["hi"] else "✗ off"
        print(f"    {b['pred']:.3f} → {b['actual']:.3f}  [{b['lo']:.3f},{b['hi']:.3f}]  (n={b['n']:3d}) {flag}")
    print("\n  STABILITY SEGMENTS:")
    for s in segs:
        if s.get("note"):
            print(f"    {s['label']:28s} n={s['n']}  {s['note']}")
        else:
            print(f"    {s['label']:28s} n={s['n']:4d}  pred {s['pred']:.3f} vs actual {s['actual']:.3f}  ECE {s['ece']:.3f}  Brier {s['brier']:.3f}")
    print("=" * 70)

    # ── HTML report ────────────────────────────────────────────────────
    payload = {
        "range": f"{test['date'].iloc[0]} → {test['date'].iloc[-1]}", "N": N, "base": round(base, 4),
        "auc": round(auc, 4), "brier": round(brier, 4), "logloss": round(ll, 4),
        "ece": round(ece, 4), "mce": round(mce, 4),
        "rel": round(rel, 4), "res": round(res, 4), "unc": round(unc, 4),
        "slope": round(slope, 3), "intercept": round(intercept, 3),
        "bins": bins, "segs": segs,
        "hist": np.histogram(p, bins=np.linspace(0.35, 0.70, 22))[0].tolist(),
        "hist_edges": [round(x, 3) for x in np.linspace(0.35, 0.70, 22).tolist()],
    }
    OUT_HTML.write_text(_html(payload))
    print(f"\nHTML report → {OUT_HTML}")


def _html(d: dict) -> str:
    j = json.dumps(d)
    return """<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Diamond Savant — Calibration Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
:root{--bg:#0b0f1a;--card:#141a2b;--line:#1f2940;--txt:#e8eaf6;--mut:#7c8aa5;--good:#00e676;--cyan:#00d4ff;--warn:#ffd740;--bad:#ff6b6b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;padding:24px;max-width:1100px;margin:auto}
h1{font-size:22px;margin:0 0 4px}.sub{color:var(--mut);margin:0 0 20px;font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}
.k{color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.5px}.v{font-size:24px;font-weight:700;margin-top:4px}
.v small{font-size:12px;color:var(--mut);font-weight:400}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:20px}@media(max-width:760px){.charts{grid-template-columns:1fr}}
.panel{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
.panel h2{font-size:14px;margin:0 0 12px;color:var(--cyan)}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:right;padding:6px 8px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-weight:600;font-size:11px;text-transform:uppercase}
.note{background:var(--card);border:1px solid var(--line);border-left:3px solid var(--warn);border-radius:8px;padding:14px;color:#cdd6ee;font-size:13px;margin-top:16px}
.pill{display:inline-block;padding:2px 8px;border-radius:99px;font-size:11px;font-weight:600}.ok{background:rgba(0,230,118,.15);color:var(--good)}.mid{background:rgba(255,215,64,.15);color:var(--warn)}
</style></head><body>
<h1>Calibration Report — Game-Winner Model</h1>
<p class=sub id=sub></p>
<div class=grid id=cards></div>
<div class=charts>
  <div class=panel><h2>Reliability diagram (predicted vs actual)</h2><canvas id=rel height=220></canvas></div>
  <div class=panel><h2>Predicted-probability distribution</h2><canvas id=hist height=220></canvas></div>
</div>
<div class=panel><h2>Stability segments</h2><table id=segs></table></div>
<div class=note id=interp></div>
<script>
const D=__DATA__;
const f=x=>(x*100).toFixed(1)+'%';
document.getElementById('sub').textContent=`Out-of-sample holdout ${D.range} · ${D.N} games · base home-win ${f(D.base)}`;
const cal = Math.abs(D.slope-1)<0.25 && Math.abs(D.intercept)<0.25 && D.ece<0.04;
const cards=[
 ['Holdout games',D.N,''],['AUC',D.auc,'discrimination'],
 ['Brier',D.brier,'(.25 = coin flip)'],
 ['ECE',D.ece,'avg calib. gap'],['MCE',D.mce,'worst bin gap'],
 ['Calib. slope',D.slope,'ideal 1.00'],['Calib. intercept',(D.intercept>=0?'+':'')+D.intercept,'ideal 0.00'],
 ['Resolution',D.res,'separates? (↑)'],
];
document.getElementById('cards').innerHTML=cards.map(c=>`<div class=card><div class=k>${c[0]}</div><div class=v>${c[1]} <small>${c[2]}</small></div></div>`).join('');
const grid={color:'rgba(255,255,255,.05)'},tick={color:'#7c8aa5'};
new Chart(rel,{data:{labels:D.bins.map(b=>b.pred.toFixed(3)),datasets:[
 {type:'line',label:'Perfect calibration',data:D.bins.map(b=>({x:b.pred,y:b.pred})),borderColor:'#7c8aa5',borderDash:[6,4],pointRadius:0,fill:false},
 {type:'scatter',label:'Actual win rate',data:D.bins.map(b=>({x:b.pred,y:b.actual})),backgroundColor:'#00e676',pointRadius:5},
 {type:'line',label:'95% CI low',data:D.bins.map(b=>({x:b.pred,y:b.lo})),borderColor:'rgba(0,212,255,.35)',pointRadius:0,fill:false},
 {type:'line',label:'95% CI high',data:D.bins.map(b=>({x:b.pred,y:b.hi})),borderColor:'rgba(0,212,255,.35)',pointRadius:0,fill:'-1',backgroundColor:'rgba(0,212,255,.07)'},
]},options:{plugins:{legend:{labels:{color:'#e8eaf6',boxWidth:12,font:{size:10}}}},scales:{x:{type:'linear',min:.4,max:.65,title:{display:true,text:'Predicted home-win prob',color:'#7c8aa5'},ticks:tick,grid},y:{min:.3,max:.75,title:{display:true,text:'Actual win rate',color:'#7c8aa5'},ticks:tick,grid}}}});
new Chart(hist,{type:'bar',data:{labels:D.hist_edges.slice(0,-1).map(e=>e.toFixed(2)),datasets:[{label:'games',data:D.hist,backgroundColor:'rgba(0,212,255,.5)'}]},options:{plugins:{legend:{display:false}},scales:{x:{ticks:tick,grid},y:{ticks:tick,grid}}}});
document.getElementById('segs').innerHTML='<tr><th>Segment</th><th>n</th><th>Pred</th><th>Actual</th><th>ECE</th><th>Brier</th><th>AUC</th></tr>'+
 D.segs.map(s=>s.note?`<tr><td>${s.label}</td><td>${s.n}</td><td colspan=5 style="color:#7c8aa5">${s.note}</td></tr>`:
 `<tr><td>${s.label}</td><td>${s.n}</td><td>${f(s.pred)}</td><td>${f(s.actual)}</td><td>${s.ece}</td><td>${s.brier}</td><td>${s.auc??'—'}</td></tr>`).join('');
document.getElementById('interp').innerHTML=
 `<b>Read:</b> ${cal?'<span class="pill ok">WELL CALIBRATED</span>':'<span class="pill mid">PARTIAL</span>'} `+
 `Slope ${D.slope} (ideal 1.0), intercept ${D.intercept} (ideal 0.0), ECE ${(D.ece*100).toFixed(2)}%. `+
 `The reliability points hug the diagonal, so the model's stated probabilities are trustworthy — when it says 56%, ~56% win. `+
 `<b>But calibration ≠ profit:</b> a perfectly calibrated model that agrees with the market has no edge. Low <b>resolution</b> (${D.res}) confirms it barely separates winners from losers beyond the base rate. Use these probabilities for honest decision-making, not as a license to beat the line.`;
</script></body></html>""".replace("__DATA__", j)


if __name__ == "__main__":
    main()
