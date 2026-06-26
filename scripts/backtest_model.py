#!/usr/bin/env python3
"""
scripts/backtest_model.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Honest out-of-sample evaluation of the game-winner model on the most-recent
slice of historical_games (the holdout the model never trained on).

Deliberately mirrors LIVE prediction conditions: features are pulled straight
from historical_games via the same coerce_feature_row + ML_NEUTRAL_DEFAULTS the
live engine uses (no per-pitcher Statcast join), so the numbers estimate what the
model would actually do on game day — not an optimistic in-sample figure.

Reports: AUC, Brier, log-loss, accuracy, a calibration table (predicted vs
actual win rate by bucket), and a -110 flat-bet ROI proxy on the model's pick.

Usage:
  .venv/bin/python3 scripts/backtest_model.py
  .venv/bin/python3 scripts/backtest_model.py --frac 0.2 --model storage/models/ml_model_latest.pkl
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "storage/db/ds_predictions.db"
sys.path.insert(0, str(BASE_DIR))
from features import coerce_feature_row, ML_NEUTRAL_DEFAULTS  # noqa: E402

try:
    import joblib
except ImportError:
    joblib = None


def load_model(path: Path):
    art = joblib.load(str(path))
    if not (isinstance(art, dict) and art.get("model") is not None):
        raise SystemExit(f"Bad model artifact at {path}")
    return art["model"], art.get("feature_names") or []


def american_profit(win: bool, odds: int = -110) -> float:
    """Profit on a 1-unit bet at the given American odds."""
    if win:
        return 100.0 / abs(odds) if odds < 0 else odds / 100.0
    return -1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(BASE_DIR / "storage/models/ml_model_latest.pkl"))
    ap.add_argument("--frac", type=float, default=0.20, help="Most-recent fraction held out for test")
    ap.add_argument("--db", default=str(DB_PATH))
    args = ap.parse_args()

    model, feats = load_model(Path(args.model))
    if not feats:
        raise SystemExit("Model has no feature_names; cannot backtest.")

    conn = sqlite3.connect(args.db)
    df = pd.read_sql_query(
        "SELECT * FROM historical_games WHERE result_home_win IS NOT NULL ORDER BY date, game_pk",
        conn,
    )
    conn.close()
    n = len(df)
    cut = int(n * (1 - args.frac))
    test = df.iloc[cut:].copy()
    y = test["result_home_win"].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        raise SystemExit("Holdout has a single class — widen --frac.")

    X = pd.DataFrame([coerce_feature_row(r, feats, ML_NEUTRAL_DEFAULTS)
                      for r in test.to_dict("records")])
    proba = model.predict_proba(X.to_numpy())[:, 1]
    pred = (proba >= 0.5).astype(int)

    auc = roc_auc_score(y, proba)
    brier = brier_score_loss(y, proba)
    ll = log_loss(y, proba)
    acc = float((pred == y).mean())
    base = float(y.mean())

    print("=" * 64)
    print(f"  GAME-WINNER BACKTEST  ({test['date'].iloc[0]} → {test['date'].iloc[-1]})")
    print("=" * 64)
    print(f"  holdout games : {len(y)}  (most-recent {args.frac:.0%} of {n})")
    print(f"  home-win base : {base:.3f}   (always-home accuracy = {max(base,1-base):.3f})")
    print(f"  AUC           : {auc:.4f}")
    print(f"  accuracy@0.5  : {acc:.4f}")
    print(f"  Brier         : {brier:.4f}   (lower better; .25 = coin flip)")
    print(f"  log-loss      : {ll:.4f}")

    # ── calibration table ──────────────────────────────────────────────
    print("\n  CALIBRATION (predicted vs actual home-win rate)")
    print(f"  {'bucket':12s} {'n':>5s} {'pred':>7s} {'actual':>7s}")
    edges = [0, 0.40, 0.45, 0.475, 0.5, 0.525, 0.55, 0.60, 1.01]
    for lo, hi in zip(edges, edges[1:]):
        m = (proba >= lo) & (proba < hi)
        if m.sum() == 0:
            continue
        print(f"  {f'[{lo:.3f},{hi:.3f})':12s} {int(m.sum()):5d} {proba[m].mean():7.3f} {y[m].mean():7.3f}")

    # ── -110 flat-bet ROI proxy on the model's signal side ───────────────
    # Bet the side the model favors; win if that side won. Illustrative only —
    # assumes -110 on every game (real favorites cost more), and we have no
    # historical closing odds to bet into.
    signals_win = np.where(pred == 1, y == 1, y == 0)
    roi_all = np.mean([american_profit(bool(w)) for w in signals_win])
    print("\n  -110 FLAT-BET ROI PROXY (bet every game on model's side)")
    print(f"  signal win rate : {signals_win.mean():.4f}   (breakeven @ -110 = 0.5238)")
    print(f"  ROI/bet       : {roi_all:+.4f}")

    # confidence-gated: only bet when model is >=55% on a side
    conf = (proba >= 0.55) | (proba <= 0.45)
    if conf.sum():
        cw = signals_win[conf]
        roi_c = np.mean([american_profit(bool(w)) for w in cw])
        print(f"  conf≥55%      : {int(conf.sum())} bets | win {cw.mean():.4f} | ROI {roi_c:+.4f}")
    else:
        print("  conf≥55%      : 0 bets (model never reaches 55% — typical for a thin edge)")
    print("=" * 64)


if __name__ == "__main__":
    main()
