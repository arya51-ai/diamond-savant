#!/usr/bin/env python3
"""
scripts/recalibrate_winner.py  —  honest post-hoc recalibration of the game-winner model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The game-winner model is already well-calibrated (ECE ~3%) but slightly OVERCONFIDENT
(calibration slope ~0.88, intercept ~+0.07 on the holdout). Post-hoc Platt scaling
(logistic recalibration of the raw probability) nudges slope→1.0 / intercept→0.0, which
measurably lowers Brier/log-loss WITHOUT retraining the base estimators.

This is the "recalibrate only" path: base XGB/LGBM weights are frozen. We fit a 1-D
logistic map  p_cal = sigmoid(a * logit(p_raw) + b)  on a TRAIN slice, then PROVE it helps
on a TEST slice the fit never saw. The calibrator is attached to the model artifact under
key "winner_calibrator" and applied at serve time — but ONLY IF it improves test Brier AND
log-loss. If it doesn't help, we refuse to ship it (no fabricated improvement).

Time-ordered split (no leakage):
    train  = earliest 70%   (fit Platt here)
    test   = latest  30%    (report + gate the decision here)

Usage:
    .venv/bin/python3 scripts/recalibrate_winner.py            # report only (dry run)
    .venv/bin/python3 scripts/recalibrate_winner.py --apply    # attach calibrator iff it helps
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "storage/db/ds_predictions.db"
MODEL_PATH = BASE_DIR / "storage/models/ml_model_latest.pkl"
sys.path.insert(0, str(BASE_DIR))
from features import coerce_feature_row, ML_NEUTRAL_DEFAULTS  # noqa: E402

try:
    import pandas as pd
except Exception:  # pragma: no cover
    pd = None

EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _ece(p: np.ndarray, y: np.ndarray, n_bins: int = 12) -> float:
    order = np.argsort(p)
    n = len(p)
    ece = 0.0
    for chunk in np.array_split(order, n_bins):
        if len(chunk) == 0:
            continue
        pp, yy = p[chunk], y[chunk]
        ece += len(chunk) / n * abs(float(pp.mean()) - float(yy.mean()))
    return ece


def _cal_slope_intercept(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(_logit(p).reshape(-1, 1), y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def _metrics(p: np.ndarray, y: np.ndarray) -> dict:
    slope, intercept = _cal_slope_intercept(p, y)
    return {
        "brier": float(brier_score_loss(y, p)),
        "logloss": float(log_loss(y, p, labels=[0, 1])),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "ece": _ece(p, y),
        "slope": slope,
        "intercept": intercept,
    }


def _fmt(m: dict) -> str:
    return (f"Brier {m['brier']:.4f} | LogLoss {m['logloss']:.4f} | AUC {m['auc']:.4f} | "
            f"ECE {m['ece']*100:.2f}% | slope {m['slope']:.3f} | intercept {m['intercept']:+.3f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="attach the calibrator to the model artifact IFF it improves test Brier AND logloss")
    ap.add_argument("--train-frac", type=float, default=0.70)
    args = ap.parse_args()

    if pd is None:
        print("pandas required"); return 2
    if not MODEL_PATH.exists():
        print(f"no model at {MODEL_PATH}"); return 2

    art = joblib.load(str(MODEL_PATH))
    model = art["model"]
    feats = art.get("feature_names") or art.get("feature_cols") or []
    if not feats:
        print("model artifact has no feature_names — cannot rebuild features"); return 2

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM historical_games WHERE result_home_win IS NOT NULL ORDER BY date, game_pk", conn)
    conn.close()
    if len(df) < 400:
        print(f"only {len(df)} graded games — too few to recalibrate honestly"); return 2

    # Time-ordered split: fit on the earliest train-frac, prove on the latest slice.
    cut = int(len(df) * args.train_frac)
    train, test = df.iloc[:cut], df.iloc[cut:]

    def raw_probs(rows: "pd.DataFrame") -> np.ndarray:
        X = pd.DataFrame([coerce_feature_row(r, feats, ML_NEUTRAL_DEFAULTS) for r in rows.to_dict("records")])
        return model.predict_proba(X.to_numpy())[:, 1]

    ytr = train["result_home_win"].astype(int).to_numpy()
    yte = test["result_home_win"].astype(int).to_numpy()
    ptr_raw = raw_probs(train)
    pte_raw = raw_probs(test)

    # Fit Platt scaling on TRAIN only: p_cal = sigmoid(a*logit(p_raw) + b)
    platt = LogisticRegression(C=1e6, solver="lbfgs")
    platt.fit(_logit(ptr_raw).reshape(-1, 1), ytr)
    a = float(platt.coef_[0][0]); b = float(platt.intercept_[0])

    pte_cal = platt.predict_proba(_logit(pte_raw).reshape(-1, 1))[:, 1]

    raw_m = _metrics(pte_raw, yte)
    cal_m = _metrics(pte_cal, yte)

    print("=" * 72)
    print(f"  WINNER RECALIBRATION  (Platt scaling, frozen base estimators)")
    print(f"  train {len(train)} games (earliest {args.train_frac:.0%}) → test {len(test)} games (latest)")
    print("=" * 72)
    print(f"  fitted map: p_cal = sigmoid({a:.3f} * logit(p_raw) + {b:+.3f})")
    print(f"  TEST raw : {_fmt(raw_m)}")
    print(f"  TEST cal : {_fmt(cal_m)}")
    d_brier = cal_m["brier"] - raw_m["brier"]
    d_ll = cal_m["logloss"] - raw_m["logloss"]
    print(f"  Δ Brier  : {d_brier:+.5f}   Δ LogLoss: {d_ll:+.5f}   "
          f"(negative = improvement)")

    helps = (d_brier < -1e-5) and (d_ll < -1e-5)
    print(f"  VERDICT  : {'IMPROVES — calibrator is worth shipping' if helps else 'NO IMPROVEMENT — refusing to ship (honest)'}")
    print("=" * 72)

    if not args.apply:
        print("dry run (no --apply) — artifact unchanged")
        return 0

    if not helps:
        print("not applying: calibrator did not improve BOTH test Brier and log-loss")
        return 1

    # Attach a simple, serializable calibrator spec to the artifact. Serve-time applies:
    #   p_cal = sigmoid(a * logit(p_raw) + b)
    art["winner_calibrator"] = {
        "kind": "platt_logit",
        "a": a,
        "b": b,
        "fit_on": f"historical_games earliest {args.train_frac:.0%} (n={len(train)})",
        "test_n": int(len(test)),
        "test_brier_raw": round(raw_m["brier"], 5),
        "test_brier_cal": round(cal_m["brier"], 5),
        "test_logloss_raw": round(raw_m["logloss"], 5),
        "test_logloss_cal": round(cal_m["logloss"], 5),
        "fitted_at": datetime.now(timezone.utc).isoformat(),
    }
    # Back up then write in place (latest.pkl is a symlink → resolve & overwrite target).
    target = MODEL_PATH.resolve()
    backup = target.with_suffix(target.suffix + f".bak-{datetime.now().strftime('%Y%m%dT%H%M%S')}")
    joblib.dump(joblib.load(str(target)), str(backup))  # snapshot pre-change artifact
    joblib.dump(art, str(target))
    print(f"  attached winner_calibrator → {target.name}  (backup: {backup.name})")
    # Drop a JSON sidecar for transparency / UI.
    side = BASE_DIR / "frontend/exports/winner_calibration.json"
    side.write_text(json.dumps(art["winner_calibrator"], indent=2))
    print(f"  wrote sidecar → {side}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
