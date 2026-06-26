#!/usr/bin/env python3
"""
watch_and_retrain.py — Polls for Phase 3 umpire backfill completion, then
runs the full model retrain pipeline and generates a validation report.

Usage:
    python scripts/watch_and_retrain.py              # watch until phase3 done
    python scripts/watch_and_retrain.py --force      # retrain immediately (skip wait)
    python scripts/watch_and_retrain.py --model ml   # retrain one model only
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

DB_PATH   = BASE_DIR / "storage" / "db" / "ds_predictions.db"
VENV_PY   = BASE_DIR / ".venv" / "bin" / "python3"
LOG_PATH  = BASE_DIR / "storage" / "model_metadata" / "retrain_watcher.log"
REPORT_PATH = BASE_DIR / "storage" / "model_metadata" / "model_report.txt"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_PATH, mode="a"),
    ],
)
log = logging.getLogger("watch_and_retrain")

PHASE3_TARGET = 7218   # expected games with umpire_rating after phase3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def umpire_count() -> int:
    try:
        con = sqlite3.connect(DB_PATH, timeout=10)
        row = con.execute(
            "SELECT COUNT(*) FROM historical_games WHERE umpire_rating IS NOT NULL"
        ).fetchone()
        con.close()
        return row[0] if row else 0
    except Exception:
        return 0


def retrain(model: str | None = None, trials: int = 60) -> bool:
    cmd = [str(VENV_PY), "retrain_models_v2.py"]
    if model:
        cmd += ["--model", model]
    else:
        cmd += ["--all"]
    cmd += ["--trials", str(trials)]
    log.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(BASE_DIR), capture_output=False)
    return result.returncode == 0


def generate_report() -> str:
    """Read all model metadata JSONs and compile a validation report."""
    metadata_dir = BASE_DIR / "storage" / "model_metadata"
    lines = [
        "=" * 70,
        f"Diamond Savant — Model Validation Report",
        f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
        "=" * 70,
        "",
    ]

    model_names = ["ml_model", "no_hr_model", "hr_prop_model", "hits_prop_model",
                   "rbi_prop_model", "k_prop_model", "nrfi_model"]

    for name in model_names:
        meta_path = metadata_dir / f"{name}.json"
        if not meta_path.exists():
            lines.append(f"  {name:<25} — no metadata found")
            continue
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            lines.append(f"  {name:<25} — metadata unreadable")
            continue

        auc      = meta.get("test_auc", "N/A")
        loss     = meta.get("test_loss", "N/A")
        n_test   = meta.get("test_rows", "N/A")
        n_feats  = len(meta.get("feature_cols", []))
        trained  = meta.get("trained_at", "?")

        auc_flag = ""
        if isinstance(auc, float):
            n_test_int = n_test if isinstance(n_test, int) else 0
            if auc > 0.75:
                if n_test_int < 50:
                    auc_flag = "  ⚠️  HIGH AUC (n_test too small to trust)"
                else:
                    auc_flag = "  ⚠️  OVERFIT — check for leakage"
            elif auc < 0.52:
                if n_test_int < 50:
                    auc_flag = "  ⚠️  WEAK (n_test too small to trust)"
                else:
                    auc_flag = "  ⚠️  WEAK — barely above chance"

        lines.append(
            f"  {name:<25}  AUC={auc!s:<6}  LogLoss={loss!s:<6}  "
            f"n_test={n_test!s:<5}  features={n_feats:<3}  trained={trained}{auc_flag}"
        )

        feat_cols = meta.get("feature_cols", [])
        if feat_cols:
            lines.append(f"    Top features: {', '.join(feat_cols[:10])}")
        lines.append("")

    # Umpire backfill coverage
    cnt = umpire_count()
    lines += [
        f"Umpire backfill coverage: {cnt} / {PHASE3_TARGET} games ({cnt/PHASE3_TARGET*100:.1f}%)",
        "",
    ]

    # Statcast coverage
    try:
        con = sqlite3.connect(DB_PATH, timeout=10)
        b_rows = con.execute("SELECT season, COUNT(*) FROM statcast_batter_stats GROUP BY season").fetchall()
        p_rows = con.execute("SELECT season, COUNT(*) FROM statcast_pitcher_stats GROUP BY season").fetchall()
        con.close()
        lines.append("Statcast batter coverage:")
        for s, n in b_rows:
            lines.append(f"  {s}: {n} players")
        lines.append("Statcast pitcher coverage:")
        for s, n in p_rows:
            lines.append(f"  {s}: {n} pitchers")
    except Exception:
        pass

    report = "\n".join(lines)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Watch for phase3 completion then retrain")
    parser.add_argument("--force", action="store_true",
                        help="Retrain immediately without waiting for phase3")
    parser.add_argument("--model", default=None,
                        help="Retrain a single model (default: all)")
    parser.add_argument("--trials", type=int, default=60,
                        help="Optuna trials (default 60, faster than full 100)")
    parser.add_argument("--poll-interval", type=int, default=120,
                        help="Seconds between phase3 progress checks (default 120)")
    args = parser.parse_args()

    if args.force:
        log.info("--force: skipping phase3 wait, retraining now")
    else:
        log.info("Waiting for Phase 3 umpire backfill to complete (%d target)…", PHASE3_TARGET)
        while True:
            cnt = umpire_count()
            pct = cnt / PHASE3_TARGET * 100
            log.info("Phase3 progress: %d / %d (%.1f%%)", cnt, PHASE3_TARGET, pct)
            if cnt >= PHASE3_TARGET:
                log.info("Phase 3 complete. Starting retrain.")
                break
            time.sleep(args.poll_interval)

    ok = retrain(args.model, args.trials)
    if ok:
        log.info("Retrain completed successfully.")
    else:
        log.error("Retrain exited with errors — check output above.")

    log.info("Generating validation report…")
    report = generate_report()
    print("\n" + report)
    log.info("Report saved to %s", REPORT_PATH)


if __name__ == "__main__":
    main()
