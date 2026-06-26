#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from urllib import request

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from paths import BACKUP_DIR, DB_PATH, LOG_DIR, RUN_ALL_LOG_PATH


BASE_DIR = Path(__file__).resolve().parent
LOG_PATH = RUN_ALL_LOG_PATH
LOCK_PATH = Path("/tmp/ds_run_all.lock")
VERSION_FILE = BASE_DIR / "VERSION"
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "").strip()

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")
    DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "").strip()


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"{utc_now()} [run_all] {message}"
    print(line)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def app_version() -> str:
    try:
        return VERSION_FILE.read_text(encoding="utf-8").strip() or "0.0.0"
    except OSError:
        return "0.0.0"


def notify_summary(success: bool, summary: list[dict[str, object]]) -> None:
    if not DISCORD_WEBHOOK_URL:
        log("discord webhook not configured; summary logged locally only")
        return
    content = {
        "content": "\n".join(
            [
                f"Diamond Savant run_all {'succeeded' if success else 'completed with failures'}",
                *[f"- {item['name']}: {item['status']}" for item in summary],
            ]
        )
    }
    try:
        req = request.Request(
            DISCORD_WEBHOOK_URL,
            data=json.dumps(content).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        request.urlopen(req, timeout=10).read()
    except Exception as exc:
        log(f"discord webhook failed: {exc}")


@contextmanager
def run_lock() -> None:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode("utf-8"))
        yield
    finally:
        os.close(fd)
        try:
            LOCK_PATH.unlink()
        except FileNotFoundError:
            pass


def run_step(name: str, args: list[str], *, dry_run: bool) -> dict[str, object]:
    command = [sys.executable, *args]
    log(f"starting {name}: {' '.join(command)}")
    if dry_run:
        return {"name": name, "status": "dry_run", "command": command, "returncode": 0}
    result = subprocess.run(command, cwd=BASE_DIR, check=False)
    status = "ok" if result.returncode == 0 else "failed"
    log(f"finished {name}: status={status} returncode={result.returncode}")
    return {"name": name, "status": status, "command": command, "returncode": result.returncode}


def create_backup(*, dry_run: bool) -> Path | None:
    if not DB_PATH.exists():
        log("database backup skipped: ds_predictions.db does not exist yet")
        return None
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    backup_path = BACKUP_DIR / f"ds_predictions_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}.db"
    log(f"creating backup: {backup_path.name}")
    if dry_run:
        return backup_path
    shutil.copy2(DB_PATH, backup_path)
    backups = sorted(BACKUP_DIR.glob("ds_predictions_*.db"), key=lambda path: path.stat().st_mtime, reverse=True)
    for old_backup in backups[5:]:
        old_backup.unlink(missing_ok=True)
    return backup_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Diamond Savant full pipeline")
    parser.add_argument("--skip-fetch", action="store_true")
    parser.add_argument("--skip-retrain", action="store_true")
    parser.add_argument("--skip-predict", action="store_true")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--test", action="store_true", help="Run pytest and exit")
    parser.add_argument("--date", type=str, default=None, help="Optional YYYY-MM-DD override for fetch/predict steps")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary: list[dict[str, object]] = []
    exit_code = 0

    try:
        with run_lock():
            log("pipeline start")
            summary.append(run_step("migrate", ["migrate_db.py", *(['--dry-run'] if args.dry_run else [])], dry_run=args.dry_run))
            if summary[-1]["returncode"] != 0:
                exit_code = 1

            if args.test:
                summary.append(run_step("test", ["-m", "pytest", "tests/"], dry_run=args.dry_run))
                if summary[-1]["returncode"] != 0:
                    exit_code = 1
                notify_summary(exit_code == 0, summary)
                log(f"pipeline end exit_code={exit_code}")
                print("\nSummary")
                for item in summary:
                    print(f"- {item['name']}: {item['status']}")
                return exit_code

            if not args.skip_fetch:
                fetch_args = ["fetch_mlb_data.py"]
                if args.date:
                    fetch_args.extend(["--date", args.date])
                summary.append(run_step("fetch", fetch_args, dry_run=args.dry_run))
                if summary[-1]["returncode"] != 0:
                    exit_code = 1

            if not args.skip_retrain:
                create_backup(dry_run=args.dry_run)
                retrain_args = ["retrain_models.py"]
                if args.dry_run:
                    retrain_args.append("--dry-run")
                summary.append(run_step("retrain", retrain_args, dry_run=args.dry_run))
                if summary[-1]["returncode"] != 0:
                    exit_code = 1

            if not args.skip_predict:
                predict_args = ["make_predictions.py"]
                if args.date:
                    predict_args.extend(["--date", args.date])
                summary.append(run_step("predict", predict_args, dry_run=args.dry_run))
                if summary[-1]["returncode"] != 0:
                    exit_code = 1

            if args.serve:
                summary.append(run_step("serve", ["ds_server.py"], dry_run=args.dry_run))
                if summary[-1]["returncode"] != 0:
                    exit_code = 1

            log("pipeline complete")
    except FileExistsError:
        log("another run_all process is already running")
        return 1
    except Exception as exc:
        log(f"pipeline crashed: {exc}")
        summary.append({"name": "pipeline", "status": f"crashed: {exc}", "returncode": 1})
        exit_code = 1

    print("\nSummary")
    for item in summary:
        print(f"- {item['name']}: {item['status']}")
    notify_summary(exit_code == 0, summary)
    log(f"pipeline end exit_code={exit_code}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
