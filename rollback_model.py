#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

from retrain_models import ACTIVE_ARTIFACTS, DB_PATH, versioned_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rollback a Diamond Savant model artifact by version")
    parser.add_argument("model_name", choices=sorted(ACTIVE_ARTIFACTS.keys()))
    parser.add_argument("version", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def update_symlink(canonical: Path, target: Path, *, dry_run: bool) -> None:
    if dry_run:
        return
    relative_target = os.path.relpath(target, start=canonical.parent)
    temp_link = canonical.with_name(f".{canonical.name}.tmp")
    if temp_link.exists() or temp_link.is_symlink():
        temp_link.unlink()
    temp_link.symlink_to(relative_target)
    os.replace(temp_link, canonical)


def main() -> None:
    args = parse_args()
    target = versioned_path(args.model_name, args.version)
    if not target.exists():
        print(f"Missing artifact: {target}", file=sys.stderr)
        sys.exit(1)

    canonical = ACTIVE_ARTIFACTS[args.model_name]
    update_symlink(canonical, target, dry_run=args.dry_run)

    con = sqlite3.connect(DB_PATH)
    try:
        if not args.dry_run:
            exists = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='model_metadata'"
            ).fetchone() is not None
            if exists:
                con.execute("UPDATE model_metadata SET is_active = 0 WHERE model_name = ?", (args.model_name,))
                con.execute(
                    "UPDATE model_metadata SET is_active = 1 WHERE model_name = ? AND version = ?",
                    (args.model_name, args.version),
                )
                con.commit()
    finally:
        con.close()

    verb = "Would roll back" if args.dry_run else "Rolled back"
    print(f"{verb} {args.model_name} to version {args.version}")


if __name__ == "__main__":
    main()
