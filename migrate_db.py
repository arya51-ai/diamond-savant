#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from paths import DB_PATH, MIGRATIONS_DIR


def ensure_schema_version_table(con: sqlite3.Connection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_version (
            version TEXT PRIMARY KEY,
            applied_at TEXT DEFAULT (datetime('now'))
        )
        """
    )
    con.commit()


def applied_versions(con: sqlite3.Connection) -> set[str]:
    ensure_schema_version_table(con)
    rows = con.execute("SELECT version FROM schema_version").fetchall()
    return {str(row[0]) for row in rows}


def migration_files() -> list[Path]:
    return sorted(path for path in MIGRATIONS_DIR.glob("*.sql") if path.is_file())


def apply_migrations(db_path: Path = DB_PATH, migrations_dir: Path = MIGRATIONS_DIR, *, dry_run: bool = False) -> list[str]:
    con = sqlite3.connect(db_path)
    applied: list[str] = []
    try:
        ensure_schema_version_table(con)
        existing = applied_versions(con)
        for path in sorted(p for p in migrations_dir.glob("*.sql") if p.is_file()):
            if path.name in existing:
                continue
            if dry_run:
                applied.append(path.name)
                continue
            script = path.read_text(encoding="utf-8")
            # Run each statement individually so duplicate-column errors don't
            # abort the whole migration (SQLite lacks ALTER TABLE IF NOT EXISTS)
            statements = [s.strip() for s in script.split(";") if s.strip()]
            deferred = False
            for stmt in statements:
                try:
                    con.execute(stmt)
                except sqlite3.OperationalError as exc:
                    msg = str(exc).lower()
                    if "duplicate column" in msg:
                        continue   # column already exists — safe to skip
                    if "no such table" in msg:
                        # The target table (e.g. historical_games / hr_bets) is created
                        # later by the fetch/predict pipeline, which runs after migrate on
                        # a fresh database. Leave this migration pending so it re-applies on
                        # a future run once the table exists, instead of crashing the run.
                        deferred = True
                        continue
                    raise
            if deferred:
                con.commit()   # persist any statements that did succeed (e.g. CREATE TABLE)
                continue        # do not mark applied — retry on the next migrate run
            con.execute("INSERT INTO schema_version(version) VALUES (?)", (path.name,))
            con.commit()
            applied.append(path.name)
    finally:
        con.close()
    return applied


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply Diamond Savant SQLite migrations")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    applied = apply_migrations(args.db, MIGRATIONS_DIR, dry_run=args.dry_run)
    if applied:
        print("Applied migrations:" if not args.dry_run else "Pending migrations:")
        for item in applied:
            print(f"- {item}")
    else:
        print("No pending migrations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
