#!/usr/bin/env python3
from __future__ import annotations

"""
Standalone entrypoint for the dedicated no-HR model.

This keeps the no-HR retrain path available on its own while the broader
weekly pipeline lives in `retrain_models.py`.
"""

from retrain_models import RunOptions, ensure_schema, open_db, train_no_hr


def main() -> None:
    con = open_db()
    try:
        ensure_schema(con)
        train_no_hr(con, RunOptions(dry_run=False, test_mode=False, force=False, model_name="no_hr"))
    finally:
        con.close()


if __name__ == "__main__":
    main()
