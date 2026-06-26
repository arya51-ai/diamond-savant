#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from pathlib import Path

from odds_ingest import (
    BASE_DIR,
    DEFAULT_HR_BOOKS,
    fetch_all_books,
    fetch_books_via_odds_api,
    fetch_books_via_sportsgameodds,
    fetch_draftkings,
    fetch_fanduel,
    fetch_sportsgameodds_events,
)


DEBUG_PATH = BASE_DIR / "hr_source_debug.json"


def count_books(payload: dict) -> dict[str, int]:
    return {book.get("book"): len(book.get("props") or []) for book in payload.get("books", [])}


def main():
    output = {
        "env": {
            "ODDS_API_KEY": bool(os.getenv("ODDS_API_KEY")),
            "SPORTSGAMEODDS_API_KEY": bool(os.getenv("SPORTSGAMEODDS_API_KEY")),
            "HR_USE_BROWSER": os.getenv("HR_USE_BROWSER"),
            "DK_HR_SOURCE_URL": os.getenv("DK_HR_SOURCE_URL"),
            "FD_HR_SOURCE_URL": os.getenv("FD_HR_SOURCE_URL"),
        }
    }

    try:
        odds_api = fetch_books_via_odds_api()
        output["odds_api"] = {
            "source": odds_api.get("source"),
            "counts": count_books(odds_api),
            "sample": odds_api.get("books", [])[:2],
        }
    except Exception as exc:
        output["odds_api"] = {"error": repr(exc)}

    try:
        sgo = fetch_books_via_sportsgameodds()
        output["sportsgameodds"] = {
            "source": sgo.get("source"),
            "counts": count_books(sgo),
            "sample": sgo.get("books", [])[:2],
        }
        if os.getenv("SPORTSGAMEODDS_API_KEY"):
            try:
                raw_events = fetch_sportsgameodds_events(os.getenv("SPORTSGAMEODDS_API_KEY", ""), DEFAULT_HR_BOOKS)
                output["sportsgameodds"]["raw_event_count"] = len(raw_events)
                output["sportsgameodds"]["raw_event_sample"] = raw_events[:1]
            except Exception as exc:
                output["sportsgameodds"]["raw_error"] = repr(exc)
    except Exception as exc:
        output["sportsgameodds"] = {"error": repr(exc)}

    try:
        dk = fetch_draftkings()
        output["draftkings"] = {
            "count": len(dk.get("props") or []),
            "sample": (dk.get("props") or [])[:5],
        }
    except Exception as exc:
        output["draftkings"] = {"error": repr(exc)}

    try:
        fd = fetch_fanduel()
        output["fanduel"] = {
            "count": len(fd.get("props") or []),
            "sample": (fd.get("props") or [])[:5],
        }
    except Exception as exc:
        output["fanduel"] = {"error": repr(exc)}

    try:
        merged = fetch_all_books()
        output["merged"] = {
            "source": merged.get("source"),
            "counts": count_books(merged),
            "sample": merged.get("books", [])[:2],
        }
    except Exception as exc:
        output["merged"] = {"error": repr(exc)}

    DEBUG_PATH.write_text(json.dumps(output, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=True))
    print(f"\nSaved debug output to {DEBUG_PATH}")


if __name__ == "__main__":
    main()
