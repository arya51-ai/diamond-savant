#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from paths import PLAYER_DATA_JS_PATH


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = PLAYER_DATA_JS_PATH


def main() -> int:
    if OUTPUT_PATH.exists():
        print(f"Existing player snapshot found at {OUTPUT_PATH}")
    command = [sys.executable, "fetch_mlb_data.py"]
    result = subprocess.run(command, cwd=BASE_DIR, check=False)
    if result.returncode != 0:
        print("fetch_mlb_data.py failed while generating ds_player_data.js")
        return result.returncode
    if not OUTPUT_PATH.exists():
        print("fetch completed but ds_player_data.js was not created")
        return 1
    print(f"Generated {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
