#!/usr/bin/env python3
from __future__ import annotations

from retrain_models import REPORT_PATH, generate_evaluation_report


def main() -> None:
    lines = generate_evaluation_report(write_file=True)
    print("\n".join(lines))
    print(f"\nWrote report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
