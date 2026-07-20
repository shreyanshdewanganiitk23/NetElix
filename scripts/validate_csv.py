#!/usr/bin/env python3
"""
scripts/validate_csv.py — Standalone CSV ingestion + campaign-consistency check.

Reuses the project's own parsing/validation layer (data/preprocessing_pasing_code)
rather than reimplementing it. Auto-detects the platform (Google / Meta / Bing)
from the file's columns, parses it, and prints the same summary/quality report
the loader itself produces — useful for checking a single CSV without running
the full pipeline.

RUN (from the submission/ directory, with dependencies installed):
    python scripts/validate_csv.py path/to/some_channel_export.csv
    python scripts/validate_csv.py path/to/file.csv --platform meta   # override detection
"""
from __future__ import annotations

import argparse
import os
import sys

# Make the submission root importable regardless of the caller's cwd.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv_path", help="Path to a single-platform CSV export")
    ap.add_argument("--platform", choices=["google", "meta", "bing"], default=None,
                    help="Override platform auto-detection")
    args = ap.parse_args()

    if not os.path.exists(args.csv_path):
        print(f"ERROR: file not found: {args.csv_path}", file=sys.stderr)
        sys.exit(1)

    from data.preprocessing_pasing_code.loader import DataLoader

    loader = DataLoader()
    try:
        result = loader.load(args.csv_path, platform=args.platform)
    except Exception as e:
        print(f"ERROR: could not parse {args.csv_path}: {e}", file=sys.stderr)
        sys.exit(1)

    print(result.summary())

    if result.messages:
        print("\nDetailed messages:")
        for m in result.messages:
            print(f"  [{m.severity.value}] {m.code}: {m.message}"
                  + (f"  (column={m.column})" if m.column else ""))

    if result.ambiguous_columns:
        print("\nAmbiguous columns (needs human review):")
        for a in result.ambiguous_columns:
            print(f"  {a.column}: {a.reason} (confidence={a.confidence}) -> {a.recommendation}")

    sys.exit(0 if result.is_valid else 2)


if __name__ == "__main__":
    main()
