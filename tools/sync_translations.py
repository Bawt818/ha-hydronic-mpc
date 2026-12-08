#!/usr/bin/env python3
"""Sync custom_components/hydronic_mpc/strings.json to translations/en.json.

Home Assistant loads custom-component UI strings from translations/en.json at
runtime, while strings.json is the standard HA source of truth. Both must be
regular files (not symlinks) for HACS compatibility.

Usage:
    python3 tools/sync_translations.py          # copy strings.json -> translations/en.json
    python3 tools/sync_translations.py --check  # exit non-zero if out of sync
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
COMP_DIR = ROOT / "custom_components" / "hydronic_mpc"
STRINGS_PATH = COMP_DIR / "strings.json"
EN_PATH = COMP_DIR / "translations" / "en.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync Hydronic MPC strings.json to translations/en.json."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that translations/en.json matches strings.json without modifying files.",
    )
    args = parser.parse_args(argv)

    strings_text = STRINGS_PATH.read_text(encoding="utf-8")
    try:
        json.loads(strings_text)
    except json.JSONDecodeError as exc:
        print(f"ERROR: {STRINGS_PATH} is not valid JSON: {exc}", file=sys.stderr)
        return 1

    if EN_PATH.is_symlink():
        print(
            f"ERROR: {EN_PATH} must be a regular file, not a symlink (required by HACS).",
            file=sys.stderr,
        )
        return 1

    en_text = EN_PATH.read_text(encoding="utf-8") if EN_PATH.exists() else ""

    if args.check:
        if strings_text != en_text:
            print(
                f"ERROR: {EN_PATH.relative_to(ROOT)} is out of sync with "
                f"{STRINGS_PATH.relative_to(ROOT)}.\n"
                "Run: python3 tools/sync_translations.py",
                file=sys.stderr,
            )
            return 1
        print("OK: translations/en.json is in sync with strings.json.")
        return 0

    if strings_text == en_text:
        print("Already in sync: translations/en.json matches strings.json.")
        return 0

    EN_PATH.parent.mkdir(parents=True, exist_ok=True)
    EN_PATH.write_text(strings_text, encoding="utf-8")
    print(f"Synced {STRINGS_PATH.relative_to(ROOT)} -> {EN_PATH.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
