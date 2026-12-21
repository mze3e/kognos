"""Command line entry point for Kognos."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from kognos import __version__, describe


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kognos",
        description="Kognos: governed knowledge and context layer for AI agents.",
    )
    parser.add_argument(
        "--version", action="version", version=f"kognos {__version__}"
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["info"],
        help="show package information",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "info":
        for key, value in describe().items():
            print(f"{key}: {value}")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
