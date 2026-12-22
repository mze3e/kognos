"""Command line entry point for Kognos."""
from __future__ import annotations

import argparse
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from kognos import __version__, describe
from kognos.index import SqliteIndex, check_fts5_available
from kognos.service import FirmBrainService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kognos", description="Kognos: governed knowledge and context layer for AI agents.")
    parser.add_argument("--version", action="version", version=f"kognos {__version__}")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("info", help="show package information")
    doctor = commands.add_parser("doctor", help="check local prerequisites")
    doctor.add_argument("--vault")
    doctor.add_argument("--db")
    index = commands.add_parser("index", help="sync the vault index")
    index.add_argument("--vault", required=True)
    index.add_argument("--db", default="kognos.sqlite3")
    mode = index.add_mutually_exclusive_group()
    mode.add_argument("--incremental", action="store_true", help="sync changed notes (default)")
    mode.add_argument("--rebuild", action="store_true", help="rebuild the index")
    index.add_argument("--vectorize", action="store_true", help="use local hash embeddings")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "info":
        for key, value in describe().items(): print(f"{key}: {value}")
        return 0
    if args.command == "doctor":
        fts = check_fts5_available()
        print(f"Python: {sys.version.split()[0]}")
        print(f"SQLite: {sqlite3.sqlite_version}")
        print(f"FTS5: {'available' if fts else 'unavailable'}")
        ok = fts and sys.version_info >= (3, 12)
        if args.vault:
            exists = Path(args.vault).is_dir()
            print(f"Vault: {'available' if exists else 'unavailable'} ({args.vault})")
            ok = ok and exists
        if args.db and fts:
            try:
                index = SqliteIndex(args.db)
                for key, value in FirmBrainService(index).health().items(): print(f"{key}: {value}")
                index.close()
            except sqlite3.Error as exc:
                print(f"Database error: {exc}")
                ok = False
        return 0 if ok else 1
    if args.command == "index":
        index = SqliteIndex(args.db, vectorize=args.vectorize)
        try:
            if args.rebuild:
                count = index.rebuild_from_vault(args.vault)
            else:
                summary = index.sync_vault(args.vault)
                count = summary["added"] + summary["updated"] + summary["unchanged"]
                print("Sync: " + ", ".join(f"{key}={value}" for key, value in summary.items()))
            health = FirmBrainService(index).health()
            print(f"Indexed notes: {count}\nEdges: {health['edge_count']}\nDatabase: {args.db}")
        finally:
            index.close()
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
