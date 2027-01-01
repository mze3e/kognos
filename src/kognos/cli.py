"""Command line entry point for Kognos."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from kognos import __version__, describe
from kognos.index import SqliteIndex, check_fts5_available
from kognos.embeddings import HashEmbeddingProvider
from kognos.service import FirmBrainService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kognos", description="Kognos: governed knowledge and context layer for AI agents.")
    parser.add_argument("--version", action="version", version=f"kognos {__version__}")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("info", help="show package information")
    parse = commands.add_parser("parse-document", help="extract local passages for review as JSON")
    parse.add_argument("source", type=Path)
    parse.add_argument("--document", help="document reference for citations")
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
    index.add_argument("--drop-vectors", action="store_true", help="allow a rebuild to discard existing vectors")
    validate = commands.add_parser("validate", help="validate a vault note against an ontology")
    validate.add_argument("note")
    validate.add_argument("--vault", required=True)
    validate.add_argument("--pack", default="kognita-pwm-ontology")
    ingest = commands.add_parser("ingest", help="stage a note for ingestion")
    ingest.add_argument("note")
    ingest.add_argument("--vault", required=True)
    ingest.add_argument("--db", default="kognos.sqlite3")
    ingest.add_argument("--pack", default="kognita-pwm-ontology")
    ingest.add_argument("--mode", choices=("deep", "medium", "light"), required=True)
    ingest.add_argument("--extraction", help="JSON extraction candidates")
    ingest.add_argument("--actor", help="Identity submitting the review")
    review = commands.add_parser("review", help="list scoped review items")
    review.add_argument("--db", default="kognos.sqlite3")
    review.add_argument("action", nargs="?", choices=("list", "decide"), default="list")
    review.add_argument("--id")
    review.add_argument("--decision", choices=("approve", "reject"))
    review.add_argument("--actor")
    review.add_argument("--reason")
    review.add_argument("--caller")
    review.add_argument("--collection", action="append", required=True)
    review.add_argument("--zone", action="append", required=True)
    review.add_argument("--ceiling", choices=("public", "internal", "confidential", "restricted"), required=True)
    review.add_argument("--status", default="in_review")
    ontology = commands.add_parser("ontology", help="inspect a pack or pin it to a vault")
    ontology.add_argument("action", choices=("show", "pin"))
    ontology.add_argument("--pack", required=True)
    ontology.add_argument("--vault")
    ontology.add_argument("--expect")
    access = commands.add_parser("access", help="open a vault to direct connections, or keep it for Kognita")
    access.add_argument("mode", nargs="?", choices=("open", "connected"), help="omit to show the current mode")
    access.add_argument("--vault", required=True)
    serve = commands.add_parser("serve", help="serve an open vault to agents over MCP")
    serve.add_argument("--config", required=True)
    transport = serve.add_mutually_exclusive_group(required=True)
    transport.add_argument("--agent", help="serve this agent over standard input and output")
    transport.add_argument("--http", type=int, metavar="PORT", help="serve agents with a token on this machine")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "parse-document":
        from .documents import DocumentError, parse_document
        try:
            passages = parse_document(args.source, document=args.document)
        except (OSError, DocumentError) as exc:
            print(f"Cannot parse document: {exc}", file=sys.stderr)
            return 1
        print(json.dumps([asdict(item) for item in passages], allow_nan=False))
        return 0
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
    if args.command == "ontology":
        from .ontology import load_ontology_pack, pack_identity, pin_pack
        try:
            pack = load_ontology_pack(args.pack)
            if args.action == "pin":
                if not args.vault or not args.expect:
                    raise ValueError("Pin requires --vault and --expect")
                pin_pack(args.vault, pack, args.expect)
            print(json.dumps(pack_identity(pack)))
            return 0
        except (ValueError, OSError, LookupError, ImportError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    if args.command == "access":
        from .writeback import is_open, set_open
        root = Path(args.vault).resolve()
        if not root.is_dir():
            print("Error: Vault not found", file=sys.stderr)
            return 1
        try:
            if args.mode:
                set_open(root, args.mode == "open")
        except OSError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print("open: agents connect directly" if is_open(root) else "connected: only Kognita connects")
        return 0
    if args.command == "serve":
        from .server import DirectServer, http_server, load_config, serve_stdio
        try:
            server = DirectServer(load_config(args.config))
            if args.agent:
                serve_stdio(server, args.agent)
            else:
                with http_server(server, args.http) as http:
                    print(f"Kognos: http://127.0.0.1:{http.server_port}/mcp", file=sys.stderr)
                    http.serve_forever()
        except KeyboardInterrupt:
            pass
        except (ValueError, OSError, OverflowError, sqlite3.Error) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.command == "index":
        index = None
        try:
            index = SqliteIndex(args.db, vectorize=args.vectorize)
            if not args.vectorize and not args.drop_vectors:
                row = index.conn.execute("SELECT value FROM metadata WHERE key='hash_dimensions'").fetchone()
                if row:
                    index.embedding_provider = HashEmbeddingProvider(int(row[0]))
            if args.rebuild:
                count = index.rebuild_from_vault(args.vault, drop_vectors=args.drop_vectors)
                failed = False
            else:
                if args.drop_vectors:
                    raise ValueError("--drop-vectors requires --rebuild")
                summary = index.sync_vault(args.vault)
                count = summary["added"] + summary["updated"] + summary["unchanged"]
                failed = bool(summary["failed"])
                print("Sync: " + ", ".join(f"{key}={value}" for key, value in summary.items()))
            health = FirmBrainService(index).health()
            print(f"Indexed notes: {count}\nEdges: {health['edge_count']}\nDatabase: {args.db}")
            return 1 if failed else 0
        except (ValueError, OSError, sqlite3.Error, ImportError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        finally:
            if index: index.close()
    if args.command in ("validate", "ingest", "review"):
        from .vault import load_note
        from .ontology import load_ontology_pack, validate_note
        from .entities import EntityRegistry
        from .review import ReviewQueue
        from .ingestion import IngestionPipeline
        from .models import CallerContext
        queue = registry = None
        try:
            if args.command == "review":
                queue = ReviewQueue(args.db)
                actor = args.actor if args.action == "decide" else args.caller
                if not actor:
                    raise ValueError("Caller or actor is required")
                caller = CallerContext(actor, "review", args.collection, args.zone, args.ceiling, allow_drafts=True)
                if args.action == "decide":
                    if not args.id or not args.decision or not args.reason:
                        raise ValueError("Decision requires id, decision and reason")
                    queue.decide(args.id, caller, args.decision, args.reason)
                    print(json.dumps(queue.get(args.id, caller), indent=2))
                else:
                    print(json.dumps(queue.list_items(caller, args.status), indent=2))
                return 0
            root = Path(args.vault).resolve()
            path = Path(args.note).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Note must be inside the vault")
            note = load_note(path, root)
            pack = load_ontology_pack(args.pack)
            if args.command == "validate":
                report = validate_note(note, pack)
                print(json.dumps(asdict(report), indent=2))
                return 0 if report.conforms else 1
            registry, queue = EntityRegistry(args.db), ReviewQueue(args.db)
            extraction = json.loads(Path(args.extraction).read_text()) if args.extraction else None
            result = IngestionPipeline(pack, registry, queue).ingest(note, args.mode, extraction=extraction, submitted_by=args.actor)
            print(json.dumps(asdict(result), indent=2, default=str))
            return 0 if result.report.conforms else 1
        except (ValueError, OSError, sqlite3.Error, TypeError, LookupError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        finally:
            if registry: registry.close()
            if queue: queue.close()
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
