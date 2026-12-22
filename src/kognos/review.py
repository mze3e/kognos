"""SQLite review workflow. Decisions do not publish canonical facts."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import json
import sqlite3
from uuid import uuid4

from .models import CallerContext, classification_at_most, classification_rank
from .ontology import ValidationReport


class ReviewQueue:
    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS review_items (id TEXT PRIMARY KEY, payload TEXT NOT NULL, report TEXT NOT NULL, collection TEXT NOT NULL, zones TEXT NOT NULL, classification TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS review_decisions (id TEXT PRIMARY KEY, item_id TEXT NOT NULL REFERENCES review_items(id), decision TEXT NOT NULL, reviewer TEXT NOT NULL, timestamp TEXT NOT NULL, rationale TEXT NOT NULL);
        """)
        self.conn.execute("PRAGMA foreign_keys=ON")
        columns = {r[1] for r in self.conn.execute("PRAGMA table_info(review_items)")}
        if "submitted_by" not in columns:
            self.conn.execute("ALTER TABLE review_items ADD COLUMN submitted_by TEXT")
        self.conn.execute("CREATE TABLE IF NOT EXISTS verification_audit (id TEXT PRIMARY KEY, note_id TEXT, content_hash TEXT, verifier TEXT, source_ref TEXT, timestamp TEXT)")
        self.conn.commit()

    def close(self):
        self.conn.close()

    def enqueue(self, payload: dict, report: ValidationReport, *, collection: str, zones: list[str], classification: str, submitted_by: str | None = None) -> str:
        classification_rank(classification)
        if not isinstance(submitted_by, str) or not submitted_by.strip():
            raise ValueError("A submitter is required")
        if not isinstance(report, ValidationReport) or report.conforms != (not report.violations):
            raise ValueError("A consistent validation report is required")
        if not collection or not zones or not all(isinstance(z, str) and z for z in zones):
            raise ValueError("Review items require collection and zones")
        if all(k in payload for k in ("note_id", "content_hash", "pack")):
            for row in self.conn.execute("SELECT id, payload, report FROM review_items WHERE status='in_review'"):
                previous = json.loads(row["payload"])
                if previous == payload and json.loads(row["report"]) == asdict(report):
                    return row["id"]
        item_id = str(uuid4())
        with self.conn:
            self.conn.execute("INSERT INTO review_items (id,payload,report,collection,zones,classification,status,created_at,submitted_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (item_id, json.dumps(payload, sort_keys=True), json.dumps(asdict(report) if is_dataclass(report) else report, sort_keys=True), collection, json.dumps(zones), classification, "in_review", datetime.now(timezone.utc).isoformat(), submitted_by))
        return item_id

    def _visible(self, row, caller: CallerContext) -> bool:
        try:
            return bool(caller.allow_drafts and caller.collections and caller.zones and row["collection"] in caller.collections and set(json.loads(row["zones"])) & set(caller.zones) and classification_at_most(row["classification"], caller.max_classification))
        except (ValueError, TypeError):
            return False

    def list_items(self, caller: CallerContext, status: str | None = "in_review") -> list[dict]:
        rows = self.conn.execute("SELECT * FROM review_items WHERE (? IS NULL OR status=?) ORDER BY created_at, id", (status, status))
        return [self._decode(r) for r in rows if self._visible(r, caller)]

    def _decode(self, row) -> dict:
        result = dict(row)
        for key in ("payload", "report", "zones"):
            result[key] = json.loads(result[key])
        return result

    def get(self, item_id: str, caller: CallerContext) -> dict:
        row = self.conn.execute("SELECT * FROM review_items WHERE id=?", (item_id,)).fetchone()
        if not row or not self._visible(row, caller):
            raise LookupError("Review item not found")
        return self._decode(row)

    def decide(self, item_id: str, caller: CallerContext, decision: str, rationale: str) -> None:
        if decision not in ("approve", "reject", "request_changes") or not caller.caller_id or not rationale.strip():
            raise ValueError("Decision, reviewer and rationale are required")
        item = self.get(item_id, caller)
        if not item["submitted_by"] or item["submitted_by"] == caller.caller_id:
            raise ValueError("Independent reviewer and submitter are required")
        if item["status"] != "in_review":
            raise ValueError("Item is not pending review")
        if decision == "approve" and item["payload"].get("source_path"):
            from pathlib import Path
            from .vault import content_hash
            try:
                current = content_hash(Path(item["payload"]["source_path"]).read_text(encoding="utf-8"))
            except OSError:
                current = None
            if current != item["payload"].get("content_hash"):
                with self.conn:
                    self.conn.execute("UPDATE review_items SET status='stale' WHERE id=? AND status='in_review'", (item_id,))
                raise ValueError("Review item is stale")
        # Validation failures require corrected input and a new validation before approval.
        if decision == "approve" and not item["report"].get("conforms", False):
            raise ValueError("Cannot approve a nonconforming item")
        status = {"approve": "approved", "reject": "rejected", "request_changes": "changes_requested"}[decision]
        with self.conn:
            updated = self.conn.execute("UPDATE review_items SET status=? WHERE id=? AND status='in_review'", (status, item_id))
            if updated.rowcount != 1:
                raise ValueError("Item is not pending review")
            self.conn.execute("INSERT INTO review_decisions VALUES (?, ?, ?, ?, ?, ?)", (str(uuid4()), item_id, decision, caller.caller_id, datetime.now(timezone.utc).isoformat(), rationale))

    def history(self, item_id: str, caller: CallerContext) -> list[dict]:
        self.get(item_id, caller)
        return [dict(row) for row in self.conn.execute("SELECT * FROM review_decisions WHERE item_id=? ORDER BY rowid", (item_id,))]
