"""Fail-closed integration boundary for Kognita write-back decisions."""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Protocol
from datetime import datetime, timezone
import hashlib
import json
import uuid


@dataclass(frozen=True)
class GateDecision:
    outcome: str
    decision_id: str | None = None
    evidence_id: str | None = None
    approval_id: str | None = None
    reason: str | None = None
    knowledge_lead_approval: str | None = None


class KognitaGate(Protocol):
    def __call__(self, *, action: str, caller: Any, resource: str, tier: str, payload: dict) -> GateDecision | dict: ...


LOCK_SECONDS = 10


def open_marker(root) -> Path:
    return Path(root) / ".kognos" / "open"


def is_open(root) -> bool:
    """An open vault takes direct connections. Every other vault is only for Kognita."""
    return open_marker(root).is_file()


def direct_lock(root):
    """Held for a whole direct write and for a change of mode, so that no direct write lands after the change."""
    from .vault import file_lock
    return file_lock(Path(root).resolve() / ".kognos" / "locks" / "direct", timeout=LOCK_SECONDS)


def set_open(root, value: bool) -> None:
    marker = open_marker(root)
    with direct_lock(root):
        if value:
            marker.touch()
        else:
            marker.unlink(missing_ok=True)


class OpenGate:
    """Lets an agent add its own unverified note to an open vault, and nothing else.

    It is not Kognita. Its references say that they are not evidence.
    """

    def __call__(self, *, action: str, caller: Any, resource: str, tier: str, payload: dict) -> GateDecision:
        if action != "apply" or tier != "direct":
            return GateDecision("DENY")
        return GateDecision("ALLOW", f"local:{uuid.uuid4()}", f"not-evidence:{uuid.uuid4()}")


def validate_note_text(text: str) -> None:
    import re
    if not text or len(text.encode("utf-8")) > 65536:
        raise ValueError("A note needs text of up to 64 KB")
    # Either would fill an answer, so that other agents' searches fail.
    if re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", text) or any(line.lstrip().startswith("#") and len(line) > 1000 for line in text.splitlines()):
        raise ValueError("The text holds a control character, or a heading longer than 1000 characters")


def validate_tier(tier: str, payload: dict, submitted_by: str) -> None:
    if tier == "working":
        if "expires_at" in payload:
            from .vault import _instant
            if not isinstance(payload["expires_at"], str) or not payload["expires_at"].strip():
                raise ValueError("Invalid expiry")
            if _instant(payload["expires_at"]) <= datetime.now(timezone.utc):
                raise ValueError("Working memory has expired")
        if not (isinstance(payload.get("expires_at"), str) and payload["expires_at"].strip()):
            raise ValueError("Working memory requires expires_at")
    elif tier == "relationship":
        if not isinstance(payload.get("verifier"), str) or not payload["verifier"].strip() or payload["verifier"].strip() == submitted_by.strip():
            raise ValueError("Independent verification required")
    elif tier == "institutional":
        if not isinstance(payload.get("knowledge_lead_approval"), str) or not payload["knowledge_lead_approval"].strip():
            raise ValueError("Knowledge-lead approval evidence required")
    elif tier == "verified_fact":
        if not isinstance(payload.get("source_ref"), str) or not payload["source_ref"].strip():
            raise ValueError("Source reference required")
    elif tier == "direct":
        if payload.get("approval_status") != "draft" or payload.get("written_by") != submitted_by:
            raise ValueError("A direct note must be an unverified note by its writer")
    else:
        raise ValueError("Invalid write-back tier")


def decide(gate, *, action, caller, resource, tier, payload):
    if gate is None:
        raise PermissionError("Kognita gate required")
    try:
        raw = gate(action=action, caller=caller, resource=resource, tier=tier, payload=dict(payload))
        decision = asdict(raw) if is_dataclass(raw) else dict(raw)
    except Exception as exc:
        raise PermissionError("Kognita gate failed") from exc
    outcome = decision.get("outcome")
    if outcome == "HUMAN_APPROVAL":
        approval_id = decision.get("approval_id")
        verifier = getattr(gate, "verify_approval", None)
        digest = "sha256:" + hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
        try:
            approval = verifier(approval_id=approval_id, action=action, resource=resource, content_hash=digest) if callable(verifier) and isinstance(approval_id, str) and approval_id.strip() else None
            if not isinstance(approval, dict) or approval.get("approval_status", approval.get("status")) != "approved" or approval.get("approval_id") != approval_id or approval.get("approved_content_hash", approval.get("approved_envelope_hash", approval.get("content_hash"))) != digest:
                raise PermissionError("Approval is not granted for this payload")
            from .vault import _instant
            expiry = approval.get("approval_expires_at", approval.get("expires_at"))
            if expiry is not None and (not isinstance(expiry, str) or not expiry.strip() or _instant(expiry) <= datetime.now(timezone.utc)):
                raise PermissionError("Approval is expired or has no expiry")
        except Exception as exc:
            raise PermissionError("Kognita approval verification failed") from exc
    elif outcome != "ALLOW":
        raise PermissionError("Kognita did not authorize write-back")
    if any(not isinstance(decision.get(key), str) or not decision[key].strip() for key in ("decision_id", "evidence_id")):
        raise PermissionError("Kognita decision and evidence IDs are required")
    result = {key: decision.get(key) for key in ("outcome", "decision_id", "evidence_id", "approval_id", "reason")}
    if isinstance(decision.get("knowledge_lead_approval"), str) and decision["knowledge_lead_approval"].strip():
        result["knowledge_lead_approval"] = decision["knowledge_lead_approval"].strip()
    return result



def end_times(note, valid_to, recorded_until, now=None):
    from datetime import datetime, timezone
    from .vault import _instant
    now = now or datetime.now(timezone.utc)
    now_text = now.isoformat()
    valid_to = str(valid_to or now_text)
    recorded_until = str(recorded_until or now_text)
    if note.get("recorded_until") and _instant(note["recorded_until"]) <= now:
        raise ValueError("Note is already closed")
    if note.get("valid_to") and _instant(valid_to) > _instant(note["valid_to"]):
        raise ValueError("Cannot extend planned validity")
    if _instant(recorded_until) < now - __import__("datetime").timedelta(minutes=5):
        raise ValueError("Cannot backdate recorded history")
    if note.get("valid_from") and _instant(valid_to) < _instant(note["valid_from"]):
        raise ValueError("valid_to precedes valid_from")
    if note.get("recorded_at") and _instant(recorded_until) < _instant(note["recorded_at"]):
        raise ValueError("recorded_until precedes recorded_at")
    _instant(valid_to)
    _instant(recorded_until)
    return valid_to, recorded_until
