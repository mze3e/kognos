"""Fail-closed integration boundary for Kognita write-back decisions."""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class GateDecision:
    outcome: str
    decision_id: str | None = None
    evidence_id: str | None = None
    approval_id: str | None = None
    reason: str | None = None


class KognitaGate(Protocol):
    def __call__(self, *, action: str, caller: Any, resource: str, tier: str, payload: dict) -> GateDecision | dict: ...


def validate_tier(tier: str, payload: dict, submitted_by: str) -> None:
    if tier == "working":
        if not (payload.get("expires_at") or payload.get("run_id")):
            raise ValueError("Working memory requires expires_at or run_id")
    elif tier == "relationship":
        if not payload.get("verifier") or payload["verifier"] == submitted_by:
            raise ValueError("Independent verification required")
    elif tier == "institutional":
        if not payload.get("knowledge_lead_approval"):
            raise ValueError("Knowledge-lead approval evidence required")
    elif tier == "verified_fact":
        if not isinstance(payload.get("source_ref"), str) or not payload["source_ref"].strip():
            raise ValueError("Source reference required")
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
    if outcome != "ALLOW" and not (outcome == "HUMAN_APPROVAL" and isinstance(decision.get("approval_id"), str) and decision["approval_id"].strip()):
        raise PermissionError("Kognita did not authorize write-back")
    return {key: decision.get(key) for key in ("outcome", "decision_id", "evidence_id", "approval_id", "reason")}


def end_times(note, valid_to, recorded_until):
    from datetime import datetime, timezone
    from .vault import _instant
    now = datetime.now(timezone.utc).isoformat()
    valid_to = str(valid_to or now)
    recorded_until = str(recorded_until or now)
    if note.get("valid_to") or note.get("recorded_until"):
        raise ValueError("Note is already closed")
    if note.get("valid_from") and _instant(valid_to) < _instant(note["valid_from"]):
        raise ValueError("valid_to precedes valid_from")
    if note.get("recorded_at") and _instant(recorded_until) < _instant(note["recorded_at"]):
        raise ValueError("recorded_until precedes recorded_at")
    _instant(valid_to)
    _instant(recorded_until)
    return valid_to, recorded_until
