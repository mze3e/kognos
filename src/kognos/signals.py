"""Encoding for scoped durable events across index backends."""
from datetime import datetime, timezone

RESERVED_SIGNAL_TYPES = {"playbook_workflow", "ended", "superseded"}


def is_reserved_signal_type(event_type):
    return not isinstance(event_type, str) or event_type in RESERVED_SIGNAL_TYPES or event_type.startswith(("_", "kognos."))


def assert_recordable_signal(event_type, payload):
    """Reserved types may be stored only as scoped internal envelopes."""
    if is_reserved_signal_type(event_type) and not (
        isinstance(payload, dict) and isinstance(payload.get("_kognos_signal"), dict) and "data" in payload
    ):
        raise ValueError("Reserved internal signal type")


def emit_signal(index, caller, event_type, payload, collection, zones, classification='internal', approval_status='approved', occurred_at=None):
    if is_reserved_signal_type(event_type):
        raise ValueError("Reserved internal signal type")
    from .models import classification_at_most
    from .vault import _instant
    if collection not in caller.collections or not zones or not set(zones).intersection(caller.zones):
        raise PermissionError('Signal scope unavailable')
    if not classification_at_most(classification, caller.max_classification):
        raise PermissionError('Signal classification unavailable')
    if approval_status not in ('approved', 'draft'):
        raise ValueError('Invalid signal approval status')
    now = datetime.now(timezone.utc).isoformat()
    occurred = _instant(occurred_at).isoformat() if occurred_at else now
    envelope = {'collection': collection, 'zones': list(zones), 'classification': classification,
                'approval_status': approval_status, 'occurred_at': occurred, 'recorded_at': now}
    return index.record_signal(event_type, {'_kognos_signal': envelope, 'data': payload})


def unpack_signal(row):
    payload = row.get('payload')
    if isinstance(payload, dict) and isinstance(payload.get('_kognos_signal'), dict) and 'data' in payload:
        return {**row, **payload['_kognos_signal'], 'payload': payload['data']}
    return row


def closure_signals_by_note(rows):
    result = {}
    for row in rows:
        payload = row.get('payload')
        if row.get('event_type') in ('ended', 'superseded') and isinstance(payload, dict) and payload.get('note_id'):
            result[payload['note_id']] = row  # The latest announcement wins.
    return result


def announces(row, event):
    """Whether a closure signal already tells consumers when this closure takes effect."""
    from .vault import _instant
    told = row.get('payload') or {}
    return all(not told.get(k) or _instant(told[k]) == _instant(event[k]) for k in ('valid_to', 'recorded_until'))
