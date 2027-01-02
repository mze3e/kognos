"""Read the supported, deliberately small YAML front matter subset."""
from __future__ import annotations

import ast
import hashlib
import difflib
import os
import re
import time
import uuid
from contextlib import contextmanager
try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt
from dataclasses import fields
from datetime import date, datetime, timezone
from pathlib import Path

from .models import NoteFrontMatter, NoteSection, SectionOverride, TypedLink, VaultNote, classification_rank


def _uncomment(value: str) -> str:
    quote = None
    escaped = False
    for i, char in enumerate(value):
        if escaped:
            escaped = False
        elif char == "\\" and quote == '"':
            escaped = True
        elif char in "\"'":
            if quote == char:
                quote = None
            elif quote is None:
                quote = char
        elif char == "#" and quote is None and (i == 0 or value[i - 1].isspace()):
            return value[:i].rstrip()
    return value.strip()


def _split_list(text: str) -> list[str]:
    """Split on commas after which every quote is paired, in linear time."""
    paired = [True] * (len(text) + 1)
    closing: dict[str, int] = {}
    for i in range(len(text) - 1, -1, -1):
        char = text[i]
        if char in "\"'":
            end = closing.get(char)
            paired[i] = end is not None and paired[end + 1]
            closing[char] = i
        else:
            paired[i] = paired[i + 1]
    parts, start = [], 0
    for i, char in enumerate(text):
        if char == "," and paired[i + 1]:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return parts


MAX_LIST_DEPTH = 4


def _scalar(value: str, depth: int = 0):
    value = _uncomment(value).strip()
    if not value or value.lower() in ("null", "none", "~"):
        return None
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    if value.startswith("[[") and value.endswith("]]"):
        return value
    if value.startswith("[") and value.endswith("]"):
        # Each level rescans its whole value, and front matter is re-parsed on reads.
        if depth >= MAX_LIST_DEPTH:
            raise ValueError("Front matter lists are nested too deeply")
        return [_scalar(part, depth + 1) for part in _split_list(value[1:-1]) if part.strip()]
    if value[0] in "\"'" and value[-1:] == value[0]:
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value[1:-1]
        except (RecursionError, MemoryError) as exc:
            raise ValueError("Front matter value is too complex") from exc
    return value


_UNSAFE_BREAKS = {"\u0085": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"}


def dump_front_matter_value(value) -> str:
    """Serialize a front-matter value without raw Unicode line breaks."""
    import json
    dumped = json.dumps(value, ensure_ascii=False)
    for raw, escaped in _UNSAFE_BREAKS.items():
        dumped = dumped.replace(raw, escaped)
    return dumped


def _front_matter_lines(text: str) -> list[str]:
    if text == "":
        return []
    parts = text.split("\n")
    lines = [part + "\n" for part in parts[:-1]]
    if parts[-1] != "":
        lines.append(parts[-1])
    return lines


def parse_front_matter(text: str) -> tuple[dict, str]:
    lines = _front_matter_lines(text)
    if not lines or lines[0].strip() != "---":
        return {}, text
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        raise ValueError("Unclosed front matter")
    data: dict = {}
    current = None
    item = None
    for line in lines[1:end]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0 and ":" in stripped:
            key, value = stripped.split(":", 1)
            current = key.strip()
            data[current] = _scalar(value) if _uncomment(value).strip() else []
            item = None
        elif current and stripped.startswith("- "):
            if not isinstance(data[current], list):
                raise ValueError("Invalid front matter list")
            value = stripped[2:].strip()
            if re.match(r"^[\w-]+:\s", value):
                key, val = value.split(":", 1)
                item = {key: _scalar(val)}
                data[current].append(item)
            else:
                data[current].append(_scalar(value))
                item = None
        elif current and item is not None and ":" in stripped:
            key, value = stripped.split(":", 1)
            item[key.strip()] = _scalar(value)
        else:
            raise ValueError("Unsupported front matter syntax")
    return data, "".join(lines[end + 1:])


def slugify(heading: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^\w\s-]", "", heading.lower()).strip().replace(" ", "-")) or "section"


def parse_sections(body: str, fm: NoteFrontMatter) -> list[NoteSection]:
    overrides = {s.anchor: s.classification for s in fm.sections}
    if len(overrides) != len(fm.sections):
        raise ValueError("Duplicate section override")
    result, used, stack = [], {"__preamble__"}, []
    next_suffix: dict[str, int] = {}
    heading, level, anchor, content = "", 0, "__preamble__", []
    effective = max((fm.classification, overrides.get("__preamble__", fm.classification)), key=classification_rank)
    fence = None
    def flush():
        if content or level:
            result.append(NoteSection(anchor, heading, level, "".join(content).strip(), effective))
    for line in body.splitlines(keepends=True):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if marker:
            token = marker.group(1)
            if fence is None:
                fence = (token[0], len(token))
            elif token[0] == fence[0] and len(token) >= fence[1] and not line[marker.end():].strip():
                fence = None
            content.append(line)
            continue
        stripped = line.rstrip()
        # The title is trimmed with str methods: a lazy regex group here is cubic.
        match = None if fence else re.match(r"^(#{1,3})(?=\s)", stripped)
        if match:
            flush()
            title = stripped[match.end():].lstrip()
            heading, level = title.rstrip("#").rstrip() or title[0], len(match.group(1))
            base = slugify(heading)
            anchor, suffix = base, next_suffix.get(base, 2)
            while anchor in used:
                anchor = f"{base}-{suffix}"
                suffix += 1
            next_suffix[base] = suffix
            used.add(anchor)
            while stack and stack[-1][0] >= level:
                stack.pop()
            effective = max([fm.classification, overrides.get(anchor, fm.classification), *(v for _, v in stack)], key=classification_rank)
            stack.append((level, effective))
            content = []
        else:
            content.append(line)
    flush()
    if set(overrides) - used:
        raise ValueError("Unmatched section override")
    return result


_LINK_STOP = re.compile(r"[\]|]")


def _relation_before(body: str, start: int, floor: int) -> str | None:
    """Return the ``relation::`` prefix ending at ``start``, if there is one."""
    end = start
    while end > floor and body[end - 1].isspace():
        end -= 1
    if end - 2 < floor or body[end - 2:end] != "::":
        return None
    end -= 2
    begin = end
    while begin > floor and (body[begin - 1].isalnum() or body[begin - 1] in "_-"):
        begin -= 1
    return body[begin:end] or None


def extract_links(body: str, note_id: str, supersedes: str | None = None) -> list[TypedLink]:
    # A single forward scan: a regex over this grammar is quadratic on long words
    # and on repeated unclosed brackets.
    links, position, floor = [], 0, 0
    while (start := body.find("[[", position)) >= 0:
        stop = _LINK_STOP.search(body, start + 2)
        if stop is None:
            break
        close = stop.start()
        if close == start + 2:
            position = start + 1
            continue
        if stop.group() == "|":
            close = body.find("]", close)
            if close < 0:
                break
        if not body.startswith("]]", close):
            position = close
            continue
        target = body[start + 2:stop.start()].strip()
        links.append(TypedLink(note_id, target, _relation_before(body, start, floor) or "links_to"))
        position = floor = close + 2
    if supersedes:
        target = re.sub(r"^\[\[|\]\]$", "", str(supersedes)).split("|")[0]
        links.append(TypedLink(note_id, target, "supersedes"))
    return links


def content_hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.replace("\r\n", "\n").replace("\r", "\n").encode()).hexdigest()


def load_note(path: Path | str, vault_root: Path | str, *, data: bytes | None = None) -> VaultNote:
    path, root = Path(path), Path(vault_root)
    raw = (path.read_bytes() if data is None else data).decode("utf-8")
    data, body = parse_front_matter(raw)
    known = {f.name for f in fields(NoteFrontMatter)} - {"extra"}
    if "classification" not in data:
        raise ValueError("Missing classification")
    if any(k not in known and difflib.get_close_matches(k.casefold(), known, n=1, cutoff=0.8) for k in data):
        raise ValueError("Unrecognized front matter key")
    kwargs = {k: v for k, v in data.items() if k in known}
    kwargs["sections"] = [SectionOverride(**x) for x in (kwargs.get("sections") or [])]
    kwargs["zones"] = kwargs.get("zones") or []
    if isinstance(kwargs["zones"], str):
        kwargs["zones"] = [kwargs["zones"]]
    if kwargs.get("approval_status", "draft") not in ("draft", "in_review", "approved", "withdrawn"):
        raise ValueError("Invalid approval status")
    kwargs["extra"] = {k: v for k, v in data.items() if k not in known}
    fm = NoteFrontMatter(**kwargs)
    for name in ("valid_from", "valid_to", "recorded_at", "recorded_until", "retention_date", "published_at"):
        value = getattr(fm, name)
        if value:
            try:
                _instant(value)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid {name}") from exc
    expiry = fm.extra.get("expires_at")
    if expiry is not None:
        if not isinstance(expiry, str) or not expiry.strip():
            raise ValueError("Invalid expires_at")
        try:
            fm.extra["expires_at"] = _instant(expiry).isoformat()
        except (ValueError, TypeError) as exc:
            raise ValueError("Invalid expires_at") from exc
    classification_rank(fm.classification)
    for override in fm.sections:
        classification_rank(override.classification)
    note_id = path.relative_to(root).with_suffix("").as_posix()
    digest = content_hash(raw)
    note = VaultNote(note_id, path.relative_to(root), fm, body, parse_sections(body, fm), extract_links(body, note_id, fm.supersedes), digest, raw)
    note.source_path = path.resolve()
    note._vault_root = root.resolve()
    return note


def vault_paths(root: Path):
    root = root.resolve()
    return [p for p in sorted(root.rglob("*.md")) if p.is_file() and p.resolve().is_relative_to(root) and not any(part.startswith(".") for part in p.relative_to(root).parts)]


def load_vault(vault_root: Path | str) -> list[VaultNote]:
    root = Path(vault_root).resolve()
    return [load_note(p, root) for p in vault_paths(root)]


def _instant(value: str | date | datetime) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, date):
        result = datetime.combine(value, datetime.min.time())
    else:
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result.astimezone(timezone.utc)


def is_active_at(note_or_fm: VaultNote | NoteFrontMatter, as_of_valid: str | None = None, as_of_recorded: str | None = None) -> bool:
    fm = note_or_fm.front_matter if isinstance(note_or_fm, VaultNote) else note_or_fm
    now = datetime.now(timezone.utc)
    for start, end, when in ((fm.valid_from, fm.valid_to, as_of_valid), (fm.recorded_at, fm.recorded_until, as_of_recorded)):
        t = _instant(when) if when else now
        if (start and _instant(start) > t) or (end and t >= _instant(end)):
            return False
    if isinstance(note_or_fm, VaultNote) and getattr(note_or_fm, "source_path", None):
        root = note_or_fm.source_path
        for _ in note_or_fm.path.parts:
            root = root.parent
        for event in read_end_record_history(root).get(note_or_fm.note_id, []):
            valid = _instant(as_of_valid) if as_of_valid else now
            recorded = _instant(as_of_recorded) if as_of_recorded else now
            if recorded >= _instant(event["recorded_until"]) and valid >= _instant(event["valid_to"]):
                return False
    expiry = fm.extra.get("expires_at")
    if expiry and _instant(expiry) <= now:
        return False
    return True


def current_note_events(notes, *, include_future=False):
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    events = []
    for note in notes:
        if not note:
            continue
        if not include_future and note.get("recorded_at") and _instant(note["recorded_at"]) > now:
            continue
        for field in ("recorded_at", "valid_to", "recorded_until"):
            if note.get(field) and (include_future or _instant(note[field]) <= now):
                events.append({"note_id": note["note_id"], "field": field, "timestamp": note[field]})
        if note.get("supersedes") and note.get("recorded_at"):
            events.append({"note_id": note["note_id"], "field": "supersedes", "timestamp": note["recorded_at"]})
    return events


def stage_file(path: Path, text: str) -> Path:
    """Write ``text`` in full beside ``path``, ready for ``publish_file``."""
    # open("x") rather than mkstemp, so the file gets the usual umask permissions.
    temporary = path.parent / f".{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def publish_file(temporary: Path, path: Path) -> None:
    """Give a staged file its name, whole or not at all, without overwriting.

    Without hard links only writers that come through here are kept from overwriting.
    """
    try:
        os.link(temporary, path)
    except FileExistsError:
        raise
    except OSError:  # The filesystem has no hard links.
        # One writer at a time checks the name is free, then renames a complete file.
        claim = path.parent / f".{path.name}.claim"
        try:
            claim.open("x").close()
        except FileExistsError as exc:
            raise OSError(f"Another write of {path.name} is unfinished; remove {claim} if none is running") from exc
        try:
            if path.exists():
                raise FileExistsError(str(path))
            os.replace(temporary, path)
        finally:
            claim.unlink(missing_ok=True)


@contextmanager
def file_lock(path: Path, timeout: float | None = None):
    """Hold ``path`` exclusively across processes; the system frees it if one dies.

    With ``timeout``, TimeoutError after that many seconds. Windows always gives up after about ten.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.open("xb").close()
    except FileExistsError:
        pass
    # Read-only is enough for flock, so another user's lock file does not block this one.
    with path.open("rb" if fcntl else "a+b") as stream:
        if fcntl and timeout is not None:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("The vault is busy; try again") from None
                    time.sleep(0.02)
        elif fcntl:
            fcntl.flock(stream, fcntl.LOCK_EX)
        else:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            if fcntl:
                # Explicitly, so a forked child holding the descriptor does not keep the lock.
                fcntl.flock(stream, fcntl.LOCK_UN)
            else:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def file_lock_held(path: Path) -> bool:
    """Whether some process holds ``file_lock(path)`` now. Never waits, and creates nothing."""
    with path.open("rb" if fcntl else "r+b") as stream:
        try:
            if fcntl:
                # Shared, so that two processes that only look do not see each other.
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
                fcntl.flock(stream, fcntl.LOCK_UN)
            else:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        except BlockingIOError:
            return True
        except PermissionError:
            if fcntl:
                raise
            return True
    return False


def write_new_file(path: Path, text: str) -> None:
    """Create ``path`` with ``text``; never overwrite, never leave a partial file."""
    temporary = stage_file(path, text)
    try:
        publish_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_end_record(root, event):
    """Create an exclusively created closure ledger entry."""
    import json
    ledger = Path(root).resolve() / ".kognos" / "end-records"
    ledger.mkdir(parents=True, exist_ok=True)
    path = ledger / (hashlib.sha256(event["note_id"].encode()).hexdigest() + ".md")
    write_new_file(path, json.dumps(event, sort_keys=True) + "\n")
    return path


def read_end_record_history(root):
    import json
    ledger = Path(root).resolve() / ".kognos" / "end-records"
    history = {}
    for path in sorted(ledger.glob("*.md")):
        event = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(event, dict) or not isinstance(event.get("note_id"), str) or not event["note_id"].strip():
            raise ValueError(f"Invalid closure ledger entry: {path}")
        for field in ("valid_to", "recorded_until"):
            if not isinstance(event.get(field), str) or not event[field].strip():
                raise ValueError(f"Invalid {field} in closure ledger: {path}")
            _instant(event[field])
        history.setdefault(event["note_id"], []).append(event)
    for note_id, events in history.items():
        if len(events) == 1:
            continue
        stamps = {event["recorded_until"] for event in events}
        linked = [event for event in events if event.get("prior_recorded_until")]
        if len(stamps) != len(events) or len(linked) != len(events) - 1 or any(event["prior_recorded_until"] not in stamps for event in linked):
            raise ValueError(f"Duplicate closure ledger entry: {note_id}")
    return history


def read_replaced_closures(root):
    """All records of each note closed more than once, so past-date reads can use what was known then."""
    return {note_id: events for note_id, events in read_end_record_history(root).items() if len(events) > 1}


def read_end_records(root):
    history = read_end_record_history(root)
    result = []
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    for events in history.values():
        active = [event for event in events if _instant(event["recorded_until"]) <= now and _instant(event["valid_to"]) <= now]
        chosen = min(active or events, key=lambda event: (_instant(event["valid_to"]), _instant(event["recorded_until"])))
        result.append(chosen)
    return result


def read_unconflicted_end_records(root, committed):
    """Read the ledger, rejecting a record that replaces what an index committed outside its history."""
    records = read_end_records(root)
    for event in records:
        existing = committed(event["note_id"])
        if existing and existing != event and existing not in read_end_record_history(root).get(event["note_id"], []):
            raise ValueError("Conflicting end records")
    return records


def write_linked_end_record(root, event):
    """Append a second closure that links to an existing record for the same note."""
    import json
    ledger = Path(root).resolve() / ".kognos" / "end-records"
    ledger.mkdir(parents=True, exist_ok=True)
    path = ledger / (hashlib.sha256((event["note_id"] + "\n" + event["recorded_until"]).encode()).hexdigest() + ".md")
    write_new_file(path, json.dumps(event, sort_keys=True) + "\n")
    return path
