"""Pluggable ontology definitions and deterministic SHACL-style validation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from importlib.metadata import entry_points
from functools import lru_cache
import hashlib
import json
from threading import RLock
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Sequence

from .models import CLASSIFICATIONS, classification_rank, VaultNote


@dataclass(frozen=True)
class PropertyShape:
    path: str
    datatype: str | None = None
    required: bool = False
    allowed_values: Sequence[Any] | None = None
    min_count: int = 0
    max_count: int | None = None
    pattern: str | None = None


@dataclass(frozen=True)
class ShaclShape:
    shape_id: str
    target_class: str
    properties: Sequence[PropertyShape] = field(default_factory=tuple)
    classification_floor: str = "public"


@dataclass(frozen=True)
class EntityType:
    name: str
    classification_floor: str = "public"


@dataclass(frozen=True)
class RelationType:
    name: str
    source_classes: Sequence[str] = field(default_factory=tuple)
    target_classes: Sequence[str] = field(default_factory=tuple)


@dataclass(frozen=True)
class OntologyPack:
    name: str
    entity_types: Sequence[EntityType]
    relations: Sequence[RelationType] = field(default_factory=tuple)
    shapes: Sequence[ShaclShape] = field(default_factory=tuple)
    version: str | None = None


@dataclass
class ValidationViolation:
    shape_id: str
    property_path: str
    severity: str
    message: str
    entity_id: str | None = None
    note_id: str | None = None


@dataclass
class ValidationReport:
    conforms: bool = True
    violations: list[ValidationViolation] = field(default_factory=list)

    def add(self, shape_id: str, path: str, message: str, entity_id: str | None = None, note_id: str | None = None) -> None:
        self.conforms = False
        self.violations.append(ValidationViolation(shape_id, path, "Violation", message, entity_id, note_id))


class _Loaded(OntologyPack):
    """Validated snapshot. No mutable containers from the source are retained."""


def _property(data):
    item = PropertyShape(**data)
    if item.allowed_values is None:
        return item
    values = item.allowed_values
    if not isinstance(values, (list, tuple, set)) or any(
            type(value) not in (str, int, float, bool, type(None)) for value in values):
        raise ValueError("Expected scalar allowed values")
    if isinstance(values, set):
        values = sorted(values, key=repr)
    return PropertyShape(**{**data, "allowed_values": tuple(values)})


def _pack(data: Any) -> OntologyPack:
    if is_dataclass(data):
        data = asdict(data)
    if not isinstance(data, dict):
        raise ValueError("Ontology pack must be an object")
    try:
        pack = _Loaded(
            name=data["name"],
            version=data.get("version"),
            entity_types=tuple(EntityType(**x) if isinstance(x, dict) else EntityType(x) for x in data["entity_types"]),
            relations=tuple(RelationType(**{**x, "source_classes": tuple(x.get("source_classes", ())),
                "target_classes": tuple(x.get("target_classes", ()))}) for x in data.get("relations", [])),
            shapes=tuple(ShaclShape(shape_id=x["shape_id"], target_class=x["target_class"], properties=tuple(_property(p) for p in x.get("properties", [])), classification_floor=x.get("classification_floor", "public")) for x in data.get("shapes", [])),
        )
        if not isinstance(pack.name, str) or not re.fullmatch(r"[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*", pack.name):
            raise ValueError("Invalid ontology pack name")
        if pack.version is not None and not isinstance(pack.version, str):
            raise ValueError("Invalid ontology pack version")
        names = [x.name for x in pack.entity_types]
        if not names or any(not isinstance(n, str) or not n for n in names) or len(names) != len(set(names)):
            raise ValueError("Entity types must be unique and nonempty")
        relation_names = [x.name for x in pack.relations]
        shape_ids = [x.shape_id for x in pack.shapes]
        if any(not isinstance(n, str) or not n for n in relation_names + shape_ids) or len(relation_names) != len(set(relation_names)) or len(shape_ids) != len(set(shape_ids)):
            raise ValueError("Relation names and shape IDs must be unique and nonempty")
        types = {entity.name: entity for entity in pack.entity_types}
        by_type = {}
        for entity in pack.entity_types:
            classification_rank(entity.classification_floor)
        for relation in pack.relations:
            if not set(relation.source_classes + relation.target_classes) <= types.keys():
                raise ValueError("Relation references unknown class")
        for shape in pack.shapes:
            if shape.target_class not in types:
                raise ValueError("Shape references unknown class")
            by_type.setdefault(shape.target_class, []).append(shape)
            classification_rank(shape.classification_floor)
            for prop in shape.properties:
                if not isinstance(prop.path, str) or not isinstance(prop.required, bool) or not prop.path or prop.datatype not in (None, "string", "integer", "number", "boolean") or not isinstance(prop.min_count, int) or prop.min_count < 0 or (prop.max_count is not None and (not isinstance(prop.max_count, int) or prop.max_count < max(prop.min_count, int(prop.required)))):
                    raise ValueError("Invalid property shape")
                if prop.allowed_values is not None and not isinstance(prop.allowed_values, (list, tuple, set)):
                    raise ValueError("allowed_values must be a collection")
                if prop.pattern is not None:
                    re.compile(prop.pattern)
        object.__setattr__(pack, "_types", MappingProxyType(types))
        object.__setattr__(pack, "_shapes", MappingProxyType({key: tuple(value) for key, value in by_type.items()}))
        object.__setattr__(pack, "_relations", MappingProxyType({r.name: r for r in pack.relations}))
        content = json.dumps(asdict(pack), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        object.__setattr__(pack, "_digest", hashlib.sha256(content).hexdigest())
        return pack
    except (AttributeError, KeyError, TypeError, ValueError, re.error) as exc:
        raise ValueError(f"Invalid ontology pack: {exc}") from exc


_BUILTIN = {"name": "kognita-pwm-ontology", "entity_types": [{"name": n, "classification_floor": floor} for n, floor in [("ClientProfile", "confidential"), ("Mandate", "confidential"), ("Portfolio", "confidential"), ("Advisor", "internal"), ("Account", "confidential"), ("Policy", "internal")]], "relations": [{"name": "advises", "source_classes": ["Advisor"], "target_classes": ["ClientProfile"]}, {"name": "holds", "source_classes": ["ClientProfile"], "target_classes": ["Account", "Portfolio"]}, {"name": "governed_by", "source_classes": ["Mandate", "Portfolio", "Account"], "target_classes": ["Policy"]}], "shapes": [{"shape_id": n + "Shape", "target_class": n, "properties": [{"path": "name", "datatype": "string", "required": True, "min_count": 1, "max_count": 1}]} for n in ("ClientProfile", "Mandate", "Portfolio", "Advisor", "Account", "Policy")]}
_REGISTRY: dict[str, Any] = {"kognita-pwm-ontology": _BUILTIN}


_LOCK = RLock()


def _plugins(name):
    return [ep for ep in entry_points(group="kognos.ontology_packs") if ep.name == name]


def register_ontology_pack(pack: Any) -> OntologyPack:
    result = load_ontology_pack(pack)
    with _LOCK:
        if result.name in _REGISTRY or _plugins(result.name):
            raise ValueError("Ontology pack already registered")
        _REGISTRY[result.name] = result
    return result


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate ontology field")
        result[key] = value
    return result


@lru_cache(maxsize=16)
def _from_bytes(raw):
    return _pack(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields))


@lru_cache(maxsize=16)
def _named(name):
    matches = _plugins(name)
    if len(matches) + int(name in _REGISTRY) > 1:
        raise ValueError("Duplicate ontology pack name")
    if name in _REGISTRY:
        return load_ontology_pack(_REGISTRY[name])
    if not matches:
        raise ValueError(f"Unknown ontology pack: {name}")
    value = matches[0].load()
    data = value() if callable(value) else value
    if isinstance(data, str) and data == name:
        raise ValueError("Recursive ontology pack")
    result = load_ontology_pack(data)
    if result.name != name:
        raise ValueError("Plugin name does not match ontology pack name")
    return result


def load_ontology_pack(source: Any = "kognita-pwm-ontology") -> OntologyPack:
    if isinstance(source, _Loaded) and hasattr(source, "_digest"):
        return source
    if isinstance(source, str) and "/" not in source and "\\" not in source:
        with _LOCK:
            return _named(source)
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            path = path / "ontology.json"
        try:
            return _from_bytes(path.read_bytes())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot load ontology pack: {exc}") from exc
    return _pack(source)


def pack_identity(pack):
    pack = load_ontology_pack(pack)
    return {"name": pack.name, "version": pack.version, "sha256": pack._digest}


def _pin(root):
    path = Path(root) / ".kognos" / "ontology.json"
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError("Invalid ontology pin location")
    return path


def _check_pin(directory, identity):
    """Refuse a different published pin in ``directory``. An unreadable pin is not an absent one."""
    try:
        pinned = json.loads(_pin(directory).read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    except (FileNotFoundError, NotADirectoryError):
        return
    except OSError as exc:
        raise ValueError("Unable to verify an ontology pin") from exc
    if pinned != identity:
        raise ValueError("Ontology does not match this vault")


def _check_ancestors(root, identity):
    for directory in (root, *root.parents):
        _check_pin(directory, identity)


def _pin_lock(root):
    return Path(root) / ".kognos" / "locks" / "pin"


def _intent(root):
    return _pin(root).with_name("ontology.pending")


def _competing(directory, identity):
    """Whether a running pin in ``directory`` is about to publish a different pack.

    An intent counts only while its writer holds the lock, so a crashed pin blocks nobody.
    """
    from .vault import file_lock_held
    path = _intent(directory)
    if path.is_symlink():
        raise ValueError("Invalid ontology pin location")
    try:
        text = path.read_text(encoding="utf-8")
        return text != json.dumps(identity, sort_keys=True) and file_lock_held(_pin_lock(directory))
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        raise ValueError("Unable to verify an ontology pin") from exc


def _nested_vaults(root):
    import os
    def refuse(error):
        raise ValueError("Unable to verify nested vaults") from error
    for directory, children, files in os.walk(root, onerror=refuse, followlinks=False):
        if ".kognos" in children:
            children.remove(".kognos")
            if Path(directory) != root:
                yield Path(directory)


def pin_pack(root, pack, expect):
    """Bind a vault to a pack, unless a parent or a nested vault is bound to another.

    Each pin announces itself in its own ``.kognos`` before it looks at other vaults, so
    of two conflicting pins at least one sees the other. The nested one gives way and the
    outer one waits for it, for a limited time. No other directory is ever locked.
    """
    import os
    import time
    from .vault import file_lock, stage_file
    from .writeback import LOCK_SECONDS, direct_lock
    if not Path(root).is_dir():
        raise ValueError("Unknown vault")
    identity = pack_identity(pack)
    if identity["sha256"] != expect:
        raise ValueError("Ontology hash mismatch")
    root = Path(root).resolve()
    path, intent = _pin(root), _intent(root)
    text = json.dumps(identity, sort_keys=True)
    with file_lock(_pin_lock(root), timeout=LOCK_SECONDS), direct_lock(root):
        stage_file(intent, text).replace(intent)
        try:
            # An intent goes only after its pin is published, so look for the intent first.
            for directory in root.parents:
                if _competing(directory, identity):
                    raise ValueError("A parent vault is being bound to a different ontology")
            _check_ancestors(root, identity)
            deadline = time.monotonic() + LOCK_SECONDS
            for directory in _nested_vaults(root):
                while _competing(directory, identity):
                    if time.monotonic() >= deadline:
                        raise ValueError("A nested vault is being bound to a different ontology")
                    time.sleep(0.02)
                _check_pin(directory, identity)
            if not path.exists():
                # Publish a complete file without overwriting a competing pin.
                staged = stage_file(path, text)
                try:
                    os.link(staged, path)
                finally:
                    staged.unlink(missing_ok=True)
        finally:
            intent.unlink(missing_ok=True)
    return identity


def check_note_pack(note, pack):
    root = getattr(note, "_vault_root", None)
    if root is not None:
        # Enforce nested pins even when loading the same note via an outer root.
        location = (Path(root) / note.path).resolve()
        if not location.is_relative_to(Path(root).resolve()):
            raise ValueError("Note outside the vault")
        _check_ancestors(location.parent, pack_identity(pack))


def validate_entity(entity: dict[str, Any], pack: OntologyPack | Any, *, note_id: str | None = None) -> ValidationReport:
    pack = load_ontology_pack(pack)
    report = ValidationReport()
    eid = entity.get("id")
    cls = entity.get("ontology_class")
    types = pack._types
    if not isinstance(cls, str) or cls not in types:
        report.add("ontology", "ontology_class", f"Unknown ontology class: {cls}", eid, note_id)
        return report
    shapes = pack._shapes.get(cls, ())
    classification = entity.get("classification")
    if classification not in CLASSIFICATIONS:
        report.add("ontology", "classification", "Missing or invalid classification", eid, note_id)
    else:
        floors = [types[cls].classification_floor] + [s.classification_floor for s in shapes]
        if classification_rank(classification) < max(map(classification_rank, floors)):
            report.add("ontology", "classification", "Classification is below the required floor", eid, note_id)
    props = entity.get("properties", {})
    if not isinstance(props, dict):
        report.add("ontology", "properties", "Properties must be an object", eid, note_id)
        return report
    declared = {p.path for shape in shapes for p in shape.properties}
    for key in props.keys() - declared:
        report.add("ontology", key, "Undeclared property", eid, note_id)
    datatypes = {"string": lambda x: isinstance(x, str), "integer": lambda x: isinstance(x, int) and not isinstance(x, bool), "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool), "boolean": lambda x: isinstance(x, bool)}
    for shape in shapes:
        for prop in shape.properties:
            value = props.get(prop.path)
            values = [] if value is None else value if isinstance(value, list) else [value]
            if len(values) < max(prop.min_count, int(prop.required)) or (prop.max_count is not None and len(values) > prop.max_count):
                report.add(shape.shape_id, prop.path, "Property count is outside allowed range", eid, note_id)
            for value in values:
                if prop.datatype and not datatypes[prop.datatype](value):
                    report.add(shape.shape_id, prop.path, f"Expected {prop.datatype}", eid, note_id)
                if prop.allowed_values is not None and value not in prop.allowed_values:
                    report.add(shape.shape_id, prop.path, "Value is not allowed", eid, note_id)
                if prop.pattern and (not isinstance(value, str) or re.search(prop.pattern, value) is None):
                    report.add(shape.shape_id, prop.path, "Value does not match pattern", eid, note_id)
    return report


def validate_relation(relation: dict[str, Any], entities: dict[str, dict[str, Any]], pack: OntologyPack | Any, *, note_id: str | None = None) -> ValidationReport:
    pack = load_ontology_pack(pack)
    report = ValidationReport()
    name = relation.get("type")
    source_id, target_id = relation.get("source"), relation.get("target")
    source = entities.get(source_id) if isinstance(source_id, str) else None
    target = entities.get(target_id) if isinstance(target_id, str) else None
    definition = pack._relations.get(name) if isinstance(name, str) else None
    source_class = source.get("ontology_class") if source else None
    target_class = target.get("ontology_class") if target else None
    if not definition:
        report.add("ontology", "relation.type", f"Unknown relation: {name}", note_id=note_id)
    elif (not source or not target or not isinstance(source_class, str) or not isinstance(target_class, str)
            or source_class not in pack._types or target_class not in pack._types
            or (definition.source_classes and source_class not in definition.source_classes)
            or (definition.target_classes and target_class not in definition.target_classes)):
        report.add(name, "relation.target", "Invalid relation source or target class", note_id=note_id)
    return report


def _number(text: str) -> int | float:
    """Keep integer-form text exact; only a decimal part needs ``float``."""
    return float(text) if "." in text else int(text)


_NUMBERS = {"integer": (re.compile(r"-?(?:0|[1-9][0-9]*)"), int),
            "number": (re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?"), _number)}


def _typed(value, datatype):
    """Front matter holds numbers as text. Read one as a number only where the pack asks for one."""
    if isinstance(value, list):
        return [_typed(item, datatype) for item in value]
    if datatype not in _NUMBERS or not isinstance(value, str) or len(value) > 64:
        return value
    pattern, convert = _NUMBERS[datatype]
    return convert(value) if pattern.fullmatch(value) else value


def validate_note(note: VaultNote, pack: OntologyPack | Any) -> ValidationReport:
    pack = load_ontology_pack(pack)
    check_note_pack(note, pack)
    fm = note.front_matter
    properties = dict(fm.extra)
    if fm.title:
        properties.setdefault("name", fm.title)
    for shape in pack.shapes:
        if shape.target_class == fm.ontology_class:
            for prop in shape.properties:
                if prop.path in properties:
                    properties[prop.path] = _typed(properties[prop.path], prop.datatype)
    return validate_entity({"id": note.note_id, "ontology_class": fm.ontology_class, "classification": fm.classification, "properties": properties}, pack, note_id=note.note_id)
