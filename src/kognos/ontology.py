"""Pluggable ontology definitions and deterministic SHACL-style validation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from importlib.metadata import entry_points
import json
from pathlib import Path
import re
from typing import Any

from .models import CLASSIFICATIONS, classification_rank, VaultNote


@dataclass
class PropertyShape:
    path: str
    datatype: str | None = None
    required: bool = False
    allowed_values: list[Any] | None = None
    min_count: int = 0
    max_count: int | None = None
    pattern: str | None = None


@dataclass
class ShaclShape:
    shape_id: str
    target_class: str
    properties: list[PropertyShape] = field(default_factory=list)
    classification_floor: str = "public"


@dataclass
class EntityType:
    name: str
    classification_floor: str = "public"


@dataclass
class RelationType:
    name: str
    source_classes: list[str] = field(default_factory=list)
    target_classes: list[str] = field(default_factory=list)


@dataclass
class OntologyPack:
    name: str
    entity_types: list[EntityType]
    relations: list[RelationType] = field(default_factory=list)
    shapes: list[ShaclShape] = field(default_factory=list)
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


def _pack(data: Any) -> OntologyPack:
    if is_dataclass(data):
        data = asdict(data)
    if not isinstance(data, dict):
        raise ValueError("Ontology pack must be an object")
    try:
        pack = OntologyPack(
            name=data["name"],
            version=data.get("version"),
            entity_types=[EntityType(**x) if isinstance(x, dict) else EntityType(x) for x in data["entity_types"]],
            relations=[RelationType(**x) for x in data.get("relations", [])],
            shapes=[ShaclShape(shape_id=x["shape_id"], target_class=x["target_class"], properties=[PropertyShape(**p) for p in x.get("properties", [])], classification_floor=x.get("classification_floor", "public")) for x in data.get("shapes", [])],
        )
        if not isinstance(pack.name, str) or not re.fullmatch(r"kognita-[a-z0-9]+(?:-[a-z0-9]+)*-ontology", pack.name):
            raise ValueError("Invalid ontology pack name")
        names = [x.name for x in pack.entity_types]
        if not names or any(not isinstance(n, str) or not n for n in names) or len(names) != len(set(names)):
            raise ValueError("Entity types must be unique and nonempty")
        relation_names = [x.name for x in pack.relations]
        shape_ids = [x.shape_id for x in pack.shapes]
        if any(not isinstance(n, str) or not n for n in relation_names + shape_ids) or len(relation_names) != len(set(relation_names)) or len(shape_ids) != len(set(shape_ids)):
            raise ValueError("Relation names and shape IDs must be unique and nonempty")
        for entity in pack.entity_types:
            classification_rank(entity.classification_floor)
        for relation in pack.relations:
            if not set(relation.source_classes + relation.target_classes) <= set(names):
                raise ValueError("Relation references unknown class")
        for shape in pack.shapes:
            if shape.target_class not in names:
                raise ValueError("Shape references unknown class")
            classification_rank(shape.classification_floor)
            for prop in shape.properties:
                if not prop.path or prop.datatype not in (None, "string", "integer", "number", "boolean") or not isinstance(prop.min_count, int) or prop.min_count < 0 or (prop.max_count is not None and (not isinstance(prop.max_count, int) or prop.max_count < max(prop.min_count, int(prop.required)))):
                    raise ValueError("Invalid property shape")
                if prop.allowed_values is not None and not isinstance(prop.allowed_values, (list, tuple, set)):
                    raise ValueError("allowed_values must be a collection")
                if prop.pattern is not None:
                    re.compile(prop.pattern)
        return pack
    except (KeyError, TypeError, ValueError, re.error) as exc:
        raise ValueError(f"Invalid ontology pack: {exc}") from exc


_BUILTIN = {"name": "kognita-pwm-ontology", "entity_types": [{"name": n, "classification_floor": floor} for n, floor in [("ClientProfile", "confidential"), ("Mandate", "confidential"), ("Portfolio", "confidential"), ("Advisor", "internal"), ("Account", "confidential"), ("Policy", "internal")]], "relations": [{"name": "advises", "source_classes": ["Advisor"], "target_classes": ["ClientProfile"]}, {"name": "holds", "source_classes": ["ClientProfile"], "target_classes": ["Account", "Portfolio"]}, {"name": "governed_by", "source_classes": ["Mandate", "Portfolio", "Account"], "target_classes": ["Policy"]}], "shapes": [{"shape_id": n + "Shape", "target_class": n, "properties": [{"path": "name", "datatype": "string", "required": True, "min_count": 1, "max_count": 1}]} for n in ("ClientProfile", "Mandate", "Portfolio", "Advisor", "Account", "Policy")]}
_REGISTRY: dict[str, Any] = {"kognita-pwm-ontology": _BUILTIN}


def register_ontology_pack(pack: Any) -> OntologyPack:
    result = load_ontology_pack(pack)
    if result.name in _REGISTRY:
        raise ValueError("Ontology pack already registered")
    _REGISTRY[result.name] = asdict(result)
    return result


def load_ontology_pack(source: Any = "kognita-pwm-ontology") -> OntologyPack:
    if isinstance(source, (str, Path)):
        if isinstance(source, str) and source in _REGISTRY:
            return _pack(_REGISTRY[source])
        path = Path(source)
        explicit_path = isinstance(source, Path) or "/" in source or "\\" in source
        if not explicit_path:
            path = Path("/__kognos_no_such_path__")
        if path.is_dir():
            path = path / "ontology.json"
        if path.is_file():
            try:
                return _pack(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Cannot load ontology pack: {exc}") from exc
        if str(source) in _REGISTRY:
            return _pack(_REGISTRY[str(source)])
        for ep in entry_points(group="kognos.ontology_packs"):
            if ep.name == str(source):
                value = ep.load()
                result = load_ontology_pack(value() if callable(value) else value)
                if result.name != str(source):
                    raise ValueError("Plugin name does not match ontology pack name")
                return result
        raise ValueError(f"Unknown ontology pack: {source}")
    return _pack(source)


def validate_entity(entity: dict[str, Any], pack: OntologyPack | Any, *, note_id: str | None = None) -> ValidationReport:
    pack = load_ontology_pack(pack)
    report = ValidationReport()
    eid = entity.get("id")
    cls = entity.get("ontology_class")
    types = {x.name: x for x in pack.entity_types}
    if not isinstance(cls, str) or cls not in types:
        report.add("ontology", "ontology_class", f"Unknown ontology class: {cls}", eid, note_id)
        return report
    classification = entity.get("classification")
    if classification not in CLASSIFICATIONS:
        report.add("ontology", "classification", "Missing or invalid classification", eid, note_id)
    else:
        floors = [types[cls].classification_floor] + [s.classification_floor for s in pack.shapes if s.target_class == cls]
        if classification_rank(classification) < max(map(classification_rank, floors)):
            report.add("ontology", "classification", "Classification is below the required floor", eid, note_id)
    props = entity.get("properties", {})
    if not isinstance(props, dict):
        report.add("ontology", "properties", "Properties must be an object", eid, note_id)
        return report
    declared = {p.path for shape in pack.shapes if shape.target_class == cls for p in shape.properties}
    for key in props.keys() - declared:
        report.add("ontology", key, "Undeclared property", eid, note_id)
    datatypes = {"string": lambda x: isinstance(x, str), "integer": lambda x: isinstance(x, int) and not isinstance(x, bool), "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool), "boolean": lambda x: isinstance(x, bool)}
    for shape in pack.shapes:
        if shape.target_class != cls:
            continue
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
    definition = next((r for r in pack.relations if r.name == name), None)
    if not definition:
        report.add("ontology", "relation.type", f"Unknown relation: {name}", note_id=note_id)
    elif not source or not target or source.get("ontology_class") not in [x.name for x in pack.entity_types] or target.get("ontology_class") not in [x.name for x in pack.entity_types] or (definition.source_classes and source.get("ontology_class") not in definition.source_classes) or (definition.target_classes and target.get("ontology_class") not in definition.target_classes):
        report.add(name, "relation.target", "Invalid relation source or target class", note_id=note_id)
    return report


def validate_note(note: VaultNote, pack: OntologyPack | Any) -> ValidationReport:
    fm = note.front_matter
    properties = dict(fm.extra)
    if fm.title:
        properties.setdefault("name", fm.title)
    return validate_entity({"id": note.note_id, "ontology_class": fm.ontology_class, "classification": fm.classification, "properties": properties}, pack, note_id=note.note_id)
