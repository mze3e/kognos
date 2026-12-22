import json

import pytest

from kognos import (CallerContext, EntityRegistry, IngestionPipeline, ReviewQueue,
                    ValidationReport, ValidationViolation, load_ontology_pack, register_ontology_pack,
                    validate_entity, validate_relation)
from kognos.cli import main
from kognos.vault import load_note


@pytest.fixture
def custom():
    return {"name": "kognita-demo-ontology", "entity_types": ["Person", "Project"],
            "relations": [{"name": "works_on", "source_classes": ["Person"], "target_classes": ["Project"]}],
            "shapes": [{"shape_id": "person", "target_class": "Person", "classification_floor": "internal",
                        "properties": [{"path": "name", "required": True, "datatype": "string", "pattern": "^[A-Z]", "max_count": 1},
                                       {"path": "age", "datatype": "integer", "allowed_values": [20, 30]}]}]}


def entity(**kwargs):
    return {"id": "p", "ontology_class": "Person", "classification": "internal", "properties": {"name": "Alex", "age": 20}, **kwargs}


def test_pack_loading_and_validation(tmp_path, custom):
    assert load_ontology_pack().name == "kognita-pwm-ontology"
    path = tmp_path / "ontology.json"
    path.write_text(json.dumps(custom))
    assert load_ontology_pack(tmp_path).name == custom["name"]
    register_ontology_pack(custom)
    pack = load_ontology_pack(custom["name"])
    assert validate_entity(entity(), pack).conforms
    assert not validate_entity(entity(properties={}), pack).conforms
    assert not validate_entity(entity(properties={"name": "alex", "age": "20"}), pack).conforms
    assert not validate_entity(entity(classification="public"), pack).conforms
    assert not validate_entity(entity(ontology_class="Unknown"), pack).conforms
    assert not validate_relation({"type": "works_on", "source": "p", "target": "p"}, {"p": entity()}, pack).conforms
    assert validate_relation({"type": "works_on", "source": "p", "target": "q"}, {"p": entity(), "q": entity(id="q", ontology_class="Project")}, pack).conforms
    with pytest.raises(ValueError):
        load_ontology_pack({"name": "bad", "entity_types": []})


def test_registry_merge_split_and_ambiguity(tmp_path):
    db = str(tmp_path / "db")
    registry = EntityRegistry(db)
    a = registry.create("Alex", "Person", aliases=["A", "Al"], actor="admin", reason="test", collection="docs", zones=["team"], classification="internal")
    b = registry.create("Blair", "Person", aliases=["B"], actor="admin", reason="test", collection="docs", zones=["team"], classification="internal")
    registry.add_alias(b, "A", actor="admin", reason="test")
    assert registry.resolve("a").status == "ambiguous"
    registry.merge(a, b, actor="admin", reason="test")
    assert registry.canonical_id(b) == a
    assert registry.resolve("Blair").entity_id == a
    c = registry.split(a, "Blair", ["Blair", "B"], actor="admin", reason="test")
    assert registry.resolve("B").entity_id == c
    assert [x["kind"] for x in registry.history(a)] == ["create", "merge", "split"]
    registry.close()
    reopened = EntityRegistry(db)
    assert reopened.resolve("Blair").entity_id == c
    reopened.close()


def test_review_scope_and_decisions(tmp_path):
    queue = ReviewQueue(str(tmp_path / "db"))
    caller = CallerContext("reviewer", "review", ["docs"], ["team"], "confidential", allow_drafts=True)
    other = CallerContext("other", "review", ["docs"], ["team"], "public")
    item = queue.enqueue({"text": "private"}, ValidationReport(), collection="docs", zones=["team"], classification="internal", submitted_by="submitter")
    assert not queue.list_items(other)
    with pytest.raises(LookupError):
        queue.decide(item, other, "approve", "ok")
    queue.decide(item, caller, "approve", "checked")
    assert queue.get(item, caller)["status"] == "approved"
    assert queue.history(item, caller)[0]["reviewer"] == "reviewer"
    for decision, status in [("reject", "rejected"), ("request_changes", "changes_requested")]:
        ident = queue.enqueue({}, ValidationReport(), collection="docs", zones=["team"], classification="internal", submitted_by="submitter")
        queue.decide(ident, caller, decision, "reason")
        assert queue.get(ident, caller)["status"] == status
    bad = ValidationReport(False, [ValidationViolation("shape", "name", "Violation", "missing")])
    ident = queue.enqueue({}, bad, collection="docs", zones=["team"], classification="internal", submitted_by="submitter")
    with pytest.raises(ValueError):
        queue.decide(ident, caller, "approve", "reason")
    queue.close()


def test_ingestion_and_cli(tmp_path, custom, capsys):
    vault = tmp_path / "vault"
    vault.mkdir()
    path = vault / "note.md"
    path.write_text('---\nontology_class: Person\ntitle: Alex\ncollection: docs\nzones: [team]\nclassification: internal\napproval_status: approved\nvalid_from: 2020-01-01\n---\n# Intro\nAlex works on a Project.\n')
    packpath = tmp_path / "pack.json"
    packpath.write_text(json.dumps(custom))
    note = load_note(path, vault)
    db = str(tmp_path / "db")
    registry, queue = EntityRegistry(db), ReviewQueue(db)
    registry.create("Alex", "Person", actor="admin", reason="test", collection="docs", zones=["team"], classification="internal")
    pipeline = IngestionPipeline(custom, registry, queue)
    deep = pipeline.ingest(note, "deep", extraction={"entities": [entity(properties={})]}, submitted_by="analyst")
    assert deep.approval_status == "in_review" and not deep.report.conforms
    assert deep.front_matter.valid_from == "2020-01-01"
    medium = pipeline.ingest(note, "medium")
    assert medium.links[0]["wikilink"]
    light = pipeline.ingest(note, "light")
    assert "Project" in light.tags[0]["ontology_classes"]
    verified = pipeline.ingest(note, "deep", extraction={"entities": [entity()]}, verified=True, verifier="reviewer", source_ref="evidence", submitted_by="analyst")
    assert verified.report.conforms and verified.approval_status == "draft"
    registry.close()
    queue.close()
    assert main(["validate", str(path), "--vault", str(vault), "--pack", str(packpath)]) == 0
    assert main(["ingest", str(path), "--vault", str(vault), "--pack", str(packpath), "--db", db, "--mode", "light"]) == 0
    assert main(["review", "--db", db, "--caller", "r", "--collection", "docs", "--zone", "team", "--ceiling", "internal"]) == 0
    assert "in_review" in capsys.readouterr().out
