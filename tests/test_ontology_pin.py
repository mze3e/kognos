import json
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from kognos import ontology
from kognos.cli import main


def test_pack_pin_and_changed_content(tmp_path, capsys):
    vault = tmp_path / "vault"
    vault.mkdir()
    note = vault / "n.md"
    note.write_text("---\nontology_class: Person\ntitle: Alex\nclassification: internal\n---\nAlex")
    source = tmp_path / "ontology.json"
    data = {"name": "local.people", "entity_types": ["Person"]}
    source.write_text(json.dumps(data))
    pack = ontology.load_ontology_pack(source)
    assert ontology.load_ontology_pack(source) is pack
    assert ontology.load_ontology_pack(pack) is pack
    with pytest.raises(FrozenInstanceError):
        pack.entity_types[0].name = "different"
    options = ["--pack", str(source), "--vault", str(vault)]
    assert main(["ontology", "show", *options]) == 0
    digest = json.loads(capsys.readouterr().out)["sha256"]
    assert main(["ontology", "pin", *options, "--expect", "wrong"]) == 1
    pin = ["ontology", "pin", *options, "--expect", digest]
    assert main(pin) == main(pin) == 0
    assert main(["ingest", str(note), *options, "--mode", "light", "--db", ":memory:"]) == 0
    source.write_text(json.dumps({**data, "entity_types": ["Person", "Other"]}))
    assert main(pin) == 1
    assert main(["validate", str(note), *options]) == 1
    assert main(["ingest", str(note), *options, "--mode", "light", "--db", ":memory:"]) == 1


def test_duplicate_entry_points_are_rejected_before_loading(monkeypatch):
    plugin = SimpleNamespace(name="test.duplicate", load=lambda: pytest.fail("ambiguous plugin executed"))
    monkeypatch.setattr(ontology, "entry_points", lambda **kw: (plugin, plugin))
    with pytest.raises(ValueError, match="Duplicate"):
        ontology.load_ontology_pack(plugin.name)


def test_ancestor_and_copied_note_retain_binding(tmp_path):
    from dataclasses import replace
    from kognos.vault import load_note
    root = tmp_path / "vault"
    sub = root / "sub"
    sub.mkdir(parents=True)
    note = sub / "n.md"
    note.write_text("---\nontology_class: Person\ntitle: Alex\nclassification: internal\n---\nAlex")
    a = {"name": "local.people", "entity_types": ["Person"]}
    b = {**a, "entity_types": ["Person", "Other"]}
    source = tmp_path / "b.json"
    source.write_text(json.dumps(b))
    ontology.pin_pack(root, a, ontology.pack_identity(a)["sha256"])
    for bound in [replace(load_note(note, root)), load_note(note, sub)]:
        with pytest.raises(ValueError, match="does not match"):
            ontology.check_note_pack(bound, b)
    options = ["--vault", str(sub), "--pack", str(source)]
    assert main(["ingest", str(note), *options, "--mode", "light", "--db", ":memory:"]) == 1
    assert main(["validate", str(note), *options]) == 1
    with pytest.raises(ValueError, match="does not match"):
        ontology.pin_pack(sub, b, ontology.pack_identity(b)["sha256"])


def test_pack_rejects_duplicate_fields_and_never_publishes_partial_pin(tmp_path, monkeypatch):
    source = tmp_path / "duplicate.json"
    source.write_text('{"name":"one","name":"two","entity_types":["Person"]}')
    with pytest.raises(ValueError, match="Duplicate"):
        ontology.load_ontology_pack(source)
    pack = {"name": "local.people", "entity_types": ["Person"]}
    digest = ontology.pack_identity(pack)["sha256"]
    def interrupted(*args, **kwargs):
        raise OSError("interrupted")
    with monkeypatch.context() as patch:
        patch.setattr("os.link", interrupted)
        with pytest.raises(OSError):
            ontology.pin_pack(tmp_path, pack, digest)
    assert not (tmp_path / ".kognos/ontology.json").exists()
    assert ontology.pin_pack(tmp_path, pack, digest)["sha256"] == digest


def test_pack_name_collisions_and_allowed_values(monkeypatch):
    values = ["safe"]
    raw = {"name": "fixture.collision", "entity_types": ["Person"],
           "shapes": [{"shape_id": "p", "target_class": "Person",
                       "properties": [{"path": "role", "allowed_values": values}]}]}
    pack = ontology.load_ontology_pack(raw)
    values.append("changed")
    assert pack.shapes[0].properties[0].allowed_values == ("safe",)
    plugin = SimpleNamespace(name=pack.name, load=lambda: pytest.fail("plugin executed"))
    monkeypatch.setattr(ontology, "entry_points", lambda **kw: (plugin,))
    with pytest.raises(ValueError, match="already registered"):
        ontology.register_ontology_pack(pack)
    monkeypatch.setitem(ontology._REGISTRY, pack.name, pack)
    with pytest.raises(ValueError, match="Duplicate"):
        ontology.load_ontology_pack(pack.name)


def test_parent_cannot_invalidate_existing_nested_pin(tmp_path):
    sub = tmp_path / "deep" / "sub"
    sub.mkdir(parents=True)
    a = {"name": "local.people", "entity_types": ["Person"]}
    b = {**a, "entity_types": ["Person", "Other"]}
    def pin(root, pack):
        return ontology.pin_pack(root, pack, ontology.pack_identity(pack)["sha256"])
    pin(sub, a)
    with pytest.raises(ValueError, match="does not match"):
        pin(tmp_path, b)
    assert not (tmp_path / ".kognos" / "ontology.json").exists()
    assert pin(tmp_path, a) == pin(sub, a)
