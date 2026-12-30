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
