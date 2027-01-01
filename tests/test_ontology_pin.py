import json
import os
import subprocess
import sys
import threading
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


def _pins():
    a = {"name": "local.people", "entity_types": ["Person"]}
    b = {**a, "entity_types": ["Person", "Other"]}
    return [(pack, ontology.pack_identity(pack)["sha256"]) for pack in (a, b)]


@pytest.mark.skipif(os.name != "posix", reason="needs flock")
def test_pin_ignores_locks_outside_the_vaults(tmp_path):
    """Any account can lock / or a shared parent, and must not stop a pin by it."""
    import fcntl
    sub = tmp_path / "shared" / "vault"
    sub.mkdir(parents=True)
    (pack, digest), _ = _pins()
    held = [os.open(directory, os.O_RDONLY) for directory in (tmp_path, sub.parent, sub)]
    try:
        for descriptor in held:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
        script = "import sys,json; from kognos import ontology; ontology.pin_pack(sys.argv[1], json.loads(sys.argv[2]), sys.argv[3])"
        subprocess.run([sys.executable, "-c", script, str(sub), json.dumps(pack), digest], check=True, timeout=20)
    finally:
        for descriptor in held:
            os.close(descriptor)


@pytest.mark.skipif(os.name != "posix", reason="needs POSIX modes")
def test_pin_below_a_parent_that_cannot_be_listed(tmp_path):
    parent = tmp_path / "srv"
    sub = parent / "vault"
    sub.mkdir(parents=True)
    (pack, digest), _ = _pins()
    program = [sys.executable, "-c", (
        "import os, sys, json\n"
        "from kognos import ontology\n"
        "import kognos.vault, kognos.writeback\n"
        "if os.getuid() == 0: os.setgid(65534); os.setuid(65534)\n"
        "try: os.listdir(sys.argv[4]); sys.exit(3)\n"
        "except PermissionError: pass\n"
        "ontology.pin_pack(sys.argv[1], json.loads(sys.argv[2]), sys.argv[3])\n"), str(sub), json.dumps(pack), digest, str(parent)]
    modes = {}
    for directory in (tmp_path, *tmp_path.parents):
        if os.stat(directory).st_uid == os.getuid() and not os.stat(directory).st_mode & 0o001:
            modes[directory] = os.stat(directory).st_mode
            os.chmod(directory, modes[directory] | 0o001)
    try:
        sub.chmod(0o777)
        parent.chmod(0o111 if os.getuid() else 0o711)
        subprocess.run(program, check=True, timeout=20)
    finally:
        parent.chmod(0o755)
        for directory, mode in modes.items():
            os.chmod(directory, mode)
    assert (sub / ".kognos/ontology.json").exists()


def test_unreadable_parent_pin_is_not_taken_as_absent(tmp_path, monkeypatch):
    sub = tmp_path / "sub"
    sub.mkdir()
    (a, first), (b, second) = _pins()
    ontology.pin_pack(tmp_path, a, first)
    read = type(tmp_path).read_text
    def refused(self, *args, **kwargs):
        if self == tmp_path / ".kognos/ontology.json":
            raise PermissionError(str(self))
        return read(self, *args, **kwargs)
    monkeypatch.setattr(type(tmp_path), "read_text", refused)
    with pytest.raises(ValueError, match="Unable to verify"):
        ontology.pin_pack(sub, a, first)
    assert not (sub / ".kognos/ontology.json").exists()


def test_crashed_pin_leaves_nothing_that_blocks(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    (a, first), (b, second) = _pins()
    program = ("import os, sys, json\nfrom kognos import ontology\n"
               "os.link = lambda *a, **k: os._exit(9)\n"
               "ontology.pin_pack(sys.argv[1], json.loads(sys.argv[2]), sys.argv[3])")
    for crashed, other in ((tmp_path, sub), (sub, tmp_path)):
        run = subprocess.run([sys.executable, "-c", program, str(crashed), json.dumps(b), second], timeout=20)
        assert run.returncode == 9 and (crashed / ".kognos/ontology.pending").exists()
        assert not (crashed / ".kognos/ontology.json").exists()
        ontology.pin_pack(other, a, first)
        (other / ".kognos/ontology.json").unlink()


@pytest.mark.parametrize("round", range(8))
def test_parallel_conflicting_pins_leave_one_and_only_one(tmp_path, round):
    vaults = [tmp_path, tmp_path / "x" / "sub"]
    vaults[1].mkdir(parents=True)
    pins = _pins()
    program = ("import sys, json, time\nfrom kognos import ontology\nimport kognos.vault, kognos.writeback\n"
               "print('ready', flush=True); sys.stdin.readline()\n"
               "try: ontology.pin_pack(sys.argv[1], json.loads(sys.argv[2]), sys.argv[3])\n"
               "except ValueError: sys.exit(4)")
    running = [subprocess.Popen([sys.executable, "-c", program, str(vault), json.dumps(pack), digest],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
               for vault, (pack, digest) in zip(vaults, pins)]
    for process in running:
        assert process.stdout.readline() == "ready\n"
    for process in running:
        process.stdin.write("\n")
        process.stdin.flush()
    codes = [process.wait(timeout=30) for process in running]
    for process in running:
        process.stdin.close()
        process.stdout.close()
    assert sorted(codes) == [0, 4]
    assert [(vault / ".kognos/ontology.json").exists() for vault in vaults] == [code == 0 for code in codes]


@pytest.mark.parametrize("paused, other", [("x/sub", "."), (".", "x/sub")])
def test_pins_that_overlap_between_check_and_publish_never_both_land(tmp_path, monkeypatch, paused, other):
    """Drive the interleaving itself: one pin has checked and not yet published when the other starts."""
    (tmp_path / "x/sub").mkdir(parents=True)
    pins = _pins()
    checked, resume, link = threading.Event(), threading.Event(), os.link
    outcome = {}
    def pause(source, target):
        if (tmp_path / paused).resolve() / ".kognos/ontology.json" == target:
            checked.set()
            assert resume.wait(20)
        return link(source, target)
    monkeypatch.setattr(os, "link", pause)
    def pin(where, chosen):
        try:
            outcome[where] = ontology.pin_pack(tmp_path / where, *chosen)
        except ValueError as exc:
            outcome[where] = exc
    first = threading.Thread(target=pin, args=(paused, pins[0]))
    first.start()
    assert checked.wait(20)
    second = threading.Thread(target=pin, args=(other, pins[1]))
    second.start()
    second.join(0.5)
    resume.set()
    first.join(20)
    second.join(20)
    assert isinstance(outcome[paused], dict) and isinstance(outcome[other], ValueError)
    assert not (tmp_path / other / ".kognos/ontology.json").exists()
