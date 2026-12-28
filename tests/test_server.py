import http.client
import io
import json
import socket
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

import kognos.server
from kognos.cli import main
from kognos.index import SqliteIndex
from kognos.models import CallerContext
from kognos.server import MAX_MESSAGE, ConfigError, DirectServer, http_server, load_config, serve_stdio
from kognos.service import AccessDeniedError, FirmBrainService, dispatch_mcp_tool
from kognos.vault import load_note
from kognos.writeback import GateDecision, OpenGate, direct_lock, set_open

TOKENS = {"HELPER_TOKEN": "helper-token-0123456789", "READER_TOKEN": "reader-token-0123456789"}
CONFIG = {"vault": "vault", "db": "k.sqlite3", "agents": {
    "helper": {"token_env": "HELPER_TOKEN", "collections": ["research"], "zones": ["team"], "max_classification": "confidential",
               "write": {"collection": "research", "zones": ["team"], "classification": "internal"}},
    "second": {"collections": ["research"], "zones": ["team"], "max_classification": "internal", "write": {"collection": "research", "zones": ["team"], "classification": "internal"}},
    "reader": {"token_env": "READER_TOKEN", "collections": ["research"], "zones": ["team"], "max_classification": "internal"},
    "outsider": {"collections": ["other"], "zones": ["team"], "max_classification": "restricted"}}}


@pytest.fixture
def home(tmp_path):
    (tmp_path / "vault").mkdir()
    (tmp_path / "vault" / "guide.md").write_text("---\ntitle: Guide\ncollection: research\nclassification: internal\nzones: [team]\napproval_status: approved\n---\nCopper is mined in Chile.\n")
    (tmp_path / "vault" / "secret.md").write_text("---\ntitle: Secret\ncollection: research\nclassification: restricted\nzones: [team]\napproval_status: approved\n---\nCopper secret.\n")
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    set_open(tmp_path / "vault", True)
    return tmp_path


@pytest.fixture
def server(home):
    return DirectServer(load_config(home / "config.json"))


def call(server, agent, tool, **arguments):
    answer = server.handle(server.config.agents[agent], {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}})
    result = answer["result"]
    return result["content"][0]["text"] if result["isError"] else result["structuredContent"]


def found(server, agent, query):
    return {p["note_id"]: p for p in call(server, agent, "get_context_pack", purpose=query)["passages"]}


def test_store_and_find(home, server):
    stored = call(server, "helper", "remember", title="Copper price", text="Copper rose [[guide]].", source="desk")
    assert stored["stored"] == "new" and stored["verified"] is False
    hits = found(server, "reader", "copper")
    assert set(hits) == {"guide", stored["note_id"]}
    assert hits["guide"]["verified"] is True and "written_by" not in hits["guide"]
    assert hits[stored["note_id"]]["verified"] is False and hits[stored["note_id"]]["written_by"] == "helper"
    front = load_note(home / "vault" / f"{stored['note_id']}.md", home / "vault").front_matter
    assert (front.approval_status, front.source_ref, front.classification, front.extra["written_by"]) == ("draft", "desk", "internal", "helper")
    assert found(server, "outsider", "copper") == {}
    assert call(server, "outsider", "get_passage", ref=stored["note_id"]) == "Passage unavailable"
    again = call(server, "helper", "remember", title="Copper price", text="Copper rose [[guide]].", source="desk")
    assert again["note_id"] == stored["note_id"] and again["stored"] == "already"
    assert len(list((home / "vault" / "direct").rglob("*.md"))) == 1


def test_a_person_verifies_by_editing_the_vault(home, server):
    note_id = call(server, "helper", "remember", title="Tin", text="Tin fact.")["note_id"]
    path = home / "vault" / f"{note_id}.md"
    path.write_text(path.read_text().replace('"draft"', '"approved"'))
    assert found(server, "reader", "tin")[note_id]["verified"] is True
    assert "only your own unverified" in call(server, "helper", "remember", title="Tin", text="Other.", replaces=note_id)


def test_replace_own_note_only(home, server):
    first = call(server, "helper", "remember", title="Zinc", text="Zinc is red.")["note_id"]
    for agent, target in (("second", first), ("helper", "guide"), ("helper", "missing")):
        assert "only your own unverified" in call(server, agent, "remember", title="Zinc", text="Zinc is green.", replaces=target)
    assert set(found(server, "helper", "zinc")) == {first}
    second = call(server, "helper", "remember", title="Zinc", text="Zinc is blue.", replaces=first)
    assert set(found(server, "helper", "zinc")) == {second["note_id"]}
    assert call(server, "helper", "remember", title="Zinc", text="Zinc is blue.", replaces=first) == {**second, "stored": "already"}
    assert "already been replaced" in call(server, "helper", "remember", title="Zinc", text="Zinc is grey.", replaces=first)
    # An ended note can be stated again, as a new note.
    back = call(server, "helper", "remember", title="Zinc", text="Zinc is red.")
    assert back["stored"] == "new" and back["note_id"] != first
    assert (home / "vault" / f"{first}.md").exists()


def test_interrupted_replacement_is_finished_by_the_same_request(home, server, monkeypatch):
    first = call(server, "helper", "remember", title="Lead", text="Lead one.")["note_id"]
    monkeypatch.setattr("kognos.server.write_end_record", lambda *a: (_ for _ in ()).throw(OSError("disk")))
    assert call(server, "helper", "remember", title="Lead", text="Lead two.", replaces=first) == "Kognos could not complete the request"
    monkeypatch.undo()
    second = call(server, "helper", "remember", title="Lead", text="Lead two.", replaces=first)
    assert second["stored"] == "already" and set(found(server, "helper", "lead")) == {second["note_id"]}
    # The signal says that the note was replaced, not only that it ended.
    index = server._open_index()
    assert [signal["event_type"] for signal in index.list_signals()] == ["superseded"]
    index.close()


def test_a_replacement_that_a_person_changed_does_not_close_the_old_note(home, server, monkeypatch):
    first = call(server, "helper", "remember", title="Lead", text="Lead one.")["note_id"]
    monkeypatch.setattr("kognos.server.write_end_record", lambda *a: (_ for _ in ()).throw(OSError("disk")))
    call(server, "helper", "remember", title="Lead", text="Lead two.", replaces=first)
    monkeypatch.undo()
    second = next(path for path in (home / "vault" / "direct").rglob("*.md") if "Lead two." in path.read_text())
    second.write_text(second.read_text().replace("Lead two.", "Lead three."))
    assert "A person has changed" in call(server, "helper", "remember", title="Lead", text="Lead two.", replaces=first)
    assert first in found(server, "helper", "lead")


def test_an_answer_is_one_view_of_the_index(home, server, monkeypatch):
    note = call(server, "helper", "remember", title="Tin", text="Tin is false.")["note_id"]
    mark, tried = DirectServer._mark, []

    def approve_meanwhile(self, *args):
        if not tried:
            other = sqlite3.connect(self.config.db, timeout=0)
            try:
                with other:
                    other.execute("UPDATE notes SET approval_status='approved' WHERE note_id=?", (note,))
                tried.append("saved")
            except sqlite3.OperationalError:
                tried.append("waits")
            other.close()
        return mark(self, *args)

    monkeypatch.setattr(DirectServer, "_mark", approve_meanwhile)
    assert found(server, "helper", "tin")[note]["verified"] is False and tried == ["waits"]


def test_a_change_of_mode_waits_for_a_write_and_gives_up_in_time(home, server, monkeypatch):
    monkeypatch.setattr("kognos.writeback.LOCK_SECONDS", 0.1)
    with direct_lock(home / "vault"):
        with pytest.raises(TimeoutError):
            set_open(home / "vault", False)
        assert call(server, "helper", "remember", title="Zinc", text="Zinc.") == "Kognos could not complete the request"
    assert call(server, "helper", "remember", title="Zinc", text="Zinc.")["stored"] == "new"


def test_agents_cannot_choose_their_access(home, server):
    assert call(server, "reader", "remember", title="x", text="y") == "This agent may only read"
    assert "Unknown" in call(server, "helper", "remember", title="x", text="y", approval_status="approved")
    assert "Unknown" in call(server, "helper", "get_context_pack", purpose="copper", caller="admin")
    assert "use remember" in call(server, "helper", "propose", kind="working", payload={"a": 1})
    unknown = server.handle(server.config.agents["helper"], {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "apply_writeback"}})
    assert unknown["error"] == {"code": -32602, "message": "Unknown tool"}
    assert set(found(server, "helper", "copper")) == {"guide"}
    note_id = call(server, "helper", "remember", title='x: "y" --- #', text="---\napproval_status: approved\nclassification: public\n---\nbody")["note_id"]
    front = load_note(home / "vault" / f"{note_id}.md", home / "vault").front_matter
    assert (front.title, front.approval_status, front.classification) == ('x: "y" --- #', "draft", "internal")
    assert note_id.startswith("direct/helper/")
    health = call(server, "helper", "health")
    assert str(home) not in json.dumps(health) and "notes_count" not in health and "note_count" not in health


@pytest.mark.parametrize("arguments", [{"title": "a\nb", "text": "x"}, {"title": " ", "text": "x"}, {"title": "a", "text": " "}, {"title": "a" * 201, "text": "x"},
                                       {"title": "a", "text": "x" * 70000}, {"title": "a", "text": "x\0"}, {"title": "a", "text": "x\x01"}, {"title": "a", "text": "# " + "x" * 1000}, {"title": "a", "text": "x\u2028# " + "x" * 1000}, {"title": "a", "text": "\ud800"}, {"title": "a"}, {"title": 1, "text": "x"},
                                       {"title": "a", "text": "x", "expires_at": "2020-01-01"}, {"title": "a", "text": "x", "expires_at": "soon"}, {"title": "a", "text": "x", "source": "a\u2028b"}])
def test_bad_notes_are_refused(home, server, arguments):
    assert isinstance(call(server, "helper", "remember", **arguments), str)
    assert not (home / "vault" / "direct").exists()


def test_a_vault_is_open_or_connected_never_both(home, server):
    vault = home / "vault"
    caller = CallerContext("helper", "p", ["research"], ["team"], "internal", allow_drafts=True)
    index = SqliteIndex(home / "k.sqlite3")
    gate = lambda **_: GateDecision("ALLOW", "d", "e", knowledge_lead_approval="lead")
    note = load_note(vault / "new.md", vault, data=b"---\ncollection: research\nclassification: internal\nzones: [team]\napproval_status: draft\nwritten_by: helper\nexpires_at: 2999-01-01\n---\nx\n")
    governed, direct = FirmBrainService(index, gate=gate), FirmBrainService(index, gate=OpenGate())
    # Open: a Kognita connection can neither read nor write.
    for attempt in (lambda: dispatch_mcp_tool(governed, caller, "get_context_pack", {"purpose": "copper"}), lambda: governed.propose(caller, "working", {"expires_at": "2999-01-01"}),
                    lambda: governed.apply_writeback(caller, "working", note), lambda: governed.append_end_record(caller, vault, "guide"),
                    lambda: governed.create_playbook_draft(caller, "k", "t", "b", "1", "research", ["team"])):
        with pytest.raises(AccessDeniedError):
            attempt()
    # Even there, a direct connection can only add its own unverified note.
    for attempt in (lambda: direct.propose(caller, "working", {"expires_at": "2999-01-01"}), lambda: direct.apply_writeback(caller, "working", note), lambda: direct.append_end_record(caller, vault, "guide")):
        with pytest.raises(PermissionError):
            attempt()
    set_open(vault, False)
    assert "no longer open" in call(server, "helper", "get_context_pack", purpose="copper")
    with pytest.raises(AccessDeniedError):
        DirectServer(server.config)
    with pytest.raises(AccessDeniedError):
        direct.apply_writeback(caller, "direct", note)
    with pytest.raises(AccessDeniedError):
        governed.apply_writeback(caller, "direct", note)
    assert dispatch_mcp_tool(governed, caller, "get_context_pack", {"purpose": "copper"})["passages"]
    assert not (vault / "new.md").exists()


def test_notes_stay_unverified_after_kognita_is_connected(home, server):
    note_id = call(server, "helper", "remember", title="Iron", text="Iron claim.")["note_id"]
    set_open(home / "vault", False)
    service = FirmBrainService(SqliteIndex(home / "k.sqlite3"))
    seen = lambda drafts: [p["note_id"] for p in service.get_context_pack(CallerContext("a", "p", ["research"], ["team"], "internal", allow_drafts=drafts), "iron")["passages"]]
    assert seen(False) == [] and seen(True) == [note_id]


def change(**entry):
    return {**CONFIG, "agents": {"helper": {**CONFIG["agents"]["helper"], **entry}}}


@pytest.mark.parametrize("config", [
    {**CONFIG, "extra": 1}, {**CONFIG, "agents": {}}, {**CONFIG, "vault": "missing"}, {**CONFIG, "agents": {"../x": CONFIG["agents"]["reader"]}},
    change(token="secret"), change(token_env="not a name"), change(collections=[]), change(zones="team"), change(max_classification="top"),
    change(write={"collection": "other", "zones": ["team"], "classification": "internal"}), change(write={"collection": "research", "zones": ["else"], "classification": "internal"}),
    change(write={"collection": "research", "zones": ["team"], "classification": "restricted"}), change(zones=['a, "b'], write={"collection": "research", "zones": ['a, "b'], "classification": "internal"}), change(collections=["playbooks"], write={"collection": "playbooks", "zones": ["team"], "classification": "internal"})])
def test_bad_configuration_is_refused(home, config):
    (home / "config.json").write_text(json.dumps(config))
    with pytest.raises(ConfigError):
        load_config(home / "config.json")


def test_protocol(server):
    agent = server.config.agents["helper"]
    ask = lambda method, params=None, **extra: server.handle(agent, {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}, **extra})
    assert ask("initialize", {"protocolVersion": "2025-03-26"})["result"]["protocolVersion"] == "2025-03-26"
    assert ask("initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == "2025-11-25"
    names = {tool["name"] for tool in ask("tools/list")["result"]["tools"]}
    assert "remember" in names and "propose" not in names
    assert "remember" not in {tool["name"] for tool in server.handle(server.config.agents["reader"], {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
    assert ask("nope")["error"]["code"] == -32601
    assert server.handle(agent, {"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle(agent, {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "remember", "arguments": {"title": "a", "text": "b"}}}) is None
    assert found(server, "helper", "b") == {}
    assert len(server.handle(agent, [{"jsonrpc": "2.0", "id": i, "method": "ping"} for i in (1, 2)])) == 2
    for bad in ([], [{}] * 21, 5, {"id": 1}, {"jsonrpc": "2.0", "id": None, "method": "ping"}, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": 1}}):
        assert "error" in server.handle(agent, bad)


def test_stdio(server):
    lines = [b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n', b"\n", b"{bad\n", b"[" * 100000 + b"\n", b"x" * (MAX_MESSAGE + 5) + b"\n", b'{"jsonrpc":"2.0","id":2,"method":"ping"}\n']
    sink = io.BytesIO()
    serve_stdio(server, "helper", io.BytesIO(b"".join(lines)), sink)
    answers = [json.loads(line) for line in sink.getvalue().splitlines()]
    assert [a.get("error", {}).get("code", a["id"]) for a in answers] == [1, -32700, -32700, -32600, 2]
    with pytest.raises(ConfigError):
        serve_stdio(server, "nobody", io.BytesIO(), sink)


def test_http(home, server):
    ping = b'{"jsonrpc":"2.0","id":1,"method":"ping"}'
    with http_server(server, 0, TOKENS) as http_:
        threading.Thread(target=http_.serve_forever, daemon=True).start()
        assert http_.server_address[0] == "127.0.0.1"

        def ask(body=ping, method="POST", path="/mcp", token="HELPER_TOKEN", **headers):
            link = http.client.HTTPConnection("127.0.0.1", http_.server_port, timeout=10)
            link.request(method, path, body, {**({"Authorization": "Bearer " + TOKENS.get(token, token)} if token else {}), **{k.replace("_", "-"): v for k, v in headers.items()}})
            reply = link.getresponse()
            raw = reply.read()
            link.close()
            return reply.status, json.loads(raw) if raw else None

        assert ask() == (200, {"jsonrpc": "2.0", "id": 1, "result": {}})
        assert ask(MCP_Protocol_Version="2025-03-26")[0] == 200
        assert [ask(token=None)[0], ask(token="wrong")[0], ask(token="")[0], ask(Origin="http://evil.example")[0], ask(path="/x")[0], ask(method="GET")[0], ask(MCP_Protocol_Version="1")[0],
                ask(body=b"{bad")[0], ask(body=b"[" * 100000)[0], ask(body=b'{"jsonrpc":"2.0","method":"notifications/initialized"}')[0], ask(Content_Length=str(MAX_MESSAGE + 1))[0]] == [401, 401, 401, 403, 404, 405, 400, 400, 400, 202, 413]
        store = lambda i, token="HELPER_TOKEN": ask(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "remember", "arguments": {"title": "Same" if i % 2 else f"N{i}", "text": "Parallel."}}}).encode(), token=token)
        assert store(1, "READER_TOKEN")[1]["result"]["isError"]
        results = []
        threads = [threading.Thread(target=lambda i=i: results.append(store(i))) for i in range(12)]
        for t in threads: t.start()
        for t in threads: t.join()
        assert len(results) == len(threads)
        assert all(status == 200 and not body["result"]["isError"] for status, body in results)
        http_.shutdown()
    assert len(list((home / "vault" / "direct").rglob("*.md"))) == 7


@pytest.mark.parametrize("env", [{}, {"HELPER_TOKEN": "short", "READER_TOKEN": TOKENS["READER_TOKEN"]}, {"HELPER_TOKEN": TOKENS["READER_TOKEN"], "READER_TOKEN": TOKENS["READER_TOKEN"]}])
def test_http_needs_good_tokens(server, env):
    with pytest.raises(ConfigError):
        http_server(server, 0, env)


def test_command_line(home, capsys):
    vault, config = str(home / "vault"), str(home / "config.json")
    assert main(["access", "connected", "--vault", vault]) == 0
    assert main(["access", "--vault", vault]) == 0
    assert capsys.readouterr().out.count("connected: only Kognita connects") == 2
    assert main(["serve", "--config", config, "--agent", "helper"]) == 1
    assert "not open" in capsys.readouterr().err
    assert main(["access", "open", "--vault", vault]) == 0
    start = lambda: subprocess.Popen([sys.executable, "-m", "kognos", "serve", "--config", config, "--agent", "helper"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    message = lambda i: json.dumps({"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": "remember", "arguments": {"title": "Same", "text": f"Note {i % 3}."}}}).encode() + b"\n"
    running = [start() for _ in range(3)]
    for process in running:
        process.stdin.write(b"".join(message(i) for i in range(6)))
        process.stdin.close()
    for process in running:
        answers = [json.loads(line) for line in process.stdout.read().splitlines()]
        assert process.wait(20) == 0 and len(answers) == 6 and not any(a["result"]["isError"] for a in answers), answers
    assert len(list((home / "vault" / "direct").rglob("*.md"))) == 3


def test_a_note_approved_while_it_is_being_replaced_stays(home, server, monkeypatch):
    first = call(server, "helper", "remember", title="Iron", text="Iron is soft.")["note_id"]
    path, store = home / "vault" / f"{first}.md", FirmBrainService.apply_writeback

    def approve_meanwhile(*args):
        path.write_text(path.read_text().replace('"draft"', '"approved"'))
        return store(*args)

    monkeypatch.setattr(FirmBrainService, "apply_writeback", approve_meanwhile)
    answer = call(server, "helper", "remember", title="Iron", text="Iron is hard.", replaces=first)
    assert "changed at the same time" in answer
    assert found(server, "helper", "iron")[first]["verified"] is True


def test_what_is_stored_as_new_can_be_found(home, server):
    first = call(server, "helper", "remember", title="Lead", text="Lead is light.")["note_id"]
    call(server, "helper", "remember", title="Lead", text="Lead is heavy.", replaces=first)
    (home / "vault" / f"{first}.md").unlink()
    again = call(server, "helper", "remember", title="Lead", text="Lead is light.")
    assert again["stored"] == "new" and again["note_id"] in found(server, "helper", "lead")
    path = home / "vault" / f"{again['note_id']}.md"
    path.write_text(path.read_text().replace('"draft"', '"withdrawn"'))
    assert "withdrawn or ended" in call(server, "helper", "remember", title="Lead", text="Lead is light.")
    path.write_text(path.read_text().replace('"withdrawn"', '"in_review"'))
    assert call(server, "helper", "remember", title="Lead", text="Lead is light.")["stored"] == "already"
    path.write_text(path.read_text().replace("written_by:", "recorded_until: 2020-01-01\nwritten_by:"))
    assert "withdrawn or ended" in call(server, "helper", "remember", title="Lead", text="Lead is light.")
    long = call(server, "helper", "remember", title="\U00020000" * 60, text="Rare.")
    assert long["stored"] == "new"


def test_answers_stay_small(home, server):
    call(server, "helper", "remember", title="Links", text="[[guide]] " * 6000)
    pack = lambda: call(server, "helper", "get_context_pack", purpose="copper", entity="guide", direction="in", limit=1)
    assert len(pack()["graph_paths"]) == 1
    call(server, "helper", "remember", title="Sections", text="".join(f"# s{i}\n[[guide]]\n" for i in range(500)))
    assert len(pack()["graph_paths"]) == 4  # One note cannot push the others out.
    for i in range(110):
        (home / "vault" / f"z{i}.md").write_text((home / "vault" / "guide.md").read_text() + "[[guide]]\n")
    assert len(pack()["graph_paths"]) == 100 == pack()["graph_paths_limit"]
    lines = call(server, "helper", "get_passage", ref="*", mode="grep", query=".")
    assert len(lines["matches"]) == 100 and lines["more"] is True
    assert call(server, "helper", "get_context_pack", purpose="copper", limit=101) == "Invalid limit"


def test_signals_follow_the_kind_of_vault_and_hide_other_notes(home, server):
    who = CallerContext("bank", "x", ["research"], ["team"], "restricted")
    send = lambda gate, note_id: FirmBrainService(index, gate=gate).emit_signal(who, "seen", {"note_id": note_id}, "research", ["team"], "internal")
    index = SqliteIndex(home / "k.sqlite3")
    index.sync_vault(home / "vault")
    with pytest.raises(AccessDeniedError):
        send(lambda **_: GateDecision("ALLOW"), "secret")
    send(OpenGate(), "secret"), send(OpenGate(), "missing")
    set_open(home / "vault", False)
    with pytest.raises(AccessDeniedError):
        send(OpenGate(), "secret")
    set_open(home / "vault", True)
    index.close()
    payloads = [s["payload"] for s in call(server, "reader", "list_signals_since")["signals"] if s.get("payload", {}).get("note_id") in ("secret", "missing")]
    assert len(payloads) == 2 and all(p["verified"] is False and "written_by" not in p for p in payloads)


def test_slow_clients_do_not_block_others(server, monkeypatch):
    monkeypatch.setattr(kognos.server, "MAX_CONNECTIONS", 8)
    monkeypatch.setattr(kognos.server, "REQUEST_SECONDS", 1)
    with http_server(server, 0, TOKENS) as http_:
        threading.Thread(target=http_.serve_forever, daemon=True).start()
        slow = [socket.create_connection(("127.0.0.1", http_.server_port)) for _ in range(40)]
        for link in slow:
            try:
                link.sendall(b"P")
            except OSError:
                pass  # It already gave way.
        for keep in range(2):
            link = http.client.HTTPConnection("127.0.0.1", http_.server_port, timeout=5)
            for _ in range(3):  # One connection serves several requests.
                link.request("POST", "/mcp", b'{"jsonrpc":"2.0","id":1,"method":"ping"}', {"Authorization": "Bearer " + TOKENS["HELPER_TOKEN"]})
                assert link.getresponse().read()
            link.close()
        assert len(http_.waiting) <= 8
        drip = socket.create_connection(("127.0.0.1", http_.server_port))
        start = time.monotonic()
        try:
            while time.monotonic() - start < 5:
                drip.sendall(b"x")
                time.sleep(0.1)
        except OSError:
            pass
        assert time.monotonic() - start < 4  # Bytes that keep coming do not extend the time for one request.
        for link in slow + [drip]:
            link.close()
        http_.shutdown()


def test_a_large_answer_is_refused_alone_or_in_a_batch(home, server):
    for i in range(12):
        call(server, "helper", "remember", title=f"Big {i}", text="copper " + "\u00e9" * 30000)
    agent = server.config.agents["helper"]
    ask = lambda i, limit: {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": "get_context_pack", "arguments": {"purpose": "copper", "limit": limit}}}
    assert "too large" in call(server, "helper", "get_context_pack", purpose="copper", limit=100)
    answers = server.handle(agent, [ask(i, 2) for i in range(8)])
    assert not answers[0]["result"]["isError"] and answers[-1]["result"]["isError"]
    assert len(json.dumps(answers)) < 5 * kognos.server.MAX_ANSWER


def test_every_read_keeps_its_view(home, server):
    index, caller = server._open_index(), server.config.agents["helper"].caller
    arguments = {"purpose": "copper", "depth": 2, "entity": "guide", "key": "guide", "question_class": "copper", "ref": "guide", "cursor": 0}
    reads = [tool for tool in kognos.server.TOOLS if tool["name"] != "remember"]
    assert len(reads) > 5
    for tool in reads:
        index.conn.execute("BEGIN")
        schema = tool["inputSchema"]
        try:
            dispatch_mcp_tool(FirmBrainService(index, gate=OpenGate()), caller, tool["name"], {key: arguments[key] for key in schema["properties"] if key in arguments})
        except kognos.server.KognosError as exc:
            print(tool["name"], exc)
        assert index.conn.in_transaction, tool["name"]
        index.conn.rollback()
    index.close()


def test_a_playbook_cannot_go_to_review_after_the_vault_is_opened(home):
    set_open(home / "vault", False)
    index = SqliteIndex(home / "p.sqlite3")
    index.sync_vault(home / "vault")
    writer = CallerContext("writer", "x", ("research",), ("team",), "internal", allow_drafts=True)
    service = FirmBrainService(index, gate=lambda **_: GateDecision("ALLOW", "d", "e"))
    service.create_playbook_draft(writer, "guide", "Guide", "Steps.", "1", "research", ["team"])
    set_open(home / "vault", True)
    with pytest.raises(AccessDeniedError):
        service.submit_playbook_for_review(writer, "guide", "1")
    index.close()
