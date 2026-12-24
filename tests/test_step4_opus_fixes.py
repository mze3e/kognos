import pytest

from kognos.models import NoteFrontMatter
from kognos.ontology import ValidationReport
from kognos.review import ReviewQueue
from kognos.service import MCP_TOOLS
from kognos.vault import parse_sections


def test_context_pack_schema_exposes_graph_options():
    schema = next(t['inputSchema'] for t in MCP_TOOLS if t['name'] == 'get_context_pack')
    assert schema['additionalProperties'] is False
    assert schema['properties']['depth']['maximum'] == 5
    assert set(schema['properties']['direction']['enum']) == {'in', 'out', 'both'}
    assert 'link_types' in schema['properties']


def test_preamble_anchor_is_reserved():
    sections = parse_sections('public\n# __preamble__\nsecret', NoteFrontMatter())
    assert sections[0].anchor == '__preamble__'
    assert sections[1].anchor != sections[0].anchor


def test_review_requires_submitter_and_deduplicates_full_candidate(tmp_path):
    queue = ReviewQueue(str(tmp_path / 'review.db'))
    report = ValidationReport()
    payload = {'note_id': 'a', 'content_hash': 'hash', 'pack': 'pack', 'entities': []}
    kwargs = dict(collection='docs', zones=['team'], classification='public')
    with pytest.raises(ValueError):
        queue.enqueue(payload, report, **kwargs)
    first = queue.enqueue(payload, report, submitted_by='author', **kwargs)
    assert queue.enqueue(payload, report, submitted_by='author', **kwargs) == first
    assert queue.enqueue({**payload, 'entities': [{'id': 'new'}]}, report, submitted_by='author', **kwargs) != first


def test_neighbours_fail_closed_and_preserve_parallel_edges(tmp_path):
    from kognos.index import SqliteIndex
    from kognos.models import CatalogFilter
    from kognos.vault import load_note

    def add(name, body, classification="public", status="approved", extra=""):
        path = tmp_path / (name + ".md")
        path.write_text(f"---\nclassification: {classification}\napproval_status: {status}\n{extra}---\n{body}\n")
        index.index_note(load_note(path, tmp_path))

    index = SqliteIndex()
    add("a", "[[b]] [[secret]] [[draft]]", extra="supersedes: [[b]]\n")
    add("b", "visible")
    add("secret", "hidden", classification="restricted")
    add("draft", "hidden", status="draft")
    hits = index.neighbours("a", max_hops=1)
    assert {(h.note_id, h.relation) for h in hits} == {("b", "links_to"), ("b", "supersedes")}
    citation = next(h for h in hits if h.relation == "supersedes").citations[0]
    assert citation["source_kind"] == "front_matter" and citation["section_anchor"] is None
    assert {"path", "source_ref", "approval_status", "valid_from", "valid_to", "recorded_at", "recorded_until"} <= citation.keys()
    assert {h.note_id for h in index.neighbours("a", filters=CatalogFilter(max_classification="restricted", allow_drafts=True))} == {"b", "secret", "draft"}


def test_grep_rejects_catastrophic_patterns(setup):
    from kognos.service import FirmBrainService
    _, index, caller = setup
    service = FirmBrainService(index)
    for expression in ("((a+))+$", "(a|a)+$"):
        with pytest.raises(ValueError):
            service.get_passage(caller, "*", mode="grep", query=expression)


def test_sqlite_backend_storage_methods():
    from kognos.index import SqliteIndex
    index = SqliteIndex()
    signal_id = index.record_signal("created", {"value": 3})
    assert index.list_signals()[0]["payload"] == {"value": 3}
    assert index.list_signals(after_id=signal_id) == []
    assert index.record_proposal("p", "working", {"value": 3}, "analyst")["status"] == "pending"
    assert index.stats()["backend"] == "sqlite"


def test_age_query_uses_literal_graph_and_bound_user_data():
    import json
    from kognos.adapters.postgres import PostgresAgeIndexBackend

    class Connection:
        def execute(self, sql, params=()):
            self.sql, self.params = sql, params

    conn = Connection()
    index = PostgresAgeIndexBackend(connection=conn, graph_name='graph_1')
    index._cypher('MATCH (n:Note {note_id: $id}) RETURN n', {'id': "a'$$"})
    assert "cypher('graph_1', $$MATCH" in conn.sql
    assert conn.sql.count('%s') == 1
    assert json.loads(conn.params[0]) == {'id': "a'$$"}
    with pytest.raises(ValueError):
        PostgresAgeIndexBackend(connection=conn, graph_name='a' * 64)


def test_postgres_rebuild_rolls_back_after_index_failure(tmp_path):
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    from kognos.vault import load_note
    from test_step4 import FakePostgresConnection

    connection = FakePostgresConnection()
    index = PostgresAgeIndexBackend(connection=connection)
    index.ensure_schema()
    path = tmp_path / 'original.md'
    path.write_text('---\nclassification: public\napproval_status: approved\n---\noriginal\n')
    index.index_note(load_note(path, tmp_path))
    path.write_text('---\nclassification: public\napproval_status: approved\n---\nchanged\n')
    original = index._index_note

    def fail_after_write(note, *args, **kwargs):
        original(note, *args, **kwargs)
        raise RuntimeError('injected failure')

    index._index_note = fail_after_write
    with pytest.raises(RuntimeError, match='injected failure'):
        index.rebuild_from_vault(tmp_path)
    assert index.filter_catalog()[0]['body'].strip() == 'original'


def test_postgres_service_all_tools_and_storage(setup):
    import json
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    from kognos.service import FirmBrainService
    from kognos.vault import load_note, vault_paths
    from test_step4 import FakePostgresConnection

    vault, _, caller = setup
    (vault / 'signal.md').write_text('---\nontology_class: Signal\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-01\n---\nhello\n')
    (vault / 'play.md').write_text('---\nplaybook_key: sample\npublished_at: 2020-01-01\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\n---\nhello\n')
    index = PostgresAgeIndexBackend(connection=FakePostgresConnection())
    index.ensure_schema()
    for path in vault_paths(vault): index.index_note(load_note(path, vault))
    service = FirmBrainService(index, gate=lambda **kwargs: {'outcome': 'ALLOW', 'decision_id': 'd', 'evidence_id': 'e'})
    responses = [service.whoami(caller), service.get_truth_map(caller),
                 service.get_context_pack(caller, 'what about hello'), service.get_playbook(caller, 'sample'),
                 service.resolve_source(caller, 'Policy'), service.get_passage(caller, 'a'),
                 service.list_signals_since(caller), service.propose(caller, 'working', {'text': 'hello', 'run_id': 'run-1', 'expires_at': '2099-01-01'}),
                 service.health(caller)]
    assert responses[2]['passages'] and responses[6]['signals']
    for response in responses: json.dumps(response)
    signal_id = index.record_signal('created', {'value': 1})
    assert index.list_signals()[0]['payload'] == {'value': 1}
    assert index.list_signals(after_id=signal_id) == []


def test_postgres_graph_isolation_and_preserved_links(tmp_path):
    from kognos.models import CatalogFilter
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    from test_step4 import FakePostgresConnection, _graph_note

    conn = FakePostgresConnection()
    first = PostgresAgeIndexBackend(connection=conn, graph_name='first')
    second = PostgresAgeIndexBackend(connection=conn, graph_name='second')
    first.ensure_schema()
    second.ensure_schema()
    first.index_note(_graph_note(tmp_path, 'a', 'related:: [[b]] hello'))
    first.index_note(_graph_note(tmp_path, 'b'))
    assert second.get_note('a') is None and second.stats()['note_count'] == 0
    second.index_note(_graph_note(tmp_path, 'a', 'other'))
    assert 'hello' in first.get_note('a')['body'] and 'other' in second.get_note('a')['body']
    assert first.search_text('what about hello')
    assert [h.note_id for h in first.neighbours('a', link_types='related', filters=CatalogFilter(max_classification='internal'))] == ['b']
    assert first.remove_note('b')
    first.index_note(_graph_note(tmp_path, 'b'))
    assert [h.note_id for h in first.neighbours('a', link_types='related', filters=CatalogFilter(max_classification='internal'))] == ['b']
    assert any('n.title = null' in sql and 'DETACH DELETE' not in sql for sql, _ in conn.calls)


def test_postgres_sync_rolls_back(tmp_path):
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    from test_step4 import FakePostgresConnection

    index = PostgresAgeIndexBackend(connection=FakePostgresConnection())
    index.ensure_schema()
    path = tmp_path / 'a.md'
    path.write_text('---\nclassification: public\napproval_status: approved\n---\nhello')
    assert index.sync_vault(tmp_path)['added'] == 1
    assert index.sync_vault(tmp_path)['unchanged'] == 1
    path.write_text('---\nclassification: public\napproval_status: approved\n---\nchanged')
    original = index._index_note
    def fail(note):
        original(note)
        raise RuntimeError('failed')
    index._index_note = fail
    with pytest.raises(RuntimeError): index.sync_vault(tmp_path)
    assert index.get_note('a')['body'] == 'hello'


def test_neo4j_service_all_tools_and_nulls(setup):
    import json
    from kognos.adapters.neo4j import Neo4jIndexBackend
    from kognos.service import FirmBrainService
    from kognos.vault import load_note, vault_paths
    from test_step4 import FakeNeo4jDriver

    vault, _, caller = setup
    (vault / 'signal.md').write_text('---\nontology_class: Signal\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-01\n---\nhello\n')
    (vault / 'play.md').write_text('---\nplaybook_key: sample\npublished_at: 2020-01-01\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\n---\nhello\n')
    index = Neo4jIndexBackend(driver=FakeNeo4jDriver())
    index.ensure_schema()
    for path in vault_paths(vault): index.index_note(load_note(path, vault))
    assert index.get_note('play')['valid_to'] is None
    service = FirmBrainService(index, gate=lambda **kwargs: {'outcome': 'ALLOW', 'decision_id': 'd', 'evidence_id': 'e'})
    responses = [service.whoami(caller), service.get_truth_map(caller), service.get_context_pack(caller, 'what about hello'), service.get_playbook(caller, 'sample'), service.resolve_source(caller, 'Policy'), service.get_passage(caller, 'a'), service.list_signals_since(caller), service.propose(caller, 'working', {'text': 'hello', 'run_id': 'run-1', 'expires_at': '2099-01-01'}), service.health(caller)]
    assert responses[2]['passages'] and responses[6]['signals']
    for response in responses: json.dumps(response)
    ident = index.record_signal('created', {'value': 1})
    assert index.list_signals()[0]['payload'] == {'value': 1}
    assert index.list_signals(after_id=ident) == []
    assert sum('CREATE CONSTRAINT' in q for q, _ in index.driver.calls) >= 2


def test_neo4j_namespace_rollback_links_and_search(tmp_path):
    from kognos.adapters.neo4j import Neo4jIndexBackend
    from kognos.models import CatalogFilter
    from test_step4 import FakeNeo4jDriver, _graph_note
    driver = FakeNeo4jDriver()
    first = Neo4jIndexBackend(driver=driver, index_id='first')
    second = Neo4jIndexBackend(driver=driver, index_id='second')
    first.index_note(_graph_note(tmp_path, 'a', 'related:: [[b]] hello hello'))
    first.index_note(_graph_note(tmp_path, 'b', 'hello'))
    second.index_note(_graph_note(tmp_path, 'a', 'other'))
    scope = CatalogFilter(max_classification='internal')
    hits = first.search_text('what about hello', filters=scope)
    assert hits[0].score > hits[-1].score
    assert first.remove_note('b')
    first.index_note(_graph_note(tmp_path, 'b', 'hello'))
    assert [h.note_id for h in first.neighbours('a', filters=scope, link_types='related')] == ['b']
    original = first.index_note
    def fail(note):
        original(note)
        raise RuntimeError('injected')
    first.index_note = fail
    with pytest.raises(RuntimeError): first.rebuild_from_vault(tmp_path)
    assert 'hello hello' in first.get_note('a')['body']
    assert 'other' in second.get_note('a')['body']
    assert all(':Note' not in q and ':Section' not in q for q, _ in driver.calls)


def test_verified_extraction_requires_independent_verifier_and_section_scope(tmp_path):
    from kognos.vault import load_note
    from kognos.entities import EntityRegistry
    from kognos.ingestion import IngestionPipeline
    registry = EntityRegistry(str(tmp_path / 'review.db'))
    queue = ReviewQueue(str(tmp_path / 'review.db'))
    pipeline = IngestionPipeline('kognita-pwm-ontology', registry, queue)
    path = tmp_path / 'scope.md'
    path.write_text('---\nclassification: internal\ncollection: docs\nzones: [team]\napproval_status: approved\nsections:\n  - anchor: secret\n    classification: restricted\n---\n# Public\ntext\n# Secret\nprivate\n')
    note = load_note(path, tmp_path)
    entity = {'id': 'a', 'ontology_class': 'Advisor', 'classification': 'internal', 'properties': {'name': 'Alex'}}
    with pytest.raises(ValueError):
        pipeline.ingest(note, 'deep', extraction={'entities': [entity]}, verified=True, verifier='author', source_ref='evidence', submitted_by='author')
    unknown = pipeline.ingest(note, 'deep', extraction={'entities': [{**entity, 'anchor': 'missing'}]}, submitted_by='author')
    assert not unknown.report.conforms
    assert any('anchor' in str(issue).lower() for issue in unknown.report.violations)
    unanchored = pipeline.ingest(note, 'deep', extraction={'entities': [entity]}, submitted_by='author')
    assert not unanchored.report.conforms
    assert any('classification' in str(issue).lower() for issue in unanchored.report.violations)


def test_clearing_all_vectors_removes_model_signature(setup):
    vault, index, _ = setup
    from kognos.vault import load_note
    from kognos.embeddings import HashEmbeddingProvider
    index.embedding_provider = HashEmbeddingProvider(2)
    index.index_note(load_note(vault / 'a.md', vault), [1, 0])
    assert index.conn.execute("SELECT value FROM metadata WHERE key='embedding_model'").fetchone()
    index.remove_note('a')
    assert not index.conn.execute("SELECT value FROM metadata WHERE key='embedding_model'").fetchone()


def test_grep_rejects_grouping_that_backtracks_without_quantifiers(setup):
    from kognos.service import FirmBrainService
    _, index, caller = setup
    service = FirmBrainService(index)
    for expression in ["(.|)" * 22 + "#", "(foo|bar)", "(?=a)", r"\("]:
        with pytest.raises(ValueError, match="Unsafe grep expression"):
            service.get_passage(caller, "*", mode="grep", query=expression)
    # Alternation and character classes without groups stay available.
    assert service.get_passage(caller, "*", mode="grep", query="[Pp]olicy|password")["matches"]


def test_context_pack_bounds_search_text(setup):
    from kognos.service import FirmBrainService
    _, index, caller = setup
    service = FirmBrainService(index)
    once = service.get_context_pack(caller, "policy")
    repeated = service.get_context_pack(caller, "policy POLICY " * 200)
    assert [p["anchor"] for p in repeated["passages"]] == [p["anchor"] for p in once["passages"]]
    statements = []
    index.conn.set_trace_callback(statements.append)
    service.get_context_pack(caller, "policy POLICY " * 200)
    index.conn.set_trace_callback(None)
    match = [s for s in statements if "MATCH" in s]
    assert match and all(s.lower().count('"policy"') == 1 for s in match)
    for arguments in ({"purpose": "x" * 4097}, {"purpose": "x", "query": "x" * 4097}, {"purpose": "x", "entity": ["x"]}, {"purpose": 5}):
        with pytest.raises(ValueError):
            service.get_context_pack(caller, **arguments)


def test_grep_rejects_non_string_query(setup):
    from kognos.service import FirmBrainService
    _, index, caller = setup
    service = FirmBrainService(index)
    for query in (["(a)"], {"a": 1}, 5, True):
        with pytest.raises(ValueError):
            service.get_passage(caller, "*", mode="grep", query=query)


def test_vault_parsing_stays_linear_on_hostile_text():
    import time
    from kognos.models import NoteFrontMatter
    from kognos.vault import extract_links, parse_front_matter, parse_sections
    started = time.monotonic()
    assert parse_sections("# a" + " " * 100_000 + "b", NoteFrontMatter())[0].heading.endswith("b")
    for body in ("a" * 200_000, "[[" * 100_000, "[[a|" * 50_000, "[[a" * 50_000 + "]", "a::" + " " * 100_000 + "[[x]]"):
        extract_links(body, "n")
    parse_front_matter("---\ntags: [" + "a," * 100_000 + "a]\n---\n")
    assert time.monotonic() - started < 10


def test_search_terms_are_capped_after_tokenizer_folding():
    from kognos.index import MAX_SEARCH_TERMS, search_terms
    accented = " ".join(a + b + c for a in "tťţṫ" for b in "hĥḧḣȟ" for c in "eéèêëēėęě")
    assert len(search_terms(accented)) == MAX_SEARCH_TERMS
    assert search_terms("Straße strasse STRASSE") == ["Straße", "strasse"]


def test_front_matter_nesting_is_bounded():
    from kognos.vault import parse_front_matter
    assert parse_front_matter("---\ntags: [ [ [a] ], b]\n---\n")[0]["tags"] == [[["a"]], "b"]
    with pytest.raises(ValueError, match="nested too deeply"):
        parse_front_matter("---\ntags: " + "[ " * 1000 + "a" + " ]" * 1000 + "\n---\n")
    with pytest.raises(ValueError, match="too complex"):
        parse_front_matter('---\ntitle: "a"+' + "-" * 100_000 + '"b"\n---\n')


def test_repeated_headings_and_protected_spans_stay_linear():
    import time
    from kognos.ingestion import _inline_spans
    from kognos.models import NoteFrontMatter
    from kognos.vault import parse_sections
    started = time.monotonic()
    sections = parse_sections("# a-2\n" + "# a\n" * 20_000, NoteFrontMatter())
    assert [s.anchor for s in sections[:4]] == ["a-2", "a", "a-3", "a-4"]
    assert len({s.anchor for s in sections}) == 20_001
    for text in ("[[" * 100_000, "`" * 200_000 + "a", "` `` " * 40_000):
        _inline_spans(text)
    assert time.monotonic() - started < 10


def test_unparseable_stored_note_is_hidden_and_reported(tmp_path, monkeypatch):
    from kognos import vault
    from kognos.index import SqliteIndex
    from kognos.models import CatalogFilter
    root = tmp_path / "vault"
    root.mkdir()
    front = "---\nclassification: public\ncollection: docs\nzones: [a]\napproval_status: approved\n"
    (root / "good.md").write_text(front + "---\nfine\n")
    (root / "deep.md").write_text(front + "tags: [ [ [ [ [ x ] ] ] ] ]\n---\nold\n")
    index = SqliteIndex(tmp_path / "db")
    try:
        # Index as an earlier version did: no nesting limit and parser version 6.
        with monkeypatch.context() as earlier:
            earlier.setattr(vault, "MAX_LIST_DEPTH", 100)
            index.sync_vault(root)
        index.conn.execute("UPDATE metadata SET value='6' WHERE key='parser_version'")
        index.conn.commit()
        visible = lambda: [r["note_id"] for r in index.filter_catalog(CatalogFilter(max_classification="public"))]
        assert visible() == ["good"]
        assert [f["path"] for f in index.sync_vault(root)["failed"]] == ["deep.md"]
        assert visible() == ["good"]
    finally:
        index.close()


def test_search_terms_keep_non_ascii_spellings_apart():
    from kognos.index import search_terms
    assert search_terms("\u1ca0 \u10d0 Policy POLICY") == ["\u1ca0", "\u10d0", "Policy"]


def test_failed_reparse_keeps_unchanged_notes_and_retries(tmp_path):
    from kognos.embeddings import HashEmbeddingProvider
    from kognos.index import PARSER_VERSION, SqliteIndex

    class Flaky(HashEmbeddingProvider):
        down = False

        def embed_texts(self, texts):
            if self.down:
                raise RuntimeError("provider unavailable")
            return super().embed_texts(texts)

    root = tmp_path / "vault"
    root.mkdir()
    (root / "a.md").write_text("---\nclassification: public\napproval_status: approved\n---\nbody\n")
    provider = Flaky(4)
    index = SqliteIndex(tmp_path / "db", embedding_provider=provider)
    try:
        index.sync_vault(root)
        index.conn.execute("UPDATE metadata SET value='6' WHERE key='parser_version'")
        index.conn.commit()
        version = lambda: index.conn.execute("SELECT value FROM metadata WHERE key='parser_version'").fetchone()[0]
        count = lambda table: index.conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        provider.down = True
        assert [f["path"] for f in index.sync_vault(root)["failed"]] == ["a.md"]
        assert (count("notes"), count("vectors"), version()) == (1, 1, "6")
        provider.down = False
        assert index.sync_vault(root)["updated"] == 1
        assert (count("notes"), count("vectors"), version()) == (1, 1, PARSER_VERSION)
    finally:
        index.close()
