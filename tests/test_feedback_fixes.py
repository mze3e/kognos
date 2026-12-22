import pytest

from kognos.models import CallerContext
from kognos.vault import load_note
from kognos.review import ReviewQueue
from kognos.ontology import ValidationReport, load_ontology_pack


def test_sections_inherit_fence_and_unique_anchors(tmp_path):
    p = tmp_path / 'a.md'
    p.write_text('---\nclassification: internal\nsections:\n  - anchor: secret\n    classification: restricted\n---\n## Secret\n```\n# fake\n```\n### Detail\nprivate\n## A\n## A\n## A-2\n')
    note = load_note(p, tmp_path)
    assert [s.anchor for s in note.sections] == ['secret', 'detail', 'a', 'a-2', 'a-2-2']
    assert note.sections[1].classification == 'restricted'


def test_bad_classification_and_status_fail_closed(tmp_path):
    p = tmp_path / 'a.md'
    for fm in ('Classification: restricted', 'classification: internal\napproval_status: Draft', 'classification: internal\nclasification: restricted'):
        p.write_text('---\n' + fm + '\n---\nbody')
        with pytest.raises(ValueError):
            load_note(p, tmp_path)


def test_review_requires_entitlement_and_independent_identity(tmp_path):
    queue = ReviewQueue(str(tmp_path / 'db'))
    item = queue.enqueue({}, ValidationReport(), collection='docs', zones=['team'], classification='internal', submitted_by='alice')
    assert not queue.list_items(CallerContext('alice', 'review', ['docs'], ['team'], 'internal'))
    caller = CallerContext('alice', 'review', ['docs'], ['team'], 'internal', allow_drafts=True)
    with pytest.raises(ValueError):
        queue.decide(item, caller, 'reject', 'reason')
    queue.close()


def test_builtin_precedes_local_folder(tmp_path, monkeypatch):
    (tmp_path / 'kognita-pwm-ontology').mkdir()
    (tmp_path / 'kognita-pwm-ontology' / 'ontology.json').write_text('{}')
    monkeypatch.chdir(tmp_path)
    assert load_ontology_pack('kognita-pwm-ontology').name == 'kognita-pwm-ontology'


def test_registry_scope_audit_and_restore_merged_identity(tmp_path):
    from kognos.entities import EntityRegistry
    registry = EntityRegistry(str(tmp_path / 'db'))
    scope = dict(actor='alice', reason='register', collection='docs', zones=['team'], classification='internal')
    a = registry.create('Alex', 'Person', **scope)
    b = registry.create('Blair', 'Person', **scope)
    registry.create('Alex', 'Person', actor='bob', reason='register', collection='secret', zones=['other'], classification='restricted')
    assert registry.resolve('Alex', collection='docs', zones=['team'], max_classification='internal').candidates == (a,)
    registry.merge(a, b, actor='alice', reason='duplicate')
    registry.split(a, 'Blair', ['Blair'], new_id=b, actor='alice', reason='restore')
    assert registry.canonical_id(b) == b
    assert registry.history(b)[-1]['details']['reason'] == 'restore'
    with pytest.raises(ValueError):
        registry.add_alias(a, 'Al', actor='', reason='test')
    registry.close()


def test_review_payload_deduplicates_and_detects_staleness(tmp_path):
    from kognos.entities import EntityRegistry
    from kognos.ingestion import IngestionPipeline
    p = tmp_path / 'a.md'
    p.write_text('---\nclassification: internal\ncollection: docs\nzones: [team]\napproval_status: approved\n---\n# Intro\nText')
    note = load_note(p, tmp_path)
    registry = EntityRegistry(str(tmp_path / 'db'))
    queue = ReviewQueue(str(tmp_path / 'db'))
    pipeline = IngestionPipeline('kognita-pwm-ontology', registry, queue)
    extraction = {'entities': [{'id': 'a', 'ontology_class': 'Advisor', 'classification': 'internal', 'properties': {'name': 'Alex'}}]}
    first = pipeline.ingest(note, 'deep', extraction=extraction, submitted_by='alice')
    second = pipeline.ingest(note, 'deep', extraction=extraction, submitted_by='alice')
    assert first.review_id == second.review_id
    caller = CallerContext('bob', 'review', ['docs'], ['team'], 'internal', allow_drafts=True)
    item = queue.get(first.review_id, caller)
    assert item['payload']['section_anchors'] == ['intro']
    assert item['payload']['content_hash'] == note.content_hash
    p.write_text(p.read_text() + ' changed')
    with pytest.raises(ValueError, match='stale'):
        queue.decide(first.review_id, caller, 'approve', 'reviewed')
    assert queue.get(first.review_id, caller)['status'] == 'stale'
    registry.close()
    queue.close()


def test_remote_extractor_requires_opt_in_and_approved_note(tmp_path):
    from kognos.entities import EntityRegistry
    from kognos.ingestion import IngestionPipeline
    p = tmp_path / 'a.md'
    p.write_text('---\nclassification: internal\ncollection: docs\nzones: [team]\napproval_status: approved\n---\n# Intro\nText')
    note = load_note(p, tmp_path)
    registry, queue = EntityRegistry(str(tmp_path / 'db')), ReviewQueue(str(tmp_path / 'db'))
    calls = []
    def extractor(note):
        calls.append(note.note_id)
        return {'entities': []}
    with pytest.raises(ValueError):
        IngestionPipeline('kognita-pwm-ontology', registry, queue, extractor).ingest(note, 'deep')
    assert not calls
    IngestionPipeline('kognita-pwm-ontology', registry, queue, extractor, remote_max_classification='internal').ingest(note, 'deep', submitted_by='analyst')
    assert calls == ['a']
    registry.close()
    queue.close()


def _note(tmp_path, body='# Intro\nText', extra=''):
    p = tmp_path / 'note.md'
    p.write_text('---\nclassification: internal\ncollection: docs\nzones: [team]\napproval_status: approved\n' + extra + '---\n' + body)
    return load_note(p, tmp_path)


@pytest.fixture
def pipeline(tmp_path):
    from kognos.entities import EntityRegistry
    from kognos.ingestion import IngestionPipeline
    registry = EntityRegistry(str(tmp_path / 'db'))
    queue = ReviewQueue(str(tmp_path / 'db'))
    yield IngestionPipeline('kognita-pwm-ontology', registry, queue)
    registry.close()
    queue.close()


def test_f01_section_overrides_are_checked(tmp_path):
    from kognos.index import PARSER_VERSION
    assert int(PARSER_VERSION) >= 3
    for entries in ('  - anchor: missing\n    classification: restricted\n', '  - anchor: intro\n    classification: restricted\n  - anchor: intro\n    classification: internal\n'):
        with pytest.raises(ValueError):
            _note(tmp_path, extra='sections:\n' + entries)


def test_f02_remote_query_is_not_sent_by_default(tmp_path):
    from kognos.index import SqliteIndex
    from kognos.service import FirmBrainService
    class Remote:
        is_local = False
        model_name = 'remote'
        dimensions = 2
        def embed_query(self, text):
            raise AssertionError('query leaked')
    index = SqliteIndex(embedding_provider=Remote())
    FirmBrainService(index).get_context_pack(CallerContext('a', 'test', ['docs'], ['team'], 'internal'), 'private query')
    index.close()


def test_f03_model_signature_cannot_be_overwritten(tmp_path):
    from kognos.index import SqliteIndex
    from kognos.embeddings import HashEmbeddingProvider
    index = SqliteIndex(embedding_provider=HashEmbeddingProvider(4))
    index.index_note(_note(tmp_path))
    index.embedding_provider = HashEmbeddingProvider(8)
    other = tmp_path / 'other.md'
    other.write_text((tmp_path / 'note.md').read_text())
    with pytest.raises(ValueError):
        index.index_note(load_note(other, tmp_path))
    index.close()


def test_f04_health_hides_failed_file_details(tmp_path):
    from kognos.index import SqliteIndex
    from kognos.service import FirmBrainService
    (tmp_path / 'secret-name.md').write_text('---\nclassification: secret-value\n---\ntext')
    index = SqliteIndex()
    assert index.sync_vault(tmp_path)['failed']
    health = str(FirmBrainService(index).health())
    assert 'secret-name' not in health and 'secret-value' not in health
    index.close()


def test_f05_graph_reads_release_write_lock(tmp_path):
    from kognos.index import SqliteIndex
    index = SqliteIndex(tmp_path / 'db')
    index.index_note(_note(tmp_path))
    index.neighbours('note')
    queue = ReviewQueue(str(tmp_path / 'db'))
    queue.enqueue({}, ValidationReport(), collection='docs', zones=['team'], classification='internal', submitted_by='a')
    queue.close()
    index.close()


def test_f06_future_signals_and_unsafe_regex(tmp_path):
    import time
    from kognos.index import SqliteIndex
    from kognos.service import FirmBrainService
    index = SqliteIndex()
    index.index_note(_note(tmp_path, body='# Intro\n' + 'a' * 5000 + '!', extra='recorded_at: 2090-01-01\nvalid_to: 2020-01-01\n'))
    service = FirmBrainService(index)
    caller = CallerContext('a', 'test', ['docs'], ['team'], 'internal')
    assert service.list_signals_since(caller)['signals'] == []
    index.index_note(_note(tmp_path, body='# Intro\n' + 'a' * 5000 + '!'))
    start = time.monotonic()
    with pytest.raises(ValueError):
        service.get_passage(caller, 'note', mode='grep', query='(a+)+$')
    assert time.monotonic() - start < .5
    index.close()


def test_f07_draft_review_visibility(tmp_path):
    q = ReviewQueue(str(tmp_path / 'db'))
    q.enqueue({}, ValidationReport(), collection='docs', zones=['team'], classification='internal', submitted_by='a')
    assert not q.list_items(CallerContext('b', 'review', ['docs'], ['team'], 'internal'))
    q.close()


def test_f08_separation_of_duties(tmp_path):
    q = ReviewQueue(str(tmp_path / 'db'))
    item = q.enqueue({}, ValidationReport(), collection='docs', zones=['team'], classification='internal', submitted_by='a')
    with pytest.raises(ValueError):
        q.decide(item, CallerContext('a', 'review', ['docs'], ['team'], 'internal', allow_drafts=True), 'approve', 'ok')
    q.close()


def test_f09_verification_requires_evidence_and_audit(tmp_path, pipeline):
    note = _note(tmp_path)
    extraction = {'entities': [{'id': 'a', 'ontology_class': 'Advisor', 'classification': 'internal', 'properties': {'name': 'Alex'}}]}
    with pytest.raises(ValueError):
        pipeline.ingest(note, 'deep', extraction=extraction, verified=True)
    pipeline.ingest(note, 'deep', extraction=extraction, verified=True, verifier='bob', source_ref='evidence', submitted_by='analyst')
    assert tuple(pipeline.review_queue.conn.execute('select verifier, source_ref from verification_audit').fetchone()) == ('bob', 'evidence')
    with pytest.raises(ValueError):
        pipeline.ingest(_note(tmp_path, extra='valid_to: 2000-01-01\n'), 'deep', extraction=extraction, verified=True, verifier='bob', source_ref='evidence', submitted_by='analyst')


def test_f10_resolution_is_normalized(tmp_path, pipeline):
    scope = dict(actor='a', reason='test', collection='docs', zones=['team'], classification='internal')
    pipeline.registry.create('Alex', 'Advisor', **scope)
    pipeline.registry.create('Alex', 'Advisor', **scope)
    e = {'id': 'a', 'ontology_class': 'Advisor', 'classification': 'internal', 'properties': {'name': ['Alex']}, 'resolution': {'status': 'matched'}}
    result = pipeline.ingest(_note(tmp_path), 'deep', extraction={'entities': [e]}, submitted_by='analyst')
    assert result.entities[0]['properties']['name'] == 'Alex'
    assert result.entities[0]['resolution']['status'] == 'ambiguous'
    assert not result.report.conforms


def test_f11_registry_scope_and_audit(tmp_path):
    test_registry_scope_audit_and_restore_merged_identity(tmp_path)


def test_f12_merge_cycle_is_rejected(tmp_path, pipeline):
    scope = dict(actor='a', reason='test', collection='docs', zones=['team'], classification='internal')
    a = pipeline.registry.create('A', 'Advisor', **scope)
    b = pipeline.registry.create('B', 'Advisor', **scope)
    pipeline.registry.merge(a, b, actor='a', reason='test')
    with pytest.raises(ValueError):
        pipeline.registry.merge(b, a, actor='a', reason='test')
    assert pipeline.registry.canonical_id(b) == a


def test_f13_builtin_registration_cannot_be_replaced(tmp_path, monkeypatch):
    from kognos.ontology import register_ontology_pack
    test_builtin_precedes_local_folder(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        register_ontology_pack(load_ontology_pack())


def test_f14_remote_extractor_gate(tmp_path):
    test_remote_extractor_requires_opt_in_and_approved_note(tmp_path)


def test_f15_empty_and_review_provenance(tmp_path, pipeline):
    note = _note(tmp_path, extra='content_hash: forged\nsource_ref: evidence\n')
    result = pipeline.ingest(note, 'deep', extraction={}, submitted_by='a')
    assert not result.report.conforms
    item = pipeline.review_queue.get(result.review_id, CallerContext('b', 'review', ['docs'], ['team'], 'internal', allow_drafts=True))
    assert item['payload']['content_hash'] == note.content_hash != 'forged'
    assert item['payload']['source_ref'] == 'evidence'
    assert item['payload']['pack']['name'] == 'kognita-pwm-ontology'
    assert item['payload']['section_anchors'] == ['intro']


def test_f16_malformed_candidates_report_violations(tmp_path, pipeline):
    note = _note(tmp_path, extra='ontology_class: Procedure\nzones: team\n')
    result = pipeline.ingest(note, 'deep', extraction={'entities': [{'id': 'a', 'ontology_class': ['Advisor'], 'classification': 'internal'}], 'relations': [{'type': 'advises', 'source': [], 'target': 'a'}]}, submitted_by='analyst')
    assert not result.report.conforms
    assert note.front_matter.zones == ['team']


def test_f17_medium_links_preserve_scope_and_graph(tmp_path, pipeline):
    from kognos.index import SqliteIndex
    from kognos.models import CatalogFilter
    scope = dict(actor='a', reason='test', collection='docs', zones=['team'], classification='internal')
    pipeline.registry.create('Alex Smith', 'Advisor', provenance={'note_id': 'target'}, **scope)
    note = _note(tmp_path, body='# Intro\nAlex\nSmith `Alex Smith` [[target|Alex Smith]]\n```\nAlex Smith\n```\n~~~\nAlex Smith\n~~~\n# Secret\nAlex Smith\n', extra='sections:\n  - anchor: secret\n    classification: restricted\n')
    links = pipeline.ingest(note, 'medium').links
    assert [(x['anchor'], x['classification']) for x in links] == [('intro', 'internal'), ('secret', 'restricted')]
    assert all(x['target_note_id'] == 'target' for x in links)
    (tmp_path / 'target.md').write_text('---\nclassification: internal\ncollection: docs\nzones: [team]\napproval_status: approved\n---\n# Target\ntext')
    # Persist the suggested links in their corresponding sections as a reviewer would.
    (tmp_path / 'note.md').write_text((tmp_path / 'note.md').read_text().split('# Intro')[0] + '# Intro\n' + links[0]['wikilink'] + '\n# Secret\n' + links[1]['wikilink'])
    index = SqliteIndex()
    index.index_note(load_note(tmp_path / 'note.md', tmp_path))
    index.index_note(load_note(tmp_path / 'target.md', tmp_path))
    filters = CatalogFilter(collections=['docs'], zones=['team'], max_classification='internal')
    assert [x.note_id for x in index.neighbours('note', filters=filters)] == ['target']
    (tmp_path / 'note.md').write_text((tmp_path / 'note.md').read_text().split('# Intro')[0] + '# Intro\nplain\n# Secret\n' + links[1]['wikilink'])
    index.index_note(load_note(tmp_path / 'note.md', tmp_path))
    assert index.neighbours('note', filters=filters) == []
    assert [x.note_id for x in index.neighbours('note', filters=CatalogFilter(collections=['docs'], zones=['team'], max_classification='restricted'))] == ['target']
    index.close()


def test_f18_light_camel_case_and_large_vocabulary(tmp_path, pipeline):
    import time
    note = _note(tmp_path, body='# Intro\nclient profile ' + ' '.join('word' + str(i) for i in range(30000)))
    start = time.monotonic()
    result = pipeline.ingest(note, 'light')
    assert 'ClientProfile' in result.tags[0]['ontology_classes']
    assert time.monotonic() - start < .5


def test_f19_validation_and_cli(tmp_path, pipeline, capsys):
    import json
    from kognos.cli import main
    from kognos.ontology import validate_entity
    pack = {'name': 'kognita-test-ontology', 'entity_types': ['Person'], 'shapes': [{'shape_id': 'p', 'target_class': 'Person', 'properties': [{'path': 'tier', 'allowed_values': 'gold'}]}]}
    with pytest.raises(ValueError):
        load_ontology_pack(pack)
    assert not validate_entity({'ontology_class': 'Advisor', 'classification': 'internal', 'properties': {'name': 'A', 'unknown': 1}}, load_ontology_pack()).conforms
    note = _note(tmp_path)
    extraction = tmp_path / 'extraction.json'
    extraction.write_text(json.dumps({'entities': []}))
    assert main(['ingest', str(note.path if note.path.is_absolute() else tmp_path / note.path), '--vault', str(tmp_path), '--db', str(tmp_path / 'db'), '--mode', 'deep', '--extraction', str(extraction), '--actor', 'a']) == 1
    item = pipeline.review_queue.list_items(CallerContext('b', 'review', ['docs'], ['team'], 'internal', allow_drafts=True))[0]['id']
    assert main(['review', 'decide', '--db', str(tmp_path / 'db'), '--id', item, '--decision', 'reject', '--actor', 'b', '--reason', 'invalid', '--collection', 'docs', '--zone', 'team', '--ceiling', 'internal']) == 0
