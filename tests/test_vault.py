import pytest

from kognos.vault import content_hash, is_active_at, load_note, parse_front_matter
from kognos.models import NoteFrontMatter


def test_front_matter_and_sections(setup):
    vault, _, _ = setup
    note = load_note(vault / 'a.md', vault)
    fm = note.front_matter
    assert (fm.ontology_class, fm.collection, fm.owner, fm.approval_status) == ('Policy', 'policies', 'team', 'approved')
    assert fm.zones == ['advisory']
    assert note.sections[-1].classification == 'confidential'
    assert note.sections[-2].classification == 'internal'
    assert {(link.relation, link.target) for link in note.links} == {('related', 'b'), ('supersedes', 'old')}
    assert note.content_hash == content_hash(note.raw_text)


def test_front_matter_errors_and_hash():
    assert parse_front_matter('plain')[0] == {}
    with pytest.raises(ValueError):
        parse_front_matter('---\ntitle: unfinished')
    assert content_hash('a\r\nb') == content_hash('a\nb')


def test_bitemporal_boundaries():
    fm = NoteFrontMatter(valid_from='2020-01-01', valid_to='2022-01-01', recorded_at='2021-01-01', recorded_until='2023-01-01')
    assert is_active_at(fm, '2021-01-01', '2022-01-01')
    assert not is_active_at(fm, '2022-01-01', '2022-01-01')
    assert not is_active_at(fm, '2021-01-01', '2023-01-01')
    assert not is_active_at(fm, '2019-01-01', '2022-01-01')
