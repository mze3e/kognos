"""A number in front matter meets a numeric property, and only there."""
import pytest

from kognos.ontology import load_ontology_pack, validate_note
from kognos.vault import load_note


def pack(datatype, **extra):
    properties = [{"path": "size", "datatype": datatype, **extra}, {"path": "name", "datatype": "string"}]
    return load_ontology_pack({"name": "kognita-library-ontology", "version": "1", "relations": [],
        "entity_types": [{"name": "Book", "classification_floor": "internal"}],
        "shapes": [{"shape_id": "book", "target_class": "Book", "properties": properties}]})


def problems(tmp_path, value, *args, **extra):
    path = tmp_path / "book.md"
    path.write_text(f"---\ntitle: Book\nontology_class: Book\nclassification: internal\nsize: {value}\n---\nText\n",
                    encoding="utf-8")
    note = load_note(path, tmp_path)
    before = dict(note.front_matter.extra)
    report = validate_note(note, pack(*args, **extra))
    assert note.front_matter.extra == before  # The note keeps what was written.
    return {v.message for v in report.violations}


@pytest.mark.parametrize("datatype, value", [
    ("integer", "12"), ("integer", "0"), ("integer", "-3"), ("integer", "[1, 2]"),
    ("number", "12"), ("number", "1.50"), ("number", "-0.5"),
    ("string", "12"), ("string", "0012"), ("boolean", "true"),
])
def test_a_plain_value_meets_its_type(tmp_path, datatype, value):
    assert problems(tmp_path, value, datatype) == set()


@pytest.mark.parametrize("datatype, value", [
    ("integer", v) for v in ("1.5", "1.0", "0012", "1_0", "1e3", "+1", "٣", "12 pages", "true", "0x1f", "9" * 65)
] + [("number", v) for v in ("nan", "inf", "1e999", ".5", "1.", "1,5", "false")] + [
    ("integer", "[1, two]"), ("boolean", "1"), ("boolean", "yes")])
def test_anything_else_is_still_refused(tmp_path, datatype, value):
    assert problems(tmp_path, value, datatype) == {f"Expected {datatype}"}


def test_a_long_number_is_refused_without_converting_it(tmp_path):
    assert problems(tmp_path, "9" * 5000, "integer") == {"Expected integer"}


def test_a_list_does_not_hide_a_count_limit(tmp_path):
    assert problems(tmp_path, "[1, 2]", "integer", max_count=1) == {"Property count is outside allowed range"}


def test_a_pattern_reads_the_text_as_written(tmp_path):
    assert problems(tmp_path, "12", "string", pattern="^[0-9]{2}$") == set()


def test_a_coded_number_is_compared_as_a_number(tmp_path):
    assert problems(tmp_path, "2", "integer", allowed_values=[1, 2]) == set()
    assert problems(tmp_path, "3", "integer", allowed_values=[1, 2]) == {"Value is not allowed"}
    assert problems(tmp_path, "2", "string", allowed_values=["1", "2"]) == set()
