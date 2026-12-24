import sqlite3

import pytest

from ekb.data_quality import (
    CHUNK_EXPECTATIONS,
    PARENT_EXPECTATIONS,
    DataQualityError,
    check_parent_links,
    constraint_sql,
    validate_rows,
    violations_sql,
)
from ekb.parent_child import assign_parents


def _row(i=0, **kw):
    base = {"chunk_id": f"d::c{i}", "doc_id": "d", "text": "Gifts above USD 100 need approval.",
            "n_tokens": 9, "business_unit": "compliance", "access_level": "confidential",
            "acl_tag": "compliance:confidential", "parent_id": "d::p00"}
    return {**base, **kw}


@pytest.fixture(scope="module")
def corpus(chunks):
    rows = [dict(r) for r in chunks]
    parents = assign_parents(rows, 400)
    return rows, parents


def test_real_corpus_passes_every_expectation(corpus):
    rows, parents = corpus
    chunk_report = validate_rows(rows, CHUNK_EXPECTATIONS)
    parent_report = validate_rows(parents, PARENT_EXPECTATIONS, "silver_parents", "parent_id")
    assert chunk_report.ok and not chunk_report.quarantined and len(chunk_report.kept) == len(rows)
    assert parent_report.ok and not parent_report.quarantined
    assert check_parent_links(rows, parents) == {}


def test_empty_chunks_are_quarantined_not_fatal():
    report = validate_rows([_row(0), _row(1, text="   ", n_tokens=0), _row(2, text=None)], CHUNK_EXPECTATIONS)
    assert report.ok and [r["chunk_id"] for r in report.kept] == ["d::c0"]
    assert report.quarantined[0]["dq_failures"] == ["text_not_empty", "n_tokens_positive"]
    assert report.counts["text_not_empty"] == 2
    report.raise_on_failure()   # drop-only violations never abort


@pytest.mark.parametrize("bad", [
    {"acl_tag": None}, {"acl_tag": " "},
    {"acl_tag": "public"},                       # confidential document served to everyone
    {"access_level": "secret", "acl_tag": "compliance:secret"},
    {"parent_id": None}, {"doc_id": ""},
])
def test_governance_violations_fail_the_run(bad):
    report = validate_rows([_row(0), _row(1, **bad)], CHUNK_EXPECTATIONS)
    assert not report.ok and all(ids == ["d::c1"] for ids in report.failures.values())
    with pytest.raises(DataQualityError, match="d::c1"):
        report.raise_on_failure()


def test_duplicate_chunk_ids_fail():
    report = validate_rows([_row(0), _row(0)], CHUNK_EXPECTATIONS)
    assert report.failures == {"chunk_id_unique": ["d::c0", "d::c0"]}


def test_parent_links_catch_missing_parent_and_widened_acl():
    parents = [{"parent_id": "d::p00", "doc_id": "d", "acl_tag": "public"}]
    problems = check_parent_links([_row(0), _row(1, parent_id="d::p09")], parents)
    assert problems == {"parent_same_doc_and_acl": ["d::c0"], "parent_exists": ["d::c1"]}


def test_sql_rules_agree_with_python_predicates():
    rows = [_row(0), _row(1, text=" ", n_tokens=0), _row(2, acl_tag="public"), _row(3, acl_tag=None),
            _row(4, access_level="public", acl_tag="public"), _row(5, access_level="secret", acl_tag="x"),
            _row(6, text=None, parent_id=None)]
    cols = ["chunk_id", "doc_id", "text", "n_tokens", "business_unit", "access_level", "acl_tag", "parent_id"]
    db = sqlite3.connect(":memory:")
    db.execute(f"CREATE TABLE silver_chunks ({', '.join(cols)})")
    db.executemany(f"INSERT INTO silver_chunks VALUES ({', '.join('?' * len(cols))})",
                   [tuple(r[c] for c in cols) for r in rows])
    cur = db.execute(violations_sql("silver_chunks", CHUNK_EXPECTATIONS))
    got = dict(zip([d[0] for d in cur.description], cur.fetchone()))
    assert got.pop("n_rows") == len(rows)
    expected = {e.name: sum(not e.passes(r) for r in rows) for e in CHUNK_EXPECTATIONS}
    assert got == expected and expected["acl_tag_matches_level"] == 3


def test_constraint_sql_is_idempotent():
    stmts = constraint_sql("cat.ekb.silver_chunks", CHUNK_EXPECTATIONS)
    assert len(stmts) == 2 * len(CHUNK_EXPECTATIONS)
    assert stmts[0] == "ALTER TABLE cat.ekb.silver_chunks DROP CONSTRAINT IF EXISTS dq_text_not_empty"
    assert stmts[1].startswith("ALTER TABLE cat.ekb.silver_chunks ADD CONSTRAINT dq_text_not_empty CHECK (")
