import csv
import hashlib
import shutil

import pytest

from ekb.config import Settings
from ekb.incremental import MassDeletionError, document_state, pipeline_hash, plan_changes, replace_where
from ekb.pipeline import build_chunks, read_metadata

GIFTS = "cmp_gifts_entertainment"


def _docs(n=10):
    return [{"doc_id": f"d{i}", "content_sha256": f"sha{i}", "title": f"Doc {i}", "business_unit": "compliance",
             "category": "sop", "access_level": "public", "file_format": "md", "version": 1,
             "relative_path": f"compliance/d{i}.md"} for i in range(n)]


def _state(docs, pipeline="p1"):
    return document_state(docs, pipeline)


def test_first_run_processes_everything_and_second_run_nothing():
    state = _state(_docs())
    first = plan_changes(state, [])
    assert len(first.new) == 10 and first.to_process == first.to_replace
    second = plan_changes(_state(_docs()), state)
    assert second.is_empty and len(second.unchanged) == 10


def test_new_changed_and_deleted_documents_are_separated():
    docs = _docs()
    docs[3]["content_sha256"] = "edited"
    current = docs[:9] + [dict(docs[0], doc_id="added")]
    plan = plan_changes(_state(current), _state(_docs()))
    assert plan.new == ("added",) and plan.changed == {"d3": ("content",)} and plan.deleted == ("d9",)
    assert plan.to_process == ["added", "d3"] and plan.to_replace == ["added", "d3", "d9"]
    assert plan.summary() == "1 new, 1 changed, 1 deleted, 8 unchanged"


def test_reclassified_document_is_reprocessed_although_its_bytes_are_identical():
    docs = _docs()
    docs[2]["access_level"] = "confidential"
    assert plan_changes(_state(docs), _state(_docs())).changed == {"d2": ("metadata",)}


def test_version_type_does_not_cause_a_false_change():
    docs = [dict(d, version="1") for d in _docs()]
    assert plan_changes(_state(docs), _state(_docs())).is_empty


def test_chunking_settings_and_embedder_invalidate_every_document():
    base = pipeline_hash(Settings(), "gte")
    assert base == pipeline_hash(Settings(retrieve_k=99), "gte")        # does not affect chunks
    for other in (pipeline_hash(Settings(chunk_max_tokens=100), "gte"), pipeline_hash(Settings(), "hashing")):
        plan = plan_changes(_state(_docs(), other), _state(_docs(), base))
        assert len(plan.changed) == 10 and set(plan.changed.values()) == {("pipeline",)}


def test_mass_deletion_is_refused_but_small_clean_ups_pass():
    state = _state(_docs())
    for remaining in (0, 5):
        with pytest.raises(MassDeletionError):
            plan_changes(state[:remaining], state)
    assert len(plan_changes(state[:7], state).deleted) == 3
    assert plan_changes(state[:1], state[:2]).deleted == ("d1",)


def test_rows_left_by_a_failed_run_are_removed():
    state = _state(_docs())
    plan = plan_changes(state, state, stored_ids=["d0", "half_written"])
    assert plan.deleted == ("half_written",) and plan.to_process == [] and not plan.is_empty


def test_duplicate_or_unsafe_doc_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        _state(_docs(1) * 2)
    with pytest.raises(ValueError, match="invalid"):
        _state([dict(_docs(1)[0], doc_id="x') OR ('1'='1")])
    with pytest.raises(ValueError, match="invalid"):
        replace_where(["x' OR 1=1"])
    with pytest.raises(ValueError):
        replace_where([])
    assert replace_where(["b", "a", "b"]) == "doc_id IN ('a', 'b')"


def _manifest(raw, metadata):
    return [dict(m, content_sha256=hashlib.sha256((raw / m["relative_path"]).read_bytes()).hexdigest())
            for m in metadata]


def _write_csv(path, metadata):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(metadata[0]))
        w.writeheader()
        w.writerows(metadata)
    return path


def test_incremental_result_equals_a_full_rebuild_on_the_corpus(tmp_path, request):
    """Shorten, reclassify and delete real documents; replacing only those must give the full-rebuild table."""
    data = request.config.rootpath / "data"
    raw = tmp_path / "raw"
    shutil.copytree(data / "raw", raw)
    meta = read_metadata(data / "metadata" / "documents.csv")
    old_rows = build_chunks(raw, data / "metadata" / "documents.csv")
    old_state = _state(_manifest(raw, meta))

    (raw / "compliance" / f"{GIFTS}.md").write_text("# Gifts\n\n## Limit\n\nThe limit is USD 50.\n", encoding="utf-8")
    reclassified = next(m["doc_id"] for m in meta if m["access_level"] == "public" and m["doc_id"] != GIFTS)
    removed = next(m["doc_id"] for m in meta if m["doc_id"] not in (GIFTS, reclassified))
    new_meta = [dict(m, access_level="confidential") if m["doc_id"] == reclassified else m
                for m in meta if m["doc_id"] != removed]

    plan = plan_changes(_state(_manifest(raw, new_meta)), old_state)
    assert plan.changed == {GIFTS: ("content",), reclassified: ("metadata",)} and plan.deleted == (removed,)

    todo = [m for m in new_meta if m["doc_id"] in plan.to_process]
    fresh = build_chunks(raw, _write_csv(tmp_path / "todo.csv", todo))
    merged = [r for r in old_rows if r["doc_id"] not in plan.to_replace] + fresh     # = replaceWhere
    full = build_chunks(raw, _write_csv(tmp_path / "all.csv", new_meta))
    assert sorted(merged, key=lambda r: r["chunk_id"]) == sorted(full, key=lambda r: r["chunk_id"])
    assert sum(r["doc_id"] == GIFTS for r in merged) < sum(r["doc_id"] == GIFTS for r in old_rows)   # no orphans
    assert len(fresh) < len(full) / 4
