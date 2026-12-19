import hashlib

import pytest

from ekb.autoloader import (
    autoloader_options,
    bronze_merge_sql,
    bronze_table_ddl,
    deleted_paths,
    metadata_refresh_sql,
    plan_bronze_batch,
    relative_path,
)
from ekb.config import Settings
from ekb.incremental import MassDeletionError, document_state
from ekb.pipeline import read_metadata

VOL = "/Volumes/workspace/ekb/raw_docs"


def _file(rel, mtime=1, length=100, sha="a"):
    return {"relative_path": rel, "path": f"dbfs:{VOL}/{rel}", "length": length,
            "modificationTime": mtime, "content_sha256": sha}


def _meta(rel, doc_id, fmt, access="internal"):
    return {"doc_id": doc_id, "title": doc_id.title(), "business_unit": rel.split("/")[0], "category": "sop",
            "access_level": access, "file_format": fmt, "version": "1", "relative_path": rel}


META = [_meta("hr/leave.md", "hr_leave", "md"), _meta("ops/wire.pdf", "ops_wire", "pdf")]


def test_relative_path_strips_scheme_and_rejects_foreign_paths():
    assert relative_path(f"dbfs:{VOL}/hr/leave.md", VOL) == "hr/leave.md"
    assert relative_path(f"{VOL}/ops/wire.pdf", VOL + "/") == "ops/wire.pdf"
    with pytest.raises(ValueError):
        relative_path("dbfs:/Volumes/workspace/ekb/other/x.md", VOL)


def test_options_keep_checkpoint_outside_landing_volume_and_pick_up_overwrites():
    s = Settings()
    opts = autoloader_options(s, max_files_per_trigger=50)
    assert opts["cloudFiles.format"] == "binaryFile" and opts["cloudFiles.allowOverwrites"] == "true"
    assert opts["cloudFiles.schemaLocation"].startswith(s.checkpoint_path)
    assert not opts["cloudFiles.schemaLocation"].startswith(s.volume_path)
    assert opts["cloudFiles.maxFilesPerTrigger"] == "50" and "docx" in opts["pathGlobFilter"]


def test_files_without_metadata_or_with_bad_format_are_quarantined_not_fatal():
    files = [_file("hr/leave.md"), _file("ops/wire.pdf"), _file("hr/unlisted.md"), _file("hr/notes.exe"),
             _file("ops/empty.pdf", length=0)]
    meta = META + [_meta("ops/empty.pdf", "ops_empty", "pdf")]
    plan = plan_bronze_batch(files, meta)
    assert [r["doc_id"] for r in plan.accepted] == ["hr_leave", "ops_wire"]
    assert {q["relative_path"]: q["reason"] for q in plan.quarantined} == {
        "hr/unlisted.md": "no_metadata", "hr/notes.exe": "unsupported_format", "ops/empty.pdf": "empty_file"}
    assert plan.accepted[1]["version"] == 1 and plan.accepted[1]["access_level"] == "internal"
    assert "3 quarantined" in plan.summary()


def test_format_mismatch_and_oversized_files_are_held_back():
    plan = plan_bronze_batch([_file("hr/leave.md", length=10), _file("ops/wire.pdf", length=10_000)],
                             [_meta("hr/leave.md", "hr_leave", "docx"), META[1]], max_bytes=1_000)
    assert plan.reasons == {"format_mismatch": 1, "too_large": 1} and not plan.accepted


def test_latest_copy_of_a_path_in_one_batch_wins():
    files = [_file("hr/leave.md", mtime=5, sha="new"), _file("hr/leave.md", mtime=2, sha="old")]
    plan = plan_bronze_batch(files, META)
    assert [r["content_sha256"] for r in plan.accepted] == ["new"] and plan.superseded == 1


def test_unchanged_bytes_and_metadata_are_skipped_but_reclassification_is_not():
    existing = {"hr_leave": {**_meta("hr/leave.md", "hr_leave", "md"), "content_sha256": "a"},
                "ops_wire": {**_meta("ops/wire.pdf", "ops_wire", "pdf", access="public"), "content_sha256": "a"}}
    plan = plan_bronze_batch([_file("hr/leave.md"), _file("ops/wire.pdf")], META, existing)
    assert plan.unchanged == ("hr_leave",) and [r["doc_id"] for r in plan.accepted] == ["ops_wire"]


def test_real_corpus_lands_completely_and_matches_incremental_state(root):
    meta = read_metadata(root / "data" / "metadata" / "documents.csv")
    files = []
    for m in meta:
        data = (root / "data" / "raw" / m["relative_path"]).read_bytes()
        files.append(_file(m["relative_path"], length=len(data), sha=hashlib.sha256(data).hexdigest()))
    plan = plan_bronze_batch(files, meta)
    assert len(plan.accepted) == len(meta) and not plan.quarantined
    # Bronze rows from the stream feed notebook 02's change plan unchanged
    assert len(document_state(plan.accepted, "p")) == len(meta)


def test_merge_sql_guards_against_replays_and_noop_rewrites():
    sql = bronze_merge_sql("workspace.ekb.bronze_documents", "landed")
    assert "s.modificationTime >= t.modificationTime" in sql
    assert "NOT (t.content_sha256 <=> s.content_sha256)" in sql and "NOT (t.access_level <=> s.access_level)" in sql
    assert "WHEN NOT MATCHED THEN INSERT (doc_id," in sql
    assert "enableChangeDataFeed" in bronze_table_ddl("workspace.ekb.bronze_documents")
    refresh = metadata_refresh_sql("workspace.ekb.bronze_documents", "meta")
    assert "t.access_level = m.access_level" in refresh and "relative_path = " not in refresh
    with pytest.raises(ValueError):
        bronze_merge_sql("bronze; DROP TABLE x", "landed")


def test_deleted_paths_and_mass_deletion_guard():
    known = [f"hr/{i}.md" for i in range(10)]
    assert deleted_paths(known, known[1:]) == ["hr/0.md"]
    assert deleted_paths([], ["hr/0.md"]) == []
    with pytest.raises(MassDeletionError):
        deleted_paths(known, known[:5])
    with pytest.raises(MassDeletionError):
        deleted_paths(known, [])
