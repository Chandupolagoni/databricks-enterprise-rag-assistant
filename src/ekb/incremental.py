"""Incremental ingestion: decide which documents must be parsed and chunked again.

Rebuilding every silver table on each run also rewrites every row of the Change Data Feed, so
the Vector Search index re-embeds the whole corpus although a handful of policies changed.
``plan_changes`` compares the current Bronze manifest with the state saved by the last
successful run and returns only the documents to process and to remove.

Three hashes are compared per document, because the file bytes alone are not enough:

* ``content_sha256`` — the file itself.
* ``metadata_hash`` — governance metadata copied onto every chunk. Reclassifying a document from
  ``public`` to ``confidential`` leaves the bytes untouched, yet its chunks must get a new
  ``acl_tag``; keying on content alone would keep serving them under the old one.
* ``pipeline_hash`` — chunking settings, embedder and the source of the modules that produce chunk
  rows, so corpora chunked by two different versions of the code are never mixed.

The state is written last, after all silver tables. A run that dies halfway therefore leaves the
old state behind and the next run repeats the same documents, which is safe because each table
is replaced per document.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

from .config import Settings

METADATA_FIELDS = ("title", "business_unit", "category", "access_level", "file_format", "version", "relative_path")
STATE_FIELDS = ("content_sha256", "metadata_hash", "pipeline_hash")
_SETTINGS = ("chunk_max_tokens", "chunk_overlap_tokens", "semantic_breakpoint_percentile", "parent_max_tokens")
_MODULES = ("parsing.py", "chunking.py", "parent_child.py", "pipeline.py", "rbac.py")
_REASONS = {"content_sha256": "content", "metadata_hash": "metadata", "pipeline_hash": "pipeline"}
_DOC_ID = re.compile(r"[A-Za-z0-9_.\-]+")


class MassDeletionError(RuntimeError):
    """The source lost so many documents that an outage is likelier than a clean-up."""


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def pipeline_hash(settings: Settings, embedder: str) -> str:
    """Fingerprint of everything except the document that influences its chunk rows."""
    here = Path(__file__).parent
    return _digest({
        "settings": {k: getattr(settings, k) for k in _SETTINGS},
        "embedder": embedder,
        "code": {m: hashlib.sha256((here / m).read_bytes()).hexdigest() for m in _MODULES},
    })


def document_state(docs: Iterable[Mapping], pipeline: str) -> list[dict]:
    """State rows (``doc_id`` + the three hashes) for Bronze rows; no content needed."""
    rows, seen = [], set()
    for d in docs:
        doc_id = d["doc_id"]
        if not _DOC_ID.fullmatch(doc_id or ""):
            raise ValueError(f"invalid doc_id: {doc_id!r}")
        if doc_id in seen:
            raise ValueError(f"duplicate doc_id: {doc_id}")
        seen.add(doc_id)
        rows.append({
            "doc_id": doc_id,
            "content_sha256": d["content_sha256"],
            # str(): the version is an int in Bronze and a string in the CSV
            "metadata_hash": _digest({k: str(d[k]) for k in METADATA_FIELDS}),
            "pipeline_hash": pipeline,
        })
    return rows


@dataclass(frozen=True)
class ChangePlan:
    new: tuple[str, ...] = ()
    changed: Mapping[str, tuple[str, ...]] = field(default_factory=dict)   # doc_id -> reasons
    deleted: tuple[str, ...] = ()
    unchanged: tuple[str, ...] = ()

    @property
    def to_process(self) -> list[str]:
        return sorted([*self.new, *self.changed])

    @property
    def to_replace(self) -> list[str]:
        """Documents whose existing silver rows must go: the processed and the deleted ones."""
        return sorted([*self.to_process, *self.deleted])

    @property
    def is_empty(self) -> bool:
        return not self.to_replace

    def summary(self) -> str:
        return (f"{len(self.new)} new, {len(self.changed)} changed, {len(self.deleted)} deleted, "
                f"{len(self.unchanged)} unchanged")


def plan_changes(current: Iterable[Mapping], previous: Iterable[Mapping],
                 stored_ids: Iterable[str] = (), max_delete_fraction: float = 0.3) -> ChangePlan:
    """Compare two sets of ``document_state`` rows.

    Raises ``MassDeletionError`` when more than ``max_delete_fraction`` of the known documents
    disappeared: an unmounted or half-synced source looks exactly like a deletion, and applying
    it would empty the knowledge base. One document may always be deleted.

    ``stored_ids`` are the documents that have silver rows. One written by a run that failed before
    saving its state and then removed from the source is in neither state, so without this its rows
    would stay behind for good.
    """
    cur = {r["doc_id"]: r for r in current}
    prev = {r["doc_id"]: r for r in previous}
    known = prev.keys() | set(stored_ids)
    deleted = sorted(known - cur.keys())
    if known and (not cur or (len(deleted) > 1 and len(deleted) / len(known) > max_delete_fraction)):
        raise MassDeletionError(
            f"{len(deleted)} of {len(known)} documents are missing from the source; "
            "check the landing zone, or run a full refresh if this is intended")
    changed, unchanged = {}, []
    for doc_id in sorted(cur.keys() & prev.keys()):
        reasons = tuple(_REASONS[f] for f in STATE_FIELDS if cur[doc_id][f] != prev[doc_id][f])
        if reasons:
            changed[doc_id] = reasons
        else:
            unchanged.append(doc_id)
    return ChangePlan(tuple(sorted(cur.keys() - prev.keys())), changed, tuple(deleted), tuple(unchanged))


def replace_where(doc_ids: Iterable[str]) -> str:
    """Delta ``replaceWhere`` predicate: old rows out and new rows in with a single commit, so
    the assistant never sees a document half-updated or missing."""
    ids = sorted(set(doc_ids))
    if not ids:
        raise ValueError("no documents to replace")
    for d in ids:
        if not _DOC_ID.fullmatch(d):
            raise ValueError(f"invalid doc_id: {d!r}")
    return "doc_id IN (" + ", ".join(f"'{d}'" for d in ids) + ")"
