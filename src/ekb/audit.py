"""Audit log for every assistant request, written to an append-only Delta table.

A bank must be able to answer "who asked what, which documents did the assistant read for
them, and which guardrails fired" months after the fact (model-risk reviews, access
investigations, regulator requests). MLflow traces are sampled, deletable and hold the raw
question; the audit log is the opposite: one row per request, every request, append-only,
and no free text.

* The question is stored only as a keyed hash (HMAC-SHA256 over a normalised form) plus its
  length. A plain SHA-256 of a short question can be reversed by hashing guesses
  ("what is jane doe's ssn ..."), the HMAC cannot without the key from the secret scope.
  Normalising (NFKC, case, whitespace) makes repeats of the same question group together.
* Retrieved chunk ids and the documents they belong to are kept, so an access review can
  check that a user only ever received documents their entitlements allowed.
* Guardrail events are kept as raw labels plus a de-duplicated category list
  (``input_blocked``, ``pii_masked``, ``context_injection`` ...) for cheap aggregation; each
  event is PII-masked and length-capped as defence in depth.
* Logging never changes the answer: a failing sink is recorded in ``AuditLogger.errors``
  unless ``fail_closed=True``, in which case the request fails instead of going unaudited.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import unicodedata
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .guardrails import mask_pii

MAX_EVENT_CHARS = 200

AUDIT_COLUMNS = [
    ("request_id", "STRING NOT NULL"),
    ("event_ts", "TIMESTAMP NOT NULL"),
    ("event_date", "DATE NOT NULL"),
    ("user_id", "STRING NOT NULL"),
    ("business_units", "ARRAY<STRING>"),
    ("clearance", "STRING"),
    ("question_hash", "STRING NOT NULL"),
    ("question_chars", "INT"),
    ("rewritten", "BOOLEAN"),
    ("status", "STRING NOT NULL"),
    ("retrieved_chunk_ids", "ARRAY<STRING>"),
    ("retrieved_doc_ids", "ARRAY<STRING>"),
    ("cited_doc_ids", "ARRAY<STRING>"),
    ("guardrail_events", "ARRAY<STRING>"),
    ("guardrail_categories", "ARRAY<STRING>"),
    ("groundedness", "DOUBLE"),
    ("latency_ms", "INT"),
    ("app_version", "STRING"),
]


def audit_table_ddl(table: str) -> str:
    """``CREATE TABLE`` for the audit log: partitioned by day, append-only (UPDATE / DELETE
    are rejected by Delta), with change data feed on for downstream SIEM export."""
    cols = ",\n  ".join(f"{name} {typ}" for name, typ in AUDIT_COLUMNS)
    return (f"CREATE TABLE IF NOT EXISTS {table} (\n  {cols}\n)\n"
            "USING DELTA\nPARTITIONED BY (event_date)\n"
            "TBLPROPERTIES ('delta.appendOnly' = 'true', 'delta.enableChangeDataFeed' = 'true')")


def normalise_question(question: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def question_hash(question: str, key: bytes | str) -> str:
    if not key:
        raise ValueError("an HMAC key is required; an unkeyed hash of a short question is reversible")
    key = key.encode() if isinstance(key, str) else key
    return hmac.new(key, normalise_question(question).encode(), hashlib.sha256).hexdigest()


def event_category(event: str) -> str:
    return event.split(":", 1)[0]


def _doc_id(chunk_id: str) -> str:
    return chunk_id.split("::", 1)[0]


@dataclass
class AuditRecord:
    request_id: str
    event_ts: str
    event_date: str
    user_id: str
    business_units: list[str]
    clearance: str
    question_hash: str
    question_chars: int
    rewritten: bool
    status: str
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    retrieved_doc_ids: list[str] = field(default_factory=list)
    cited_doc_ids: list[str] = field(default_factory=list)
    guardrail_events: list[str] = field(default_factory=list)
    guardrail_categories: list[str] = field(default_factory=list)
    groundedness: float | None = None
    latency_ms: int = 0
    app_version: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def build_audit_record(question: str, user, response, *, hash_key: bytes | str, app_version: str = "",
                       request_id: str | None = None, now: datetime | None = None) -> AuditRecord:
    """One audit row from the original question, the ``UserContext`` and the ``AssistantResponse``."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    events = [mask_pii(e).text[:MAX_EVENT_CHARS] for e in response.guardrail_events]
    chunk_ids = list(response.retrieved_chunk_ids)
    return AuditRecord(
        request_id=request_id or str(uuid.uuid4()),
        event_ts=now.isoformat(timespec="milliseconds"),
        event_date=now.date().isoformat(),
        user_id=user.user_id,
        business_units=list(user.business_units),
        clearance=user.clearance,
        question_hash=question_hash(question, hash_key),
        question_chars=len(question),
        rewritten=response.standalone_question is not None,
        status=response.status,
        retrieved_chunk_ids=chunk_ids,
        retrieved_doc_ids=list(dict.fromkeys(_doc_id(c) for c in chunk_ids)),
        cited_doc_ids=list(dict.fromkeys(c.doc_id for c in response.citations)),
        guardrail_events=events,
        guardrail_categories=list(dict.fromkeys(event_category(e) for e in events)),
        groundedness=response.groundedness,
        latency_ms=response.latency_ms,
        app_version=app_version,
    )


class JsonlAuditSink:
    """Local / test sink: one JSON object per line."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def write(self, record: AuditRecord) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")


class AuditLogger:
    """Builds a record per request and hands it to ``sink.write`` (Delta writer, JSONL, queue)."""

    def __init__(self, sink, hash_key: bytes | str, app_version: str = "", fail_closed: bool = False):
        if not hash_key:
            raise ValueError("hash_key is required")
        self.sink = sink
        self.hash_key = hash_key
        self.app_version = app_version
        self.fail_closed = fail_closed
        self.errors: list[str] = []

    def log(self, question: str, user, response) -> AuditRecord:
        record = build_audit_record(question, user, response, hash_key=self.hash_key,
                                    app_version=self.app_version)
        try:
            self.sink.write(record)
        except Exception as exc:
            if self.fail_closed:
                raise
            self.errors.append(f"{record.request_id}:{type(exc).__name__}")
        return record
