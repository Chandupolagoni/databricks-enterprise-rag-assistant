"""Auto Loader (``cloudFiles``) ingestion from the landing volume into ``bronze_documents``.

The batch loader re-read every file in the volume and overwrote Bronze on each run, and a file
without a governance-metadata row failed the whole job after Bronze had already been replaced.
Auto Loader only discovers files it has not seen (plus overwritten ones), so a run costs what
changed, not the size of the corpus. This module holds the decisions the stream makes per
micro-batch so they can be tested without Spark:

* ``plan_bronze_batch`` — which landed files become Bronze rows and which go to
  ``bronze_quarantine`` (no metadata row, unsupported or mismatched format, empty or oversized
  file). A file without metadata has no ``acl_tag`` and would bypass RBAC, so it is held back
  instead of failing the run for every other document.
* ``bronze_merge_sql`` — upsert by ``doc_id`` that ignores replays of an older file version and
  rewrites nothing when the bytes are unchanged, so Change Data Feed stays quiet.
* ``metadata_refresh_sql`` / ``deleted_paths`` — the two changes no file event reports:
  a reclassified document (metadata CSV edited, bytes untouched) and a file removed from the volume.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping

from .config import Settings
from .incremental import METADATA_FIELDS, MassDeletionError

SUPPORTED_FORMATS = {"pdf": "pdf", "docx": "docx", "html": "html", "htm": "html", "md": "md", "txt": "txt"}
MAX_FILE_BYTES = 50 * 1024 * 1024
BRONZE_COLUMNS = ("doc_id", "title", "business_unit", "category", "access_level", "file_format", "version",
                  "relative_path", "path", "length", "modificationTime", "content_sha256", "content", "ingested_at")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*){0,2}")


def _ident(name: str) -> str:
    if not _IDENT.fullmatch(name or ""):
        raise ValueError(f"invalid table name: {name!r}")
    return name


def relative_path(path: str, volume_path: str) -> str:
    """``dbfs:/Volumes/c/s/v/hr/a.pdf`` -> ``hr/a.pdf``; the key joined with the metadata CSV."""
    p = path.removeprefix("dbfs:").removeprefix("file:")
    root = volume_path.rstrip("/") + "/"
    if not p.startswith(root):
        raise ValueError(f"{path!r} is outside the landing volume {volume_path!r}")
    return p[len(root):]


def autoloader_options(settings: Settings, max_files_per_trigger: int = 500) -> dict[str, str]:
    """``cloudFiles`` reader options. The schema location sits in its own volume so the
    checkpoint never shows up as a document."""
    exts = sorted(SUPPORTED_FORMATS)
    return {
        "cloudFiles.format": "binaryFile",
        "cloudFiles.schemaLocation": f"{settings.checkpoint_path}/bronze_documents/schema",
        "cloudFiles.includeExistingFiles": "true",
        # an edited policy is re-uploaded under the same name; without this it would be ignored
        "cloudFiles.allowOverwrites": "true",
        "cloudFiles.maxFilesPerTrigger": str(max_files_per_trigger),
        "recursiveFileLookup": "true",
        # binaryFile only supports pathGlobFilter; the extension check below covers case variants
        "pathGlobFilter": "*.{" + ",".join(exts + [e.upper() for e in exts]) + "}",
    }


@dataclass(frozen=True)
class BronzeBatchPlan:
    accepted: tuple[dict, ...] = ()          # file row + metadata, ready for the MERGE
    unchanged: tuple[str, ...] = ()          # doc_ids whose bytes and metadata match Bronze
    quarantined: tuple[dict, ...] = ()       # {relative_path, path, length, modificationTime, reason}
    superseded: int = 0                      # older copies of a path in the same micro-batch
    reasons: Mapping[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        q = ", ".join(f"{k}={v}" for k, v in sorted(self.reasons.items())) or "none"
        return (f"{len(self.accepted)} accepted, {len(self.unchanged)} unchanged, "
                f"{len(self.quarantined)} quarantined ({q}), {self.superseded} superseded")


def _reject(f: Mapping, meta: Mapping | None, max_bytes: int) -> str | None:
    ext = f["relative_path"].rsplit(".", 1)[-1].lower() if "." in f["relative_path"] else ""
    if ext not in SUPPORTED_FORMATS:
        return "unsupported_format"
    if not f.get("length"):
        return "empty_file"
    if f["length"] > max_bytes:
        return "too_large"
    if meta is None:
        return "no_metadata"
    if SUPPORTED_FORMATS[ext] != str(meta["file_format"]).lower():
        return "format_mismatch"
    return None


def plan_bronze_batch(files: Iterable[Mapping], metadata: Iterable[Mapping],
                      existing: Mapping[str, Mapping] | None = None,
                      max_bytes: int = MAX_FILE_BYTES) -> BronzeBatchPlan:
    """Decide what one micro-batch writes.

    ``files`` are the batch rows without ``content``: ``relative_path``, ``path``, ``length``,
    ``modificationTime``, ``content_sha256``. ``existing`` maps ``doc_id`` to its current Bronze
    row (``content_sha256`` + metadata fields), used to skip no-op rewrites.
    """
    by_path: dict[str, dict] = {}
    for m in metadata:
        if m["relative_path"] in by_path:
            raise ValueError(f"two metadata rows for {m['relative_path']}")
        by_path[m["relative_path"]] = dict(m)
    existing = existing or {}

    latest: dict[str, Mapping] = {}
    superseded = 0
    for f in files:
        prev = latest.get(f["relative_path"])
        if prev is not None:
            superseded += 1
            if prev["modificationTime"] >= f["modificationTime"]:
                continue
        latest[f["relative_path"]] = f

    accepted, unchanged, quarantined, reasons = [], [], [], {}
    for rel in sorted(latest):
        f, meta = latest[rel], by_path.get(rel)
        reason = _reject(f, meta, max_bytes)
        if reason:
            quarantined.append({k: f.get(k) for k in ("relative_path", "path", "length", "modificationTime")}
                               | {"reason": reason})
            reasons[reason] = reasons.get(reason, 0) + 1
            continue
        row = {**f, **{k: meta[k] for k in ("doc_id", *METADATA_FIELDS)}, "version": int(meta["version"])}
        old = existing.get(row["doc_id"])
        if old and old["content_sha256"] == row["content_sha256"] and all(
                str(old[k]) == str(row[k]) for k in METADATA_FIELDS):
            unchanged.append(row["doc_id"])
        else:
            accepted.append(row)
    return BronzeBatchPlan(tuple(accepted), tuple(unchanged), tuple(quarantined), superseded, reasons)


def bronze_table_ddl(table: str) -> str:
    return (f"CREATE TABLE IF NOT EXISTS {_ident(table)} (doc_id STRING NOT NULL, title STRING, "
            "business_unit STRING, category STRING, access_level STRING, file_format STRING, version INT, "
            "relative_path STRING, path STRING, length BIGINT, modificationTime TIMESTAMP, "
            "content_sha256 STRING, content BINARY, ingested_at TIMESTAMP) "
            "TBLPROPERTIES (delta.enableChangeDataFeed = true)")


def quarantine_table_ddl(table: str) -> str:
    return (f"CREATE TABLE IF NOT EXISTS {_ident(table)} (relative_path STRING, path STRING, length BIGINT, "
            "modificationTime TIMESTAMP, reason STRING, detected_at TIMESTAMP)")


def bronze_merge_sql(target: str, source: str) -> str:
    """Upsert by ``doc_id``. A replayed older file never overwrites a newer one, and identical
    bytes + metadata update nothing (no Change Data Feed rows, no re-embedding)."""
    changed = " OR ".join(f"NOT (t.{c} <=> s.{c})" for c in ("content_sha256", *METADATA_FIELDS))
    cols = ", ".join(BRONZE_COLUMNS)
    return (f"MERGE INTO {_ident(target)} t USING {_ident(source)} s ON t.doc_id = s.doc_id "
            f"WHEN MATCHED AND s.modificationTime >= t.modificationTime AND ({changed}) THEN UPDATE SET * "
            f"WHEN NOT MATCHED THEN INSERT ({cols}) VALUES ({', '.join('s.' + c for c in BRONZE_COLUMNS)})")


def metadata_refresh_sql(target: str, metadata_view: str) -> str:
    """Apply metadata-only edits (e.g. ``public`` -> ``confidential``) that no file event reports;
    notebook 02 then sees a new ``metadata_hash`` and re-tags the chunks."""
    fields = [c for c in METADATA_FIELDS if c != "relative_path"]
    changed = " OR ".join(f"NOT (t.{c} <=> m.{c})" for c in fields)
    sets = ", ".join(f"t.{c} = m.{c}" for c in fields)
    return (f"MERGE INTO {_ident(target)} t USING {_ident(metadata_view)} m ON t.doc_id = m.doc_id "
            f"WHEN MATCHED AND ({changed}) THEN UPDATE SET {sets}")


def deleted_paths(bronze_paths: Iterable[str], listed_paths: Iterable[str],
                  max_delete_fraction: float = 0.3) -> list[str]:
    """Bronze rows whose file is gone from the volume. Auto Loader reports no deletions, so the
    notebook lists the volume (names only) and removes these. Refuses a mass deletion, which is
    what an unmounted or half-synced landing zone looks like."""
    known, listed = set(bronze_paths), set(listed_paths)
    gone = sorted(known - listed)
    if known and (not listed or (len(gone) > 1 and len(gone) / len(known) > max_delete_fraction)):
        raise MassDeletionError(f"{len(gone)} of {len(known)} Bronze files are missing from the landing volume")
    return gone
