"""Data quality expectations for the Silver tables (``silver_chunks``, ``silver_parents``).

The chunk table is the source of the Vector Search index and of every RBAC decision, so a bad
row is not a cosmetic problem:

* an **empty chunk** is embedded and indexed anyway; it costs an embedding call, matches almost
  any query in vector space and pushes real passages out of the top-k;
* a chunk **without an ``acl_tag``** is invisible to everyone (the filter never matches NULL),
  so a policy silently disappears from answers;
* a chunk whose ``acl_tag`` **disagrees with its ``access_level``** (``public`` on a confidential
  document after a bad metadata join) is served to every employee — an access-control leak.

Each :class:`Expectation` is a Python predicate plus the same rule as a SQL boolean, so the
notebook validates rows *before* writing (``validate_rows``) and Delta enforces the rule
afterwards as a ``CHECK`` constraint (``constraint_sql``) — a writer that bypasses this module
(an ad-hoc SQL fix, another job) is rejected by the table itself.

Actions follow the Lakeflow expectations vocabulary: ``drop`` moves a row to quarantine and keeps
the run going (an empty chunk carries no information), ``fail`` aborts before anything is
written (a governance error must never be "fixed" by quietly hiding a document).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from .rbac import LEVELS, acl_tag

DROP, FAIL = "drop", "fail"

_LEVELS_SQL = ", ".join(f"'{lvl}'" for lvl in LEVELS)
_ACL_SQL = ("acl_tag = CASE WHEN access_level = 'public' THEN 'public' "
            "ELSE business_unit || ':' || access_level END")


def _blank(value) -> bool:
    return value is None or not str(value).strip()


def _acl_consistent(row: dict) -> bool:
    try:
        return row.get("acl_tag") == acl_tag(row.get("business_unit"), row.get("access_level"))
    except ValueError:
        return False


@dataclass(frozen=True)
class Expectation:
    name: str
    description: str
    check: Callable[[dict], bool]
    sql: str                     # boolean expression; NULL-safe so a CHECK constraint cannot pass on NULL
    action: str = FAIL

    def passes(self, row: dict) -> bool:
        try:
            return bool(self.check(row))
        except (TypeError, ValueError, KeyError):
            return False


_COMMON = [
    Expectation("text_not_empty", "chunk text is not blank",
                lambda r: not _blank(r.get("text")), "coalesce(length(trim(text)), 0) > 0", DROP),
    Expectation("acl_tag_present", "every row carries an acl_tag",
                lambda r: not _blank(r.get("acl_tag")), "coalesce(length(trim(acl_tag)), 0) > 0", FAIL),
    Expectation("access_level_known", f"access_level is one of {LEVELS}",
                lambda r: r.get("access_level") in LEVELS, f"coalesce(access_level IN ({_LEVELS_SQL}), false)", FAIL),
    Expectation("acl_tag_matches_level", "acl_tag equals acl_tag(business_unit, access_level)",
                _acl_consistent, f"coalesce({_ACL_SQL}, false)", FAIL),
    Expectation("doc_id_present", "row belongs to a document",
                lambda r: not _blank(r.get("doc_id")), "coalesce(length(trim(doc_id)), 0) > 0", FAIL),
]

CHUNK_EXPECTATIONS: tuple[Expectation, ...] = (
    *_COMMON,
    Expectation("n_tokens_positive", "chunk has at least one token",
                lambda r: int(r.get("n_tokens") or 0) > 0, "coalesce(n_tokens, 0) > 0", DROP),
    Expectation("parent_id_present", "chunk is linked to a parent passage",
                lambda r: not _blank(r.get("parent_id")), "coalesce(length(trim(parent_id)), 0) > 0", FAIL),
)

PARENT_EXPECTATIONS: tuple[Expectation, ...] = tuple(_COMMON)


@dataclass
class DQReport:
    table: str
    kept: list[dict] = field(default_factory=list)
    quarantined: list[dict] = field(default_factory=list)   # rows + dq_failures, for the quarantine table
    failures: dict[str, list[str]] = field(default_factory=dict)   # fail-expectation -> row ids
    counts: Counter = field(default_factory=Counter)        # expectation -> violating rows

    @property
    def ok(self) -> bool:
        return not self.failures

    def summary(self) -> str:
        parts = [f"{len(self.kept)} kept", f"{len(self.quarantined)} quarantined"]
        parts += [f"{name}={n}" for name, n in sorted(self.counts.items())]
        return f"{self.table}: " + ", ".join(parts)

    def raise_on_failure(self) -> None:
        if self.failures:
            detail = "; ".join(f"{name}: {len(ids)} rows (e.g. {', '.join(ids[:3])})"
                               for name, ids in sorted(self.failures.items()))
            raise DataQualityError(f"{self.table} failed data quality checks — {detail}")


class DataQualityError(RuntimeError):
    """A ``fail`` expectation was violated; nothing should be written."""


def validate_rows(rows: Iterable[dict], expectations: Sequence[Expectation], table: str = "silver_chunks",
                  id_key: str = "chunk_id") -> DQReport:
    report = DQReport(table)
    seen: Counter = Counter()
    rows = list(rows)
    for row in rows:
        seen[row.get(id_key)] += 1
    duplicates = {k for k, n in seen.items() if n > 1}
    for row in rows:
        row_id = str(row.get(id_key))
        broken = [e for e in expectations if not e.passes(row)]
        if row.get(id_key) in duplicates:
            report.failures.setdefault(f"{id_key}_unique", []).append(row_id)
            report.counts[f"{id_key}_unique"] += 1
        for e in broken:
            report.counts[e.name] += 1
            if e.action == FAIL:
                report.failures.setdefault(e.name, []).append(row_id)
        if any(e.action == DROP for e in broken):
            report.quarantined.append({**row, "dq_failures": [e.name for e in broken]})
        else:
            report.kept.append(row)
    return report


def check_parent_links(chunks: Iterable[dict], parents: Iterable[dict]) -> dict[str, list[str]]:
    """Referential checks between the two tables: the parent exists and never widens RBAC."""
    by_id = {p["parent_id"]: p for p in parents}
    problems: dict[str, list[str]] = {}
    for c in chunks:
        parent = by_id.get(c.get("parent_id"))
        if parent is None:
            problems.setdefault("parent_exists", []).append(c["chunk_id"])
        elif parent.get("acl_tag") != c.get("acl_tag") or parent.get("doc_id") != c.get("doc_id"):
            problems.setdefault("parent_same_doc_and_acl", []).append(c["chunk_id"])
    return problems


def constraint_sql(table: str, expectations: Sequence[Expectation]) -> list[str]:
    """Idempotent ``ALTER TABLE`` statements turning every expectation into a Delta CHECK constraint."""
    stmts = []
    for e in expectations:
        stmts.append(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS dq_{e.name}")
        stmts.append(f"ALTER TABLE {table} ADD CONSTRAINT dq_{e.name} CHECK ({e.sql})")
    return stmts


def violations_sql(table: str, expectations: Sequence[Expectation]) -> str:
    """One-row monitoring query: number of rows violating each expectation."""
    cols = ",\n  ".join(f"SUM(CASE WHEN {e.sql} THEN 0 ELSE 1 END) AS {e.name}" for e in expectations)
    return f"SELECT\n  COUNT(*) AS n_rows,\n  {cols}\nFROM {table}"
