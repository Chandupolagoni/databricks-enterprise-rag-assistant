"""Unity Catalog row filter on ``silver_chunks`` that mirrors the assistant's RBAC rules.

The assistant enforces RBAC by pushing ``UserContext.allowed_tags()`` into the Vector Search
query, but anyone with ``SELECT`` on ``silver_chunks`` (an analyst in Databricks SQL, a
notebook, a BI tool) reads every chunk, confidential and restricted ones included. The table
itself has to enforce the same rule.

The rule is materialised, not re-implemented: ``acl_grant_rows`` expands every user's
entitlements with the *same* ``allowed_tags()`` the retriever uses into ``(principal, acl_tag)``
rows of ``gold_acl_grants``, and the SQL UDF attached with ``ALTER TABLE ... SET ROW FILTER``
only checks membership of ``(current_user(), acl_tag)`` in that table. There is therefore one
definition of who may read what, and SQL and retrieval cannot drift apart.

Two ways to attach it (``sql_access`` in notebook 02):

* ``view`` (default) — ``silver_chunks_secure``, a view that applies the same predicate;
  analysts get ``SELECT`` on the view only. Vector Search Delta Sync indexes do not accept a
  source table with a row filter, so this keeps the index syncing from ``silver_chunks``.
* ``table`` — ``ALTER TABLE silver_chunks SET ROW FILTER``, for workspaces where the index is
  fed from a separate copy of the table.

Fail-closed choices:

* ``public`` is a grant like any other, so a principal missing from the entitlements sees
  nothing at all (not even public chunks);
* a chunk with a NULL or unknown ``acl_tag`` matches no grant and is hidden;
* the only bypass is membership of one named account group (``bypass_group``), for the
  pipeline service principal that writes and indexes the table — not table ownership.

The predicate sticks to SQL shared by Databricks and SQLite (``current_user()`` and
``is_account_group_member()`` are registered as Python functions in the tests), so the unit
tests execute the real filter against every user and every tag.
"""
from __future__ import annotations

import re
from typing import Callable, Iterable, Mapping

from .rbac import LEVELS, UserContext

GRANTS_TABLE = "gold_acl_grants"
FILTER_FUNCTION = "ekb_chunk_acl_filter"
DEFAULT_BYPASS_GROUP = "ekb_pipeline_admins"

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*){0,2}$")
_GROUP = re.compile(r"^[A-Za-z0-9_.@-]+$")
_TAG = re.compile(r"^(public|[a-z0-9_]+:(%s))$" % "|".join(LEVELS[1:]))


def _ident(name: str) -> str:
    if not _IDENT.match(name or ""):
        raise ValueError(f"invalid SQL identifier {name!r}")
    return name


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def acl_grant_rows(users: Mapping[str, UserContext] | Iterable[UserContext],
                   principal_of: Callable[[UserContext], str] | Mapping[str, str] | None = None,
                   ) -> list[dict]:
    """``(principal, user_id, acl_tag)`` rows: one per tag each user may read.

    ``principal_of`` maps an entitlement row to its Unity Catalog principal (the value
    ``current_user()`` returns, usually the e-mail); a dict keyed by ``user_id`` or a callable.
    Defaults to the ``user_id`` itself. Two users mapped to one principal, a blank principal or
    a malformed tag raise instead of silently widening or dropping access.
    """
    contexts = list(users.values()) if isinstance(users, Mapping) else list(users)
    if isinstance(principal_of, Mapping):
        mapping = principal_of

        def resolve(user: UserContext) -> str:
            if user.user_id not in mapping:
                raise ValueError(f"user {user.user_id!r} has no principal mapping")
            return mapping[user.user_id]
    else:
        resolve = principal_of or (lambda u: u.user_id)

    rows, owner = [], {}
    for user in sorted(contexts, key=lambda u: u.user_id):
        principal = (resolve(user) or "").strip()
        if not principal:
            raise ValueError(f"user {user.user_id!r} has no principal")
        if owner.setdefault(principal.lower(), user.user_id) != user.user_id:
            raise ValueError(f"principal {principal!r} is mapped to both "
                             f"{owner[principal.lower()]!r} and {user.user_id!r}")
        for tag in dict.fromkeys(user.allowed_tags()):
            if not _TAG.match(tag):
                raise ValueError(f"malformed acl_tag {tag!r} for user {user.user_id!r}")
            rows.append({"principal": principal, "user_id": user.user_id, "acl_tag": tag})
    return rows


def grants_table_ddl(table: str) -> str:
    return (f"CREATE TABLE IF NOT EXISTS {_ident(table)} (\n"
            "  principal STRING NOT NULL,\n  user_id STRING NOT NULL,\n  acl_tag STRING NOT NULL\n)\n"
            "COMMENT 'RBAC grants for the silver_chunks row filter, generated from user_entitlements "
            "by ekb.row_filter.acl_grant_rows'")


def filter_predicate_sql(grants_table: str, tag_expr: str = "acl_tag_value",
                         bypass_group: str | None = DEFAULT_BYPASS_GROUP) -> str:
    """Boolean SQL: may ``current_user()`` read a row whose tag is ``tag_expr``?

    ``current_user()`` is compared case-insensitively (UC e-mails are case-insensitive).
    """
    grants = _ident(grants_table)
    checks = []
    if bypass_group:
        if not _GROUP.match(bypass_group):
            raise ValueError(f"invalid group name {bypass_group!r}")
        checks.append(f"is_account_group_member({_literal(bypass_group)})")
    checks.append(f"EXISTS (SELECT 1 FROM {grants} g "
                  f"WHERE lower(g.principal) = lower(current_user()) AND g.acl_tag = {tag_expr})")
    return "(" + " OR ".join(checks) + ")"


def filter_function_sql(function: str, grants_table: str,
                        bypass_group: str | None = DEFAULT_BYPASS_GROUP) -> str:
    # The parameter is deliberately not called ``acl_tag``: inside the subquery that name would
    # resolve to ``g.acl_tag`` and the filter would compare the grants column with itself.
    return (f"CREATE OR REPLACE FUNCTION {_ident(function)}(acl_tag_value STRING)\n"
            "RETURNS BOOLEAN\n"
            "COMMENT 'Row filter for silver_chunks: mirrors UserContext.allowed_tags() via gold_acl_grants'\n"
            f"RETURN {filter_predicate_sql(grants_table, 'acl_tag_value', bypass_group)}")


def row_filter_statements(chunks_table: str, function: str, grants_table: str,
                          bypass_group: str | None = DEFAULT_BYPASS_GROUP) -> list[str]:
    """DDL to (re)create the grants table and UDF and attach the filter to ``chunks_table``."""
    return [grants_table_ddl(grants_table),
            filter_function_sql(function, grants_table, bypass_group),
            f"ALTER TABLE {_ident(chunks_table)} SET ROW FILTER {_ident(function)} ON (acl_tag)"]


def secure_view_sql(view: str, chunks_table: str, grants_table: str,
                    bypass_group: str | None = DEFAULT_BYPASS_GROUP) -> str:
    """A view over ``chunks_table`` that returns only the rows ``current_user()`` may read."""
    pred = filter_predicate_sql(grants_table, "c.acl_tag", bypass_group)
    return (f"CREATE OR REPLACE VIEW {_ident(view)}\n"
            "COMMENT 'silver_chunks filtered by the assistant RBAC rules (ekb.row_filter)'\n"
            f"AS SELECT c.* FROM {_ident(chunks_table)} c WHERE {pred}")


def secure_view_statements(view: str, chunks_table: str, grants_table: str,
                           bypass_group: str | None = DEFAULT_BYPASS_GROUP) -> list[str]:
    """DDL for the ``view`` mode: grants table + filtered view (the base table is untouched)."""
    return [grants_table_ddl(grants_table), secure_view_sql(view, chunks_table, grants_table, bypass_group)]


def users_from_rows(rows: Iterable[Mapping]) -> dict[str, UserContext]:
    """``UserContext`` per row of the ``user_entitlements`` table (same format as the CSV)."""
    users = {}
    for row in rows:
        user_id = (row.get("user_id") or "").strip()
        if not user_id:
            raise ValueError("entitlement row without user_id")
        if user_id in users:
            raise ValueError(f"duplicate entitlement row for {user_id!r}")
        users[user_id] = UserContext(
            user_id=user_id,
            business_units=tuple(b for b in (row.get("business_units") or "").split(";") if b),
            clearance=row.get("clearance") or "public",
            roles=tuple(r for r in (row.get("roles") or "").split(";") if r))
    return users


def expected_visibility(chunks: Iterable[dict], users: Iterable[UserContext]) -> dict[str, set]:
    """``user_id -> chunk_ids`` the retriever would return: the reference the filter must match."""
    chunks = list(chunks)
    return {u.user_id: {c["chunk_id"] for c in chunks if u.is_authorized(c)} for u in users}
