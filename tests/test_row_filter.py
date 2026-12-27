import sqlite3
from pathlib import Path

import pytest

from ekb.rbac import LEVELS, UserContext, acl_tag, load_entitlements
from ekb.row_filter import (
    acl_grant_rows,
    expected_visibility,
    filter_function_sql,
    filter_predicate_sql,
    row_filter_statements,
    secure_view_sql,
    secure_view_statements,
    users_from_rows,
)

ENTITLEMENTS = Path(__file__).resolve().parents[1] / "data" / "rbac" / "user_entitlements.csv"
UNITS = ("compliance", "operations", "asset_servicing", "wealth_management", "retail")


def _chunks():
    chunks = [{"chunk_id": f"{bu}-{lvl}", "acl_tag": acl_tag(bu, lvl)} for bu in UNITS for lvl in LEVELS]
    chunks += [{"chunk_id": "null-tag", "acl_tag": None}, {"chunk_id": "junk-tag", "acl_tag": "compliance:secret"}]
    return chunks


def _visible(grants, chunks, principal, groups=(), bypass="ekb_pipeline_admins"):
    """Run the real predicate on SQLite as ``principal``."""
    con = sqlite3.connect(":memory:")
    con.create_function("current_user", 0, lambda: principal)
    con.create_function("is_account_group_member", 1, lambda g: g in groups)
    con.execute("CREATE TABLE grants (principal, user_id, acl_tag)")
    con.executemany("INSERT INTO grants VALUES (:principal, :user_id, :acl_tag)", grants)
    con.execute("CREATE TABLE chunks (chunk_id, acl_tag)")
    con.executemany("INSERT INTO chunks VALUES (:chunk_id, :acl_tag)", chunks)
    pred = filter_predicate_sql("grants", tag_expr="c.acl_tag", bypass_group=bypass)
    return {r[0] for r in con.execute(f"SELECT chunk_id FROM chunks c WHERE {pred}")}


def test_sql_filter_matches_retriever_rbac_for_every_user_and_tag():
    users = load_entitlements(ENTITLEMENTS)
    grants = acl_grant_rows(users)
    chunks = _chunks()
    expected = expected_visibility(chunks, users.values())
    assert len(users) >= 4
    for user_id, ids in expected.items():
        assert _visible(grants, chunks, user_id) == ids, user_id
        assert "null-tag" not in ids and "junk-tag" not in ids


def test_unknown_principal_sees_nothing_not_even_public():
    grants = acl_grant_rows(load_entitlements(ENTITLEMENTS))
    assert _visible(grants, _chunks(), "someone_else@meridiantrust.example") == set()


def test_principal_match_is_case_insensitive_and_mapping_is_used():
    user = UserContext("u_a", ("compliance",), "confidential")
    grants = acl_grant_rows([user], {"u_a": "Ana.Lee@MeridianTrust.example"})
    seen = _visible(grants, _chunks(), "ana.lee@meridiantrust.example")
    assert seen == {"compliance-public", "compliance-internal", "compliance-confidential"} | {
        f"{bu}-public" for bu in UNITS}
    assert _visible(grants, _chunks(), "u_a") == set()      # the raw user_id is no longer a principal


def test_bypass_group_sees_every_row_and_can_be_disabled():
    chunks = _chunks()
    assert _visible([], chunks, "svc-pipeline", groups=("ekb_pipeline_admins",)) == {c["chunk_id"] for c in chunks}
    assert _visible([], chunks, "svc-pipeline", groups=("ekb_pipeline_admins",), bypass=None) == set()


def test_grant_rows_reject_ambiguous_or_missing_principals():
    a, b = UserContext("u_a", ("compliance",)), UserContext("u_b", ("operations",))
    with pytest.raises(ValueError, match="mapped to both"):
        acl_grant_rows([a, b], {"u_a": "x@bank.example", "u_b": "X@bank.example"})
    with pytest.raises(ValueError, match="no principal mapping"):
        acl_grant_rows([a, b], {"u_a": "x@bank.example"})
    with pytest.raises(ValueError, match="no principal"):
        acl_grant_rows([a], lambda u: " ")


def test_function_parameter_does_not_shadow_the_grants_column():
    sql = filter_function_sql("cat.ekb.ekb_chunk_acl_filter", "cat.ekb.gold_acl_grants")
    assert "(acl_tag_value STRING)" in sql and "g.acl_tag = acl_tag_value" in sql
    assert "is_account_group_member('ekb_pipeline_admins')" in sql


def test_statements_attach_filter_and_reject_injection_in_names():
    stmts = row_filter_statements("cat.ekb.silver_chunks", "cat.ekb.f", "cat.ekb.gold_acl_grants")
    assert stmts[-1] == "ALTER TABLE cat.ekb.silver_chunks SET ROW FILTER cat.ekb.f ON (acl_tag)"
    with pytest.raises(ValueError):
        row_filter_statements("cat.ekb.silver_chunks; DROP TABLE x", "cat.ekb.f", "cat.ekb.g")
    with pytest.raises(ValueError):
        filter_predicate_sql("g", bypass_group="admins') OR (1=1")


def test_secure_view_returns_exactly_the_retriever_view_per_user():
    users = load_entitlements(ENTITLEMENTS)
    chunks = _chunks()
    con = sqlite3.connect(":memory:")
    principal = {"value": ""}
    con.create_function("current_user", 0, lambda: principal["value"])
    con.create_function("is_account_group_member", 1, lambda g: False)
    con.execute("CREATE TABLE gold_acl_grants (principal, user_id, acl_tag)")
    con.executemany("INSERT INTO gold_acl_grants VALUES (:principal, :user_id, :acl_tag)", acl_grant_rows(users))
    con.execute("CREATE TABLE silver_chunks (chunk_id, acl_tag)")
    con.executemany("INSERT INTO silver_chunks VALUES (:chunk_id, :acl_tag)", chunks)
    ddl = secure_view_sql("silver_chunks_secure", "silver_chunks", "gold_acl_grants")
    con.execute(ddl.replace("CREATE OR REPLACE VIEW", "CREATE VIEW").replace(
        "\nCOMMENT 'silver_chunks filtered by the assistant RBAC rules (ekb.row_filter)'", ""))
    for user_id, ids in expected_visibility(chunks, users.values()).items():
        principal["value"] = user_id
        assert {r[0] for r in con.execute("SELECT chunk_id FROM silver_chunks_secure")} == ids, user_id
    principal["value"] = "u_new_joiner"
    assert {r[0] for r in con.execute("SELECT chunk_id FROM silver_chunks_secure")} == {f"{bu}-public" for bu in UNITS}


def test_view_mode_leaves_the_base_table_without_a_row_filter():
    stmts = secure_view_statements("cat.ekb.silver_chunks_secure", "cat.ekb.silver_chunks", "cat.ekb.gold_acl_grants")
    assert len(stmts) == 2 and not any("SET ROW FILTER" in q for q in stmts)
    with pytest.raises(ValueError):
        secure_view_sql("v; DROP VIEW x", "cat.ekb.silver_chunks", "cat.ekb.g")


def test_users_from_rows_matches_the_csv_loader_and_rejects_duplicates():
    import csv
    with ENTITLEMENTS.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert users_from_rows(rows) == load_entitlements(ENTITLEMENTS)
    with pytest.raises(ValueError, match="duplicate"):
        users_from_rows(rows + rows[:1])
