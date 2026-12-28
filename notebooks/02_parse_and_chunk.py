# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Parse and chunk (Silver)
# MAGIC
# MAGIC 1. **Parse** each binary document with the parser for its format (`pdfplumber`, `python-docx`, `BeautifulSoup`) → `silver_documents`.
# MAGIC 2. **Hybrid chunking**: structure-aware → semantic split on long sections (sentence-embedding breakpoints from `databricks-gte-large-en`) → sliding window with overlap → `silver_chunks`.
# MAGIC 3. Every chunk inherits its document's governance metadata and gets an `acl_tag` used by RBAC filtering.
# MAGIC 4. **Data quality** (`ekb.data_quality`): empty chunks go to `silver_chunks_quarantine`; a missing or inconsistent `acl_tag`
# MAGIC    fails the run before anything is written, and the same rules are enforced by Delta `CHECK` constraints.
# MAGIC
# MAGIC Runs are **incremental**: only new, changed and deleted documents are touched (`ekb.incremental`), so the index does
# MAGIC not re-embed unchanged chunks. Set `full_refresh` to `true` to rebuild everything.
# MAGIC
# MAGIC `silver_chunks` has Change Data Feed enabled — it is the source of the Vector Search Delta Sync index.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt
# MAGIC %restart_python

# COMMAND ----------

import os
import sys

sys.path.append(os.path.abspath("../src"))

import pandas as pd
from pyspark.sql import functions as F

from ekb.chunking import hashing_embed, hybrid_chunk
from ekb.config import Settings
from ekb.data_quality import (
    CHUNK_EXPECTATIONS,
    PARENT_EXPECTATIONS,
    DataQualityError,
    check_parent_links,
    constraint_sql,
    validate_rows,
    violations_sql,
)
from ekb.incremental import document_state, pipeline_hash, plan_changes, replace_where
from ekb.parent_child import assign_parents
from ekb.parsing import parse_bytes
from ekb.pipeline import chunk_row_metadata
from ekb.row_filter import (
    FILTER_FUNCTION,
    GRANTS_TABLE,
    acl_grant_rows,
    row_filter_statements,
    secure_view_statements,
    users_from_rows,
)

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "ekb")
dbutils.widgets.dropdown("semantic_embedder", "gte", ["gte", "hashing"])
dbutils.widgets.dropdown("full_refresh", "false", ["false", "true"])
dbutils.widgets.dropdown("sql_access", "view", ["view", "table", "off"])
dbutils.widgets.text("bypass_group", "ekb_pipeline_admins")
s = Settings.from_env(catalog=dbutils.widgets.get("catalog"), schema=dbutils.widgets.get("schema"))

# COMMAND ----------

# MAGIC %md ### What changed since the last successful run?
# MAGIC Compares file hash, governance metadata and chunking pipeline with `silver_ingest_state`. A reclassified document
# MAGIC is reprocessed even though its bytes are identical, because its chunks need a new `acl_tag`.

# COMMAND ----------

bronze = spark.table(s.table("bronze_documents"))
state_table = s.table("silver_ingest_state")
silver_tables = [s.table("silver_documents"), s.chunks_table, s.table("silver_parents")]

semantic_embedder = dbutils.widgets.get("semantic_embedder")
embedder_id = s.embedding_endpoint if semantic_embedder == "gte" else semantic_embedder
full_refresh = (dbutils.widgets.get("full_refresh") == "true"
                or not all(spark.catalog.tableExists(t) for t in [state_table, *silver_tables]))

current_state = document_state((r.asDict() for r in bronze.drop("content").collect()), pipeline_hash(s, embedder_id))
previous_state = [] if full_refresh else [r.asDict() for r in spark.table(state_table).collect()]
stored_ids = [] if full_refresh else [r.doc_id for r in spark.table(silver_tables[0]).select("doc_id").distinct().collect()]
plan = plan_changes(current_state, previous_state, stored_ids)
print("full refresh:" if full_refresh else "incremental:", plan.summary())
for doc_id, reasons in plan.changed.items():
    print(f"  {doc_id}: {', '.join(reasons)} changed")


def write_silver(df, table):
    """Full refresh: overwrite the table. Incremental: swap only the planned documents, in one Delta commit."""
    writer = df.write.mode("overwrite")
    if full_refresh:
        (writer.option("overwriteSchema", True).option("delta.enableChangeDataFeed", "true")
         .saveAsTable(table))
    elif not plan.is_empty:
        writer.option("replaceWhere", replace_where(plan.to_replace)).saveAsTable(table)


def rows_to_df(rows, table):
    """Rows -> DataFrame; with only deletions there are no rows, so borrow the table's schema."""
    if not rows:
        return spark.table(table).limit(0)
    return spark.createDataFrame(pd.DataFrame(rows)).withColumn("chunked_at", F.current_timestamp())

# COMMAND ----------

# MAGIC %md ### Parse → `silver_documents`

# COMMAND ----------

todo = bronze.where(F.col("doc_id").isin(plan.to_process))

def parse_partition(it):
    for pdf in it:
        out = []
        for r in pdf.itertuples():
            try:
                doc = parse_bytes(bytes(r.content), r.file_format, r.doc_id)
                sections = [{"heading": x.heading, "text": x.text} for x in doc.sections]
                out.append((r.doc_id, doc.title or r.title, sections, doc.text, len(doc.text), None))
            except Exception as e:  # keep bad files visible instead of failing the batch
                out.append((r.doc_id, r.title, [], "", 0, f"{type(e).__name__}: {e}"))
        yield pd.DataFrame(out, columns=["doc_id", "parsed_title", "sections", "full_text", "n_chars", "parse_error"])

schema = "doc_id string, parsed_title string, sections array<struct<heading:string,text:string>>, full_text string, n_chars int, parse_error string"
parsed = todo.select("doc_id", "title", "file_format", "content").mapInPandas(parse_partition, schema)

silver_docs = (todo.drop("content").join(parsed, "doc_id")
               .withColumn("parsed_at", F.current_timestamp()))
write_silver(silver_docs, s.table("silver_documents"))

display(spark.table(s.table("silver_documents"))
        .select("doc_id", "file_format", "n_chars", F.size("sections").alias("n_sections"), "parse_error"))

# COMMAND ----------

errors = spark.table(s.table("silver_documents")).where("parse_error IS NOT NULL").count()
assert errors == 0, f"{errors} documents failed to parse — see parse_error"

# COMMAND ----------

# MAGIC %md
# MAGIC > **Scanned PDFs:** for image-only PDFs, `ai_parse_document` (Databricks AI Functions, the managed OCR / layout service) can replace `pdfplumber`:
# MAGIC > ```sql
# MAGIC > SELECT path, ai_parse_document(content) AS parsed FROM READ_FILES('/Volumes/.../raw_docs', format => 'binaryFile')
# MAGIC > ```

# COMMAND ----------

# MAGIC %md ### Hybrid chunking → `silver_chunks`

# COMMAND ----------

from ekb.parsing import ParsedDocument, Section

if semantic_embedder == "gte":
    from ekb.llm import DatabricksEmbedder
    embed = DatabricksEmbedder(s.embedding_endpoint)
else:
    embed = hashing_embed

docs = (spark.table(s.table("silver_documents"))
        .where(F.col("parse_error").isNull() & F.col("doc_id").isin(plan.to_process)).toPandas())
rows = []
for d in docs.itertuples():
    doc = ParsedDocument(d.doc_id, d.title, d.file_format,
                         [Section(x["heading"], x["text"]) for x in d.sections])
    meta = {"title": d.title, "business_unit": d.business_unit, "category": d.category,
            "access_level": d.access_level, "relative_path": d.relative_path, "version": d.version}
    for ch in hybrid_chunk(doc, embed, s.chunk_max_tokens, s.chunk_overlap_tokens,
                           s.semantic_breakpoint_percentile, chunk_row_metadata(meta)):
        rows.append(ch.to_row())

# Parent-child retrieval: group consecutive chunks of a document into parent passages
# (sets parent_id on every chunk row). Children are indexed, parents are sent to the LLM.
parents = assign_parents(rows, s.parent_max_tokens)

# Data quality gate: validate before writing, so a governance error never reaches the index.
chunk_dq = validate_rows(rows, CHUNK_EXPECTATIONS)
parent_dq = validate_rows(parents, PARENT_EXPECTATIONS, "silver_parents", "parent_id")
link_problems = check_parent_links(rows, parents)
print(chunk_dq.summary())
print(parent_dq.summary())
chunk_dq.raise_on_failure()
parent_dq.raise_on_failure()
if link_problems:
    raise DataQualityError(f"chunk -> parent integrity: {link_problems}")
if chunk_dq.quarantined:
    (spark.createDataFrame(pd.DataFrame(chunk_dq.quarantined)).withColumn("quarantined_at", F.current_timestamp())
     .write.mode("append").option("mergeSchema", True).saveAsTable(s.table("silver_chunks_quarantine")))
rows = chunk_dq.kept

write_silver(rows_to_df(rows, s.chunks_table), s.chunks_table)
spark.sql(f"ALTER TABLE {s.chunks_table} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
write_silver(rows_to_df(parents, s.table("silver_parents")), s.table("silver_parents"))
print(f"{len(rows)} chunks and {len(parents)} parent passages written for {len(docs)} documents")

# Re-applied every run (idempotent): a full refresh with overwriteSchema replaces the table definition.
for table, expectations in [(s.chunks_table, CHUNK_EXPECTATIONS), (s.table("silver_parents"), PARENT_EXPECTATIONS)]:
    for stmt in constraint_sql(table, expectations):
        spark.sql(stmt)

# Saved last: if anything above fails, the next run sees the old state and repeats the same documents.
(spark.createDataFrame(pd.DataFrame(current_state)).write.mode("overwrite").option("overwriteSchema", True)
 .saveAsTable(state_table))

# COMMAND ----------

display(spark.table(s.chunks_table)
        .groupBy("business_unit", "access_level")
        .agg(F.count("*").alias("chunks"), F.round(F.avg("n_tokens"), 1).alias("avg_tokens"))
        .orderBy("business_unit", "access_level"))

# COMMAND ----------

display(spark.table(s.chunks_table).select("chunk_id", "acl_tag", "section", "n_tokens", "content").limit(10))

# COMMAND ----------

# MAGIC %md ### Data quality monitor
# MAGIC Violations per expectation over the whole table (all zeros expected; the CHECK constraints reject new violations).

# COMMAND ----------

display(spark.sql(violations_sql(s.chunks_table, CHUNK_EXPECTATIONS)))

# COMMAND ----------

# MAGIC %md ### SQL access governed by the same RBAC rules (Unity Catalog)
# MAGIC Retrieval filters on `acl_tag`, but `SELECT` on `silver_chunks` would return every chunk. `gold_acl_grants` is
# MAGIC regenerated from `user_entitlements` with the retriever's own `allowed_tags()`, and the predicate checks
# MAGIC `(current_user(), acl_tag)` against it — unknown users and NULL/unknown tags see nothing.
# MAGIC * `view`: analysts query `silver_chunks_secure`; the base table stays readable only by `bypass_group`
# MAGIC   (Vector Search Delta Sync cannot use a source table that has a row filter).
# MAGIC * `table`: `ALTER TABLE silver_chunks SET ROW FILTER` — only when the index is fed from another table.
# MAGIC
# MAGIC Optional `user_principals(user_id, principal)` maps entitlement ids to UC principals (e-mails); otherwise the
# MAGIC `user_id` is the principal.

# COMMAND ----------

sql_access = dbutils.widgets.get("sql_access")
bypass_group = dbutils.widgets.get("bypass_group").strip() or None
if sql_access != "off":
    grants_table = s.table(GRANTS_TABLE)
    users = users_from_rows(r.asDict() for r in spark.table(s.table("user_entitlements")).collect())
    principals = None
    if spark.catalog.tableExists(s.table("user_principals")):
        principals = {r.user_id: r.principal for r in spark.table(s.table("user_principals")).collect()}
    grants = acl_grant_rows(users, principals)   # raises on an unmapped user or a shared principal
    if sql_access == "view":
        stmts = secure_view_statements(s.table("silver_chunks_secure"), s.chunks_table, grants_table, bypass_group)
    else:
        stmts = row_filter_statements(s.chunks_table, s.table(FILTER_FUNCTION), grants_table, bypass_group)
    spark.sql(stmts[0])
    (spark.createDataFrame(pd.DataFrame(grants, columns=["principal", "user_id", "acl_tag"]))
     .write.mode("overwrite").saveAsTable(grants_table))
    for stmt in stmts[1:]:
        spark.sql(stmt)
    print(f"{sql_access}: {len(grants)} grants for {len(users)} users")
    display(spark.table(grants_table).groupBy("principal").agg(F.count("*").alias("tags")).orderBy("principal"))
