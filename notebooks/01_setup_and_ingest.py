# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Setup and ingestion (Bronze)
# MAGIC
# MAGIC * Creates the Unity Catalog schema and the `raw_docs` volume (the landing zone, playing the role of an S3 bucket / ADLS container).
# MAGIC * Copies the sample corpus (PDF, Word, HTML, Markdown, text) from this Git folder into the volume.
# MAGIC * Streams new and overwritten files with **Auto Loader** (`cloudFiles`, `availableNow`) as **binary** into `bronze_documents`, joined with its governance metadata (business unit, category, access level). Files without a metadata row go to `bronze_quarantine` instead of Bronze. `ingest_mode=batch` keeps the old full reload.
# MAGIC * Loads the user entitlement table used for RBAC.
# MAGIC
# MAGIC Run on serverless compute (Databricks Free Edition works).

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt
# MAGIC %restart_python

# COMMAND ----------

import os
import shutil
import sys

sys.path.append(os.path.abspath("../src"))

from ekb.config import Settings

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "ekb")
dbutils.widgets.dropdown("ingest_mode", "autoloader", ["autoloader", "batch"])
s = Settings.from_env(catalog=dbutils.widgets.get("catalog"), schema=dbutils.widgets.get("schema"))
print(s.fq_schema, s.volume_path)

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {s.fq_schema} COMMENT 'Enterprise Knowledge Assistant'")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {s.fq_schema}.{s.volume} COMMENT 'Landing zone for raw policy documents'")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {s.fq_schema}.{s.checkpoint_volume} COMMENT 'Auto Loader schema and checkpoints'")

# COMMAND ----------

# MAGIC %md ### Land the documents in the volume
# MAGIC In production this zone is fed by the source systems (SharePoint / S3 / ADLS sync). Here we copy the repo's sample corpus.

# COMMAND ----------

repo_data = os.path.abspath("../data/raw")
for bu in sorted(os.listdir(repo_data)):
    src_dir, dst_dir = os.path.join(repo_data, bu), os.path.join(s.volume_path, bu)
    os.makedirs(dst_dir, exist_ok=True)
    for name in os.listdir(src_dir):
        shutil.copyfile(os.path.join(src_dir, name), os.path.join(dst_dir, name))
display(dbutils.fs.ls(s.volume_path))

# COMMAND ----------

# MAGIC %md ### Bronze: raw bytes + governance metadata

# COMMAND ----------

from pyspark.sql import functions as F

meta = (spark.read.option("header", True).csv(f"file:{os.path.abspath('../data/metadata/documents.csv')}")
        .withColumn("version", F.col("version").cast("int")))
ingest_mode = dbutils.widgets.get("ingest_mode")

# COMMAND ----------

# MAGIC %md #### Auto Loader (default)
# MAGIC Only files Auto Loader has not seen, or that were overwritten, are read. Each micro-batch is planned by
# MAGIC `ekb.autoloader.plan_bronze_batch` (on file names and hashes, not bytes), merged by `doc_id`, and files
# MAGIC that would bypass RBAC are quarantined. Metadata-only edits and deleted files are applied afterwards.

# COMMAND ----------

from ekb.autoloader import (autoloader_options, bronze_merge_sql, bronze_table_ddl, deleted_paths,
                            metadata_refresh_sql, plan_bronze_batch, quarantine_table_ddl, relative_path)

BRONZE, QUARANTINE = s.table("bronze_documents"), s.table("bronze_quarantine")
meta_rows = [r.asDict() for r in meta.collect()]
rel_path = F.udf(lambda p: relative_path(p, s.volume_path))


def land_batch(batch_df, batch_id):
    batch_df = (batch_df.withColumn("relative_path", rel_path("path"))
                .withColumn("content_sha256", F.sha2("content", 256)))
    files = [r.asDict() for r in batch_df.drop("content").collect()]
    existing = {r["doc_id"]: r.asDict() for r in spark.table(BRONZE).drop("content").collect()}
    plan = plan_bronze_batch(files, meta_rows, existing)
    print(f"batch {batch_id}: {plan.summary()}")
    if plan.quarantined:
        (spark.createDataFrame(plan.quarantined, "relative_path string, path string, length bigint, "
                                                 "modificationTime timestamp, reason string")
         .withColumn("detected_at", F.current_timestamp()).write.mode("append").saveAsTable(QUARANTINE))
    if plan.accepted:
        keys = spark.createDataFrame([(r["relative_path"], r["modificationTime"]) for r in plan.accepted],
                                     "relative_path string, modificationTime timestamp")
        (batch_df.join(keys, ["relative_path", "modificationTime"]).join(meta, "relative_path")
         .withColumn("ingested_at", F.current_timestamp())
         .createOrReplaceTempView("landed"))
        batch_df.sparkSession.sql(bronze_merge_sql(BRONZE, "landed"))


if ingest_mode == "autoloader":
    spark.sql(bronze_table_ddl(BRONZE))
    spark.sql(quarantine_table_ddl(QUARANTINE))
    (spark.readStream.format("cloudFiles").options(**autoloader_options(s)).load(s.volume_path)
     .writeStream.foreachBatch(land_batch)
     .option("checkpointLocation", f"{s.checkpoint_path}/bronze_documents/checkpoint")
     .trigger(availableNow=True).start().awaitTermination())

    # metadata-only edits (reclassification) and deletions produce no file event
    meta.createOrReplaceTempView("doc_metadata")
    spark.sql(metadata_refresh_sql(BRONZE, "doc_metadata"))
    listed = [relative_path(r.path, s.volume_path) for r in
              spark.read.format("binaryFile").option("recursiveFileLookup", "true").load(s.volume_path)
              .select("path").collect()]
    gone = deleted_paths([r.relative_path for r in spark.table(BRONZE).select("relative_path").collect()], listed)
    if gone:
        spark.createDataFrame([(p,) for p in gone], "relative_path string").createOrReplaceTempView("gone")
        spark.sql(f"DELETE FROM {BRONZE} WHERE relative_path IN (SELECT relative_path FROM gone)")
    print(f"{len(gone)} deleted files removed from Bronze")
    display(spark.table(QUARANTINE).orderBy(F.desc("detected_at")).limit(20))

# COMMAND ----------

# MAGIC %md #### Batch full reload (`ingest_mode=batch`)

# COMMAND ----------

if ingest_mode == "batch":
    files = (spark.read.format("binaryFile")
             .option("recursiveFileLookup", "true")
             .load(s.volume_path)
             .withColumn("relative_path", F.regexp_replace("path", f"^(dbfs:)?{s.volume_path}/", "")))

    bronze = (files.join(meta, "relative_path", "inner")
              .withColumn("content_sha256", F.sha2(F.col("content"), 256))
              .withColumn("ingested_at", F.current_timestamp())
              .select("doc_id", "title", "business_unit", "category", "access_level", "file_format", "version",
                      "relative_path", "path", "length", "modificationTime", "content_sha256", "content", "ingested_at"))

    unmatched = files.join(meta, "relative_path", "left_anti").count()
    assert unmatched == 0, f"{unmatched} files in the volume have no metadata row — they would bypass RBAC"
    (bronze.write.mode("overwrite").option("overwriteSchema", True)
     .option("delta.enableChangeDataFeed", "true")
     .saveAsTable(s.table("bronze_documents")))

# COMMAND ----------

display(spark.table(s.table("bronze_documents")).drop("content")
        .groupBy("business_unit", "file_format").count().orderBy("business_unit"))

# COMMAND ----------

# MAGIC %md ### RBAC entitlements

# COMMAND ----------

ent = spark.read.option("header", True).csv(f"file:{os.path.abspath('../data/rbac/user_entitlements.csv')}")
ent.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(s.table("user_entitlements"))
display(spark.table(s.table("user_entitlements")))
