# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · Package the assistant as an MLflow pyfunc chat model and register it in Unity Catalog
# MAGIC
# MAGIC * The model speaks the **chat-completions schema** (`messages` in, `choices` + `custom_outputs` out), so
# MAGIC   AI Playground, the OpenAI SDK and the Databricks App can call the serving endpoint unchanged.
# MAGIC * **Who** is asking comes from `custom_inputs.user_id`, set by the authenticated front end; **what they may
# MAGIC   read** is looked up server-side in the `user_entitlements` snapshot logged with the model. Client-supplied
# MAGIC   `clearance` / `business_units` and client `system` messages are ignored and recorded as guardrail events.
# MAGIC * `resources=` declares the Vector Search index and LLM endpoint so Model Serving issues short-lived
# MAGIC   credentials for them (automatic authentication passthrough) — no tokens in the model.
# MAGIC * The version is registered as `<catalog>.<schema>.ekb_assistant` and gets the alias `challenger`;
# MAGIC   promote it to `champion` after the quality gate in `05` passes.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt
# MAGIC %restart_python

# COMMAND ----------

import json
import os
import sys
import tempfile

sys.path.append(os.path.abspath("../src"))

import mlflow
from mlflow.models.resources import DatabricksServingEndpoint, DatabricksVectorSearchIndex

from ekb.config import Settings
from ekb.serving import INPUT_EXAMPLE, ServingChatModel, load_user_directory, make_pyfunc_model, build_databricks_assistant

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "ekb")
dbutils.widgets.text("llm_endpoint", "databricks-meta-llama-3-3-70b-instruct")
s = Settings.from_env(catalog=dbutils.widgets.get("catalog"), schema=dbutils.widgets.get("schema"),
                      llm_endpoint=dbutils.widgets.get("llm_endpoint"))
model_name = s.table("ekb_assistant")

user_name = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user_name}/ekb-assistant")
mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------

# MAGIC %md ### Snapshot the artifacts the serving container needs (it has no Spark)

# COMMAND ----------

art_dir = tempfile.mkdtemp()
parents_path = os.path.join(art_dir, "parents.json")
ents_path = os.path.join(art_dir, "user_entitlements.csv")

parents = [r.asDict() for r in spark.table(s.table("silver_parents")).drop("chunked_at").collect()]
with open(parents_path, "w", encoding="utf-8") as f:
    json.dump(parents, f, default=str)
(spark.table(s.table("user_entitlements")).toPandas()
      .fillna("")[["user_id", "display_name", "business_units", "clearance", "roles"]]
      .to_csv(ents_path, index=False))
artifacts = {"parents": parents_path, "entitlements": ents_path}

# Smoke test the exact request handler that will be served, before logging it.
handler = ServingChatModel(build_databricks_assistant(s, parents_path), load_user_directory(ents_path), model_name)
print(json.dumps(handler.chat(INPUT_EXAMPLE)["custom_outputs"], indent=2))

# COMMAND ----------

# MAGIC %md ### Log, register and alias

# COMMAND ----------

overrides = {"catalog": s.catalog, "schema": s.schema, "llm_endpoint": s.llm_endpoint}
with mlflow.start_run(run_name="register_ekb_assistant") as run:
    info = mlflow.pyfunc.log_model(
        name="ekb_assistant",
        python_model=make_pyfunc_model(overrides, model_name=model_name),
        artifacts=artifacts,
        code_paths=["../src/ekb"],
        pip_requirements="../requirements.txt",
        input_example=INPUT_EXAMPLE,
        resources=[DatabricksVectorSearchIndex(index_name=s.vs_index),
                   DatabricksServingEndpoint(endpoint_name=s.llm_endpoint)],
        registered_model_name=model_name,
    )
    mlflow.log_params({"llm_endpoint": s.llm_endpoint, "vs_index": s.vs_index, "n_parents": len(parents)})

client = mlflow.MlflowClient()
version = info.registered_model_version
client.set_registered_model_alias(model_name, "challenger", version)
print(f"registered {model_name} v{version} as @challenger")

# COMMAND ----------

# MAGIC %md ### Reload from Unity Catalog and score like the endpoint will

# COMMAND ----------

loaded = mlflow.pyfunc.load_model(f"models:/{model_name}@challenger")
out = loaded.predict(INPUT_EXAMPLE)
print(out["choices"][0]["message"]["content"])
print(out["custom_outputs"]["status"], [c["doc_id"] for c in out["custom_outputs"]["citations"]])

# A body that claims its own clearance gets the caller's real entitlements, not the claimed ones.
spoof = {"messages": [{"role": "user", "content": "What is the clawback period for material risk takers?"}],
         "custom_inputs": {"user_id": "u_engineer", "clearance": "restricted", "business_units": ["hr"]}}
print(loaded.predict(spoof)["custom_outputs"]["guardrail_events"])
