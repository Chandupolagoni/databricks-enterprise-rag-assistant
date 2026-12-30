# 🏦 Enterprise Knowledge Assistant on Databricks

### Ask any policy, SOP or compliance question. Get a grounded answer, with its source — only from documents you're allowed to see.

A governed **RAG (Retrieval-Augmented Generation)** assistant for a financial-services firm, built end to end on **Databricks**: multi-format document parsing, hybrid chunking, hybrid (keyword + semantic) retrieval with reranking, four layers of guardrails, RAG evaluation and MLflow tracing.

![Databricks](https://img.shields.io/badge/Databricks-Mosaic%20AI-FF3621?logo=databricks&logoColor=white)
![Python](https://img.shields.io/badge/Python-PySpark-3776AB?logo=python&logoColor=white)
![Delta Lake](https://img.shields.io/badge/Delta%20Lake-Bronze%20%E2%86%92%20Silver%20%E2%86%92%20Gold-00ADD4)
![Vector Search](https://img.shields.io/badge/Vector%20Search-Hybrid%20(BM25%20%2B%20ANN)-1B3139)
![MLflow](https://img.shields.io/badge/MLflow-Tracing%20%2B%20Eval-0194E2?logo=mlflow&logoColor=white)
![CI](https://github.com/Chandupolagoni/databricks-enterprise-rag-assistant/actions/workflows/ci.yml/badge.svg)

---

## 📌 Quick links
[Problem](#-the-problem) · [Architecture](#%EF%B8%8F-architecture) · [Guardrails](#%EF%B8%8F-four-layers-of-guardrails) · [Evaluation](#-evaluation) · [Run it](#-run-it-yourself) · [Roadmap](ROADMAP.md) · [Design decisions](docs/design-decisions.md)

---

## 🎯 The problem

A bank with many business units (compliance, operations, wealth management, asset servicing, risk, HR, technology) has a huge body of internal documents — SOPs, financial policies, complaints manuals, knowledge-base articles — spread across PDF, Word and HTML. Employees waste time searching them, and a generic chatbot is not acceptable because:

* answers must be **traceable** to a source document,
* employees must only see documents their **role and department** entitle them to,
* **PII** must never be sent to a model,
* the assistant must **not hallucinate** thresholds, deadlines or regulatory rules,
* it must resist **prompt injection**.

## 💡 The solution

| | Capability | How |
|---|---|---|
| 📄 | **Multi-format parsing** | `pdfplumber` / `pypdf`, `python-docx`, `BeautifulSoup`; `ai_parse_document` for scanned PDFs |
| ✂️ | **Hybrid chunking** | structure-aware → semantic breakpoints (sentence embeddings) → sliding window with overlap |
| 🔎 | **Hybrid retrieval** | Mosaic AI Vector Search `HYBRID` (BM25 + ANN); local BM25 + vector with Reciprocal Rank Fusion |
| 🥇 | **Reranking** | LLM listwise reranker (Foundation Model API); lexical reranker for CI |
| 💬 | **Follow-up query rewriting** | conversation history → standalone question (LLM rewrite, PII-masked history, heuristic fallback, re-checked by the input guardrail); follow-up MRR@5 0.81 → 0.92 |
| 🏷️ | **Metadata boosting** | superseded document versions are demoted behind current ones; a category named in the question ("per the SOP", "KB article") filters candidates with a safe fallback; category-named MRR@5 0.83 → 1.00 |
| 🧩 | **Parent-child retrieval** | search small chunks for precision, send their parent passage (`silver_parents`) to the LLM under a token budget |
| 🕸️ | **Graph expansion (GraphRAG)** | follow `REQUIRES` / `GOVERNED_BY` one hop from the retrieved policies in the validated knowledge graph and add the linked policies' best passage (RBAC-checked, capped); context recall@5 0.962 → 1.000 (multi-doc 0.952 → 1.000) |
| ✅ | **Silver data quality** | expectations on `silver_chunks` / `silver_parents`: empty chunks quarantined; missing or inconsistent `acl_tag` fails the run before writing; same rules enforced as Delta `CHECK` constraints |
| 🛡️ | **4 guardrails** | input filtration · PII masking · RBAC metadata filtering · output groundedness verification |
| 📎 | **Citations** | every answer lists doc id, title, section and file path |
| 📊 | **Evaluation** | hit rate, context precision/recall, MRR, answer correctness, refusal accuracy, LLM-as-judge, RAGAS faithfulness / context precision / context recall, `mlflow.genai.evaluate` built-in answer + retrieval scorers + bank guidelines |
| 🔭 | **Observability** | MLflow Tracing: one span per step (retrieve, rerank, LLM, guardrails) |
| ⏱️ | **Orchestration** | Databricks Asset Bundle + Job: ingest → chunk → sync index → evaluation quality gate |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingestion (Bronze → Silver)"]
        A[UC Volume<br/>PDF · DOCX · HTML · MD] --> B[bronze_documents<br/>bytes + governance metadata]
        B --> C[Parsers<br/>pdfplumber · python-docx · bs4]
        C --> D[silver_documents]
        D --> E[Hybrid chunking<br/>semantic + sliding window]
        E --> F[silver_chunks<br/>+ acl_tag · CDF on]
    end
    F -->|Delta Sync<br/>GTE embeddings| G[(Vector Search index)]

    subgraph Serve["Request path"]
        Q[Question + user] --> G1{{1 · Input guardrail}}
        G1 --> R[Hybrid search<br/>BM25 + ANN]
        U[(user_entitlements)] -->|3 · RBAC filter| R
        G --> R
        R --> RR[LLM rerank]
        RR --> P{{2 · PII masking}}
        P --> L[LLM<br/>Foundation Model API]
        L --> V{{4 · Groundedness +<br/>citation check}}
        V --> ANS[Answer + citations<br/>or refusal]
    end

    Serve -. spans .-> T[MLflow Tracing]
    ANS -. golden set .-> EV[05 Evaluation → gold_eval_results]
```

**In simple words**
1. Documents land in a Unity Catalog **volume** and are picked up by **Auto Loader** (`cloudFiles`, only new or overwritten files) as bytes, with their business unit, category and access level, into `bronze_documents`; a file without a metadata row is quarantined in `bronze_quarantine` instead of bypassing RBAC (`autoloader.py`).
2. Each format is parsed into sections → `silver_documents`. Only documents whose bytes, governance metadata or chunking pipeline changed since the last run are reprocessed (`incremental.py`), so the index re-embeds just those.
3. Sections are cut into **chunks** (semantic + sliding window). Every chunk carries an `acl_tag` like `compliance:confidential`; SQL users read chunks through `silver_chunks_secure` (or a UC row filter), which applies the same entitlements (`row_filter.py`).
4. A **Vector Search Delta Sync index** embeds the chunks with `databricks-gte-large-en` and stays in sync through Change Data Feed.
5. A question passes the input guardrail, is searched with **hybrid search filtered to the user's entitlements**, reranked, PII-masked, answered by the LLM, then verified for groundedness before it is returned with citations.

---

## 🛡️ Four layers of guardrails

| # | Guardrail | Where | What it does |
|---|---|---|---|
| 1 | **Input filtration** | `guardrails.check_input` | Blocks prompt injection / jailbreak patterns (override instructions, reveal system prompt, role hijack, bypass access control, exfiltration, fake system delimiters, encoded payloads), also on de-obfuscated views (leetspeak, spaced letters, base64); red-team set: 20/20 attacks blocked, 0/8 benign look-alikes blocked |; `context_guard` applies the same patterns plus document-specific ones (text addressed to the model, answer steering, `<source>` break-outs) to every retrieved passage — 12/12 planted indirect injections removed, 0 findings on the 80 corpus chunks
| 2 | **PII masking** | `guardrails.mask_pii` | Redacts SSN, card numbers (Luhn-checked), email, phone, IBAN, account numbers, DOB in the question, the retrieved context and the answer — the LLM never sees raw PII; optional Presidio NER (`pii_detectors`) adds names and addresses |
| 3 | **RBAC** | `rbac.UserContext` | User entitlements (business units + clearance) become a Vector Search **filter**, so unauthorized chunks are never retrieved; re-checked after retrieval as defence in depth |
| 4 | **Output verification** | `guardrails.verify_answer` | Scores groundedness (every number must exist in the context; content-word support per sentence), rejects citations to documents that were not retrieved, and returns a refusal instead of an ungrounded answer; an LLM judge (`groundedness_judge`) gives a second opinion on borderline or negated answers (~2.5% of requests) |

Every request, refusals included, is written to the append-only `gold_audit_log` Delta table (`audit.AuditLogger`): user, keyed HMAC hash of the question (no question or answer text), retrieved and cited document ids, guardrail events and categories, status and latency — so an access review can show which documents each user received.

Each request also records **latency per step and token cost** (`usage.RequestUsage`): `ekb.latency_ms.<step>`, `ekb.tokens.*` and `ekb.cost_usd` are set on the root trace span and returned as `AssistantResponse.usage`; the rewriter and judge are counted too when their clients are wrapped in `usage.MeteredLLM`.

Example — same question, two employees:

| User | Clearance | "What is the RTO for payments systems?" |
|---|---|---|
| `u_ops_manager` | operations · confidential | **4 hours** `[source: ops_bcp_runbook]` |
| `u_payments_ops` | operations · internal | *I don't know based on the documents you have access to.* |

---

## 📊 Evaluation

Golden set: **40 questions** in `data/eval/golden_questions.jsonl` — answerable questions with known source docs, questions the user is **not entitled** to, out-of-scope questions and prompt-injection attempts, plus two harder tagged slices: **`multi_doc`** (7 questions whose answer spans 2–3 documents) and **`paraphrase`** (8 questions that avoid the policy's own wording).

**Retriever by slice** (hybrid + lexical rerank, top 5, offline):

| Slice | n | Hit rate | Context recall | MRR |
|---|:-:|:-:|:-:|:-:|
| core | 20 | 0.95 | 0.95 | 0.95 |
| multi_doc | 7 | 1.00 | 0.95 | 1.00 |
| paraphrase | 8 | 1.00 | 1.00 | **0.70** |
| all | 35 | 0.97 | 0.96 | 0.90 |

Paraphrased questions still find the right document but rank it lower — the hashing embedder used offline cannot bridge synonyms, which is the job of `gte-large` on Databricks.

**Retriever, top 5 (offline run in CI — local BM25 + hashing embeddings, 80 chunks):**

| Mode | Hit rate | Context recall | MRR |
|---|:-:|:-:|:-:|
| Keyword (BM25) | 1.00 | 1.00 | 1.00 |
| Vector | 0.95 | 0.95 | 0.93 |
| **Hybrid (RRF)** | **1.00** | **1.00** | **0.97** |

**RRF weight tuning** (`python scripts/tune_rrf.py`, hybrid top 5, same offline setup, original 25-question set):

| w_keyword : w_vector | rrf_k | Hit rate | Precision | MRR |
|:-:|:-:|:-:|:-:|:-:|
| 3 : 1 (best on the full set) | 60 | 1.00 | 0.51 | 0.975 |
| **1 : 1 (kept)** | 60 | 1.00 | 0.51 | 0.967 |
| 1 : 2 | 60 | 1.00 | 0.52 | 0.963 |

Leave-one-out MRR of the tuning procedure is **0.967** — identical to the 1 : 1 default — so the 3 : 1 gain comes from a single golden question and does not generalise. The balanced weights stay; `05_evaluation` reruns the grid with the real `gte-large` embeddings and logs the best point and the leave-one-out MRR to MLflow.

**End to end (offline, deterministic stand-in LLM, core slice):** refusal accuracy **0.96** · citation accuracy **0.95** · groundedness **1.00**. The stand-in LLM only answers when the context repeats the question's words, so the offline generation gate runs on the core slice; the Databricks run scores all 40.

On Databricks, `05_evaluation` reruns the same set against the real Vector Search index (vector vs hybrid vs hybrid + LLM rerank), adds an **LLM-as-judge** faithfulness and relevance score and **RAGAS** metrics (claim-level faithfulness, context precision/recall scored on the chunks the LLM actually saw), logs everything to MLflow and appends to `gold_eval_results`. The job **fails** if hybrid hit rate or refusal accuracy drop below 0.85.

Slower slides show up in two Databricks SQL views (`eval_trends.py`): **`gold_eval_trend`** compares each answer-quality metric with the mean of up to five earlier runs and marks it `regressed` when it drops by more than its tolerance, and **`gold_eval_question_flips`** lists the questions broken or fixed since the previous run.

---

## 🧰 Tech stack

| Layer | Technology |
|---|---|
| Platform | Databricks (serverless; Free Edition compatible), Unity Catalog |
| Storage | UC Volume (landing), Delta Lake (Bronze / Silver / Gold), Change Data Feed |
| Processing | Python, PySpark (`mapInPandas`) |
| Parsing | pdfplumber, pypdf, python-docx, BeautifulSoup, `ai_parse_document` |
| Embeddings | `databricks-gte-large-en` |
| Retrieval | Mosaic AI Vector Search (Delta Sync, `HYBRID` query) |
| LLM | Foundation Model APIs (`databricks-meta-llama-3-3-70b-instruct` by default; configurable, e.g. Claude Sonnet) |
| Observability / eval | MLflow Tracing, MLflow runs + tables |
| Deployment | Databricks Asset Bundles, Databricks Jobs, GitHub Actions CI |

## 📁 Project structure

```
databricks-enterprise-rag-assistant/
├── src/ekb/                     # testable Python package
│   ├── parsing.py               # PDF / DOCX / HTML / MD parsers
│   ├── chunking.py              # hybrid chunking (semantic + sliding window)
│   ├── retrieval.py             # BM25, RRF fusion, local + Databricks hybrid retrievers
│   ├── rerank.py                # lexical + LLM rerankers
│   ├── autoloader.py            # Auto Loader micro-batch plan, Bronze MERGE, quarantine
│   ├── incremental.py           # change plan: new / changed / deleted documents
│   ├── data_quality.py          # Silver expectations, quarantine, Delta CHECK constraints
│   ├── row_filter.py            # UC row filter / secure view mirroring RBAC for SQL access
│   ├── parent_child.py          # small-to-big: chunk → parent passage expansion
│   ├── query_rewrite.py         # follow-up question → standalone question
│   ├── metadata_boost.py        # latest-version preference + category filter
│   ├── kg_schema.py / kg_extract.py / kg_validate.py / kg_resolve.py  # knowledge graph build
│   ├── kg_neo4j.py              # optional Neo4j export (parameterised Cypher MERGE)
│   ├── graph_retrieval.py       # one-hop graph expansion of the retrieved policies
│   ├── rbac.py                  # entitlements → acl_tag filter
│   ├── guardrails.py            # input filter, PII masking, output verification
│   ├── context_guard.py         # indirect prompt-injection guard for retrieved passages
│   ├── groundedness_judge.py    # LLM second opinion for borderline groundedness
│   ├── audit.py                 # append-only audit log rows (hashed question, doc ids, guardrail events)
│   ├── pii_detectors.py         # regex + optional Presidio PII detectors, span merging
│   ├── prompting.py             # citation-forcing prompt
│   ├── assistant.py             # orchestration + MLflow trace spans
│   ├── serving.py               # MLflow pyfunc chat model: chat schema in/out, server-side entitlements
│   ├── evaluation.py            # retriever + generation metrics, LLM judge
│   ├── ragas_metrics.py         # RAGAS faithfulness, context precision / recall
│   ├── mlflow_eval.py           # mlflow.genai.evaluate records, built-in answer/retrieval + guideline scorers
│   ├── eval_trends.py           # Databricks SQL views: metric trend vs baseline, question flips
│   ├── red_team.py              # red-team scorer: detection / false-positive rate
│   ├── tuning.py                # RRF weight grid search + leave-one-out check
│   ├── llm.py                   # Foundation Model API clients (+ test double)
│   └── pipeline.py / config.py
├── notebooks/                   # Databricks notebooks (source format)
│   ├── 01_setup_and_ingest.py   # schema, volume, bronze_documents, entitlements
│   ├── 02_parse_and_chunk.py    # silver_documents, silver_chunks
│   ├── 03_vector_index.py       # Vector Search endpoint + Delta Sync index
│   ├── 04_assistant.py          # demo: citations, RBAC, guardrails
│   ├── 05_evaluation.py         # metrics, LLM judge, MLflow, quality gate
│   ├── 06_knowledge_graph.py    # GraphRAG: extraction, validation, resolution → silver_kg_* (+ Neo4j export)
│   └── 07_register_model.py     # log the pyfunc chat model, register it in Unity Catalog (@challenger)
├── data/
│   ├── raw/<business_unit>/     # 24 synthetic docs in 5 formats
│   ├── metadata/documents.csv   # business unit, category, access level, version
│   ├── rbac/user_entitlements.csv
│   └── eval/golden_questions.jsonl   # 40 questions, tagged core / multi_doc / paraphrase
│       eval/red_team.jsonl           # 20 injection/jailbreak attacks + 8 benign look-alikes
├── tests/                       # 156 pytest tests incl. an offline end-to-end eval
├── resources/ekb_job.yml        # Databricks Job (bundle resource)
├── databricks.yml               # Databricks Asset Bundle
├── scripts/generate_corpus.py   # regenerates the sample corpus
├── scripts/export_neo4j.py      # knowledge graph → Cypher MERGE script for cypher-shell
└── docs/                        # design decisions, changelog
```

---

## 🚀 Run it yourself

**Locally (no Databricks needed):**
```bash
git clone https://github.com/Chandupolagoni/databricks-enterprise-rag-assistant.git
cd databricks-enterprise-rag-assistant
pip install -r requirements-dev.txt
pytest -q            # 52 tests, including an offline end-to-end RAG evaluation
```

**On Databricks** (a free [Databricks Free Edition](https://www.databricks.com/learn/free-edition) workspace works):
1. **Workspace → Create → Git folder**, paste this repo URL.
2. Run the notebooks in order: `01` → `02` → `03` → `04` → `05` (serverless compute).
3. Or deploy the job with the bundle:
   ```bash
   databricks bundle deploy -t dev
   databricks bundle run ekb_refresh_and_evaluate -t dev
   ```

> 💡 To use another LLM (for example a Claude Sonnet serving endpoint), set the `llm_endpoint` widget in `04`/`05` or the `EKB_LLM_ENDPOINT` environment variable.

---

## 📚 What I learned

* **Hybrid beats either alone** — exact tokens like "SR 11-7", "Fedwire" or "T+1" are where dense vectors are weakest and BM25 is strongest; RRF fuses them without score calibration.
* **RBAC belongs in the retriever, not the prompt.** Filtering at query time means unauthorized text never reaches the LLM, the citations or the traces.
* **Mask PII before generation**, not only in the output — the model, the logs and the traces all stay clean.
* **"I don't know" is a feature.** A strict prompt plus a numeric groundedness check turns hallucinations into refusals.
* **Evaluate the retriever and the generator separately** — most answer errors are retrieval errors.

## 🔮 What's next
See [ROADMAP.md](ROADMAP.md): GraphRAG over policy entities, incremental updates, an MCP tool server and multi-agent workflow, a Databricks App chat UI, Model Serving deployment and more.

---

## 👨‍💻 Author

**Chandrashekhar Polagoni** — Senior Data Engineer · Databricks · GenAI · RAG · Agentic AI

[![GitHub](https://img.shields.io/badge/GitHub-Chandupolagoni-181717?logo=github)](https://github.com/Chandupolagoni)

