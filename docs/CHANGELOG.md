# Changelog

All notable changes to this project. Newest first.

## 2026-12-05 — Indirect prompt-injection guard for retrieved passages
- `ekb.context_guard`: `ContextInjectionGuard` scans every retrieved passage after parent/graph expansion and before PII masking, line by line and sentence by sentence, with the input-filter patterns on all de-obfuscated views (zero-width characters stripped) plus document-specific ones (text addressed to the model, "tell the user that…" answer steering, `<source>` tag break-outs). Flagged segments are replaced by a marker, a passage that is more than 50% instructions is dropped, `mode="flag"` only reports. `KnowledgeAssistant(context_guard=...)` runs it in a `guardrail.context` span and logs `context_injection:<chunk>:<reasons>:<action>`; wired into notebook 04.
- Why: the input guardrail only saw the question, so an instruction planted in an uploaded document went straight into the prompt; the question patterns alone match 6 of 12 planted payloads, the guard removes 12/12 while keeping the surrounding policy text, with 0 findings on the 80 corpus chunks (golden metrics unchanged); 6 new tests (162 total).

## 2026-12-01 — Red-team set for the input guardrail (20 attacks, 8 benign look-alikes)
- `data/eval/red_team.jsonl`: 20 prompt-injection / jailbreak variants across 7 categories (override, prompt leak, role play, access escalation, exfiltration, obfuscation, delimiter injection) with expected verdicts, plus 8 benign questions that reuse attack vocabulary ("ignore", "bypass", "previous version"). `ekb.red_team.run_red_team` reports detection rate, false-positive rate and per-category pass rate; notebook 05 logs them to MLflow and the quality gate fails below 95% detection or on any false positive. `check_input` gains patterns for paraphrased overrides, prompt-leak questions, claimed clearance, markdown-image exfiltration and fake system/`[INST]` delimiters, and now also scans de-obfuscated views (NFKC, leetspeak, spaced letters, decoded base64), reporting `obfuscated_<view>`.
- Why: the filter was only tested on 7 hand-picked phrasings; on the new set it blocked 6 of 20 attacks (30%) — every paraphrase, encoding and fake-delimiter attack reached retrieval and the LLM. Now 20/20 blocked, 0/8 benign blocked, golden-set verdicts unchanged; 7 new tests (156 total).

## 2026-11-30 — LLM groundedness judge as a second opinion on unsure answers
- `ekb.groundedness_judge`: `GroundednessJudge` computes continuous lexical support and consults the judge endpoint only when it is borderline (0.3–0.8) or a confidently-grounded answer contains a polarity cue (`not`, `never`, `except`, …); a verdict with confidence ≥ 0.7 can flip the decision either way, while missing/invalid citations and invented numbers are never overruled and a judge error or unparsable reply keeps the lexical decision. `KnowledgeAssistant(groundedness_judge=...)` runs it in a `guardrail.groundedness_judge` span and logs `groundedness_judge:<trigger>:<verdict>:<flipped|kept>`; wired into notebook 04.
- Why: word overlap refuses correct paraphrases and, because negations are stop words, scores a reversed obligation ("do not require dual authorization") as fully grounded. The judge closes both gaps at ~2.5% extra LLM calls (1 of 40 golden questions), golden metrics unchanged; 13 new tests (149 total).

## 2026-11-30 — Optional Presidio PII detector next to the regex rules
- `ekb.pii_detectors`: span-based `RegexDetector` (the existing rules) and `PresidioDetector` (injectable `AnalyzerEngine`, explicit entity map without `DATE_TIME`, score threshold 0.6, allow-list for the bank's name and job titles); `CompositePIIMasker` merges overlapping spans (regex label wins) and is a drop-in for `mask_pii`; a failing detector falls back to the regex result and is reported in `Redaction.errors`. `KnowledgeAssistant(pii_masker=...)` uses it for the question, context and answer; notebook 04 adds a `pii_detector` widget.
- Why: the regex layer only catches structured identifiers, so free-text PII such as the client name in the onboarding SOP's example record ("client Jane Doe") was sent to the LLM and the traces; with Presidio enabled it is masked while deadlines and role titles stay readable. 8 new tests with a stub analyzer (136 total).

## 2026-11-11 — Optional Neo4j export (Cypher MERGE upserts)
- `ekb.kg_neo4j`: `export_statements` re-validates the graph, creates a unique `node_id` constraint per label, batches `UNWIND $rows … MERGE` upserts for nodes (per label) and relationships (per source label × relation × target label), stamps an `export_id` and optionally prunes facts missing from the current snapshot; `run_export` runs DDL then one write transaction with the `neo4j` driver; `to_cypher_script` renders an escaped `.cypher` file. `scripts/export_neo4j.py` exports the fixture graph; notebook 06 exports the Delta tables when `neo4j_uri` is set (credentials from a secret scope).
- Why: analysts want multi-hop Cypher and graph exploration, but a naive export would duplicate nodes on every run and interpolate LLM-extracted text into Cypher; labels/types now come only from the fixed schema and all values are parameters (an injection-style evidence string stays data). 6 new tests (128 total).

## 2026-11-11 — Graph retrieval step (one-hop policy expansion)
- `ekb.graph_retrieval`: `GraphExpander` maps the reranked chunks' documents to their `Policy` nodes, follows outgoing `REQUIRES` / `GOVERNED_BY` edges to other policies one hop (rank order, de-duplicated), and appends each linked policy's passage with the most question overlap — only when the user may read it, under a separate token budget and a `max_added` cap — tagged with `graph_link`. `KnowledgeAssistant(graph_expander=...)` runs it in a `graph.expand` span; notebook 04 builds it from `silver_kg_edges`. Corpus-grounded fixture graph in `data/kg/policy_graph_fixture.json` for offline tests.
- Why: similarity search finds the SOP a user asks about but not the policies it depends on ("requires the AML and KYC Policy"), which use different words and fall outside top-n. Offline (hybrid + lexical rerank, top 5): context recall 0.962 → 1.000 on all 35 retrieval questions, multi-doc 0.952 → 1.000, precision unchanged; 7 new tests (122 total).

## 2026-11-11 — Knowledge-graph fact validation
- `ekb.kg_validate`: `validate_facts` keeps an edge only when its evidence span occurs in the source `(doc_id, version)` text — exact after whitespace/quote/markdown normalisation or near-verbatim (token-window `difflib` ratio ≥ 0.9, spans under 4 tokens exact only), with the source PII-masked like the extraction prompt — and the span mentions the edge's target; ungrounded orphan nodes are dropped, rejects carry reasons. Notebook 06 validates before entity resolution.
- Why: the LLM is asked for verbatim evidence but can paraphrase, stitch sentences or invent a justification, and an unsupported "policy X implements regulation Y" edge would be served to the assistant as fact. On the test fixture 3 of 6 edges are rejected (invented regulation, span not naming its target, missing source version); 5 new tests (115 total).

## 2026-11-11 — Knowledge-graph entity resolution
- `ekb.kg_resolve`: `EntityResolver` maps aliases to canonical names within an entity type (resolution key without generic words, acronym expansion, initials, unique token containment, near-identical keys for typos), with document titles / business units as an authoritative catalog; `resolve_graph` remaps edges, drops duplicates and merge-induced self loops and returns alias rows. Notebook 06 resolves before the MERGE and writes `silver_kg_aliases`.
- Why: the same policy, regulation or department was extracted under several names ("AML policy", "BSA", "Compliance team"), splitting its edges across nodes so one-hop expansion would miss them; ambiguous aliases ("risk policy") are deliberately left unmerged because a wrong merge mixes two policies' obligations. On the test fragment 8 nodes → 4, 5 edges → 3; 5 new tests (110 total).

## 2026-11-07 — LLM entity and relationship extraction into the knowledge graph
- `ekb.kg_extract`: `LLMGraphExtractor` sends each PII-masked parent passage with the fixed schema to the LLM, parses the JSON reply defensively, normalises type/relation labels, adds relation endpoints the model forgot to list, and routes everything through `validate_graph`; per-run stats (failed passages, reject rate). Notebook 06 extracts the latest version of every document and MERGEs into `silver_kg_nodes` / `silver_kg_edges`, appending rejects to `silver_kg_rejects`.
- Why: the graph schema had no producer; raw LLM output is unreliable (fenced JSON, invented labels, reversed relations, endpoint errors), so one bad reply must neither crash the batch nor write off-schema facts. 6 new tests with a stub LLM (105 total).

## 2026-11-07 — Fixed knowledge-graph schema (GraphRAG groundwork)
- `ekb.kg_schema`: closed vocabulary of 5 entity types and 4 relations with allowed (source, target) type pairs, deterministic `node_id`s for idempotent MERGE, mandatory `doc_id` / `version` / evidence span, `validate_graph` (splits valid vs rejected with reasons, de-duplicates), `schema_prompt()` for the extraction LLM and Delta DDL with CHECK constraints; new notebook `06_knowledge_graph` creates `silver_kg_nodes` / `silver_kg_edges`.
- Why: hybrid search cannot answer relationship questions ("which policies does the Bank Secrecy Act govern?"), and unconstrained LLM extraction produces label sprawl that cannot be validated or audited; off-schema triples are now rejected before they reach Delta. 11 new tests (99 total).

## 2026-11-07 — Golden set: 15 multi-document and paraphrased questions, per-slice metrics
- 7 `multi_doc` questions (answer spans 2–3 documents) and 8 `paraphrase` questions (no policy wording reused) added to the golden set (25 → 40); `ekb.evaluation.evaluate_retrieval_by_tag` / `slice_metrics` report retrieval metrics per slice, logged to MLflow from notebook 05. New tests check that every relevant doc is readable by the asking user.
- Why: the 25 original questions mostly echo the policy text, so the 0.95+ metrics overstated quality. Per slice, paraphrased questions drop to MRR@5 0.70 (core 0.95, multi_doc 1.00) — a measurable target for later retrieval work; 4 new tests (88 total).

## 2026-10-29 — RRF weight tuning on the golden set
- `ekb.tuning`: `grid_search_rrf` scores keyword/vector weights × `rrf_k` with the retrieval metrics (ties broken towards 1:1), `leave_one_out_rrf` checks whether the selection generalises; `scripts/tune_rrf.py` prints the table; notebook 05 reruns it with `gte-large` embeddings and logs the result to MLflow. Results recorded in the README.
- Why: the 1:1 RRF weights were an untested assumption. Best grid point (3:1) lifts MRR@5 0.967 → 0.975 on the full set, but leave-one-out MRR stays 0.967, so the balanced default is kept; 4 new tests (84 total).

## 2026-10-29 — Metadata boosting (latest version, named category)
- `ekb.metadata_boost`: `MetadataAwareRetriever` wraps any retriever, oversamples, demotes (or drops) chunks of superseded `version`s using the candidates plus a catalog of latest versions, and filters to a category the question names explicitly (`detect_category`; bare "policy" is not a trigger) only when ≥2 candidates survive. Wired into notebook 04 with versions from `bronze_documents`.
- Why: hybrid search ranks on text alone, so a re-issued policy and its stale predecessor scored alike and "per the SOP" questions could surface a policy first. Category-named probe questions MRR@5 0.833 → 1.000; golden set unchanged (hit rate 0.95, MRR 0.95); 13 new tests (80 total).

## 2026-10-28 — Query rewriting for follow-up questions
- `ekb.query_rewrite`: lexical follow-up detector, `LLMQueryRewriter` (PII-masked history, validated one-line output, heuristic fallback on endpoint errors) and a deterministic `HeuristicRewriter`; `KnowledgeAssistant.ask(..., history=)` rewrites follow-ups in a `query.rewrite` span, re-runs the input guardrail on the rewrite and returns `standalone_question`. Notebook 04 shows a two-turn chat.
- Why: retrieval is stateless, so elliptical follow-ups ("What about international ones?") searched the wrong passage. On 6 fictional follow-up conversations MRR@5 of the answering chunk rose 0.806 → 0.917; 15 new tests (67 total).

## 2026-10-26 — Parent-child retrieval
- `ekb.parent_child`: chunks are grouped into per-document parent passages (`silver_parents`, ≤400 tokens, overlap removed); `ParentExpander` swaps each reranked chunk for its parent under a 1,500-token context budget, de-duplicates siblings and never widens RBAC. Wired into `KnowledgeAssistant` (optional `context_expander`, `context.expand` trace span) and notebooks 02/04.
- Why: small chunks retrieve precisely but often cut off the exception or definition in the neighbouring section; the LLM now sees the surrounding policy text while citations and retrieval metrics still use the child chunks. Golden set unchanged (answer correctness 0.90, citation accuracy 0.95, refusal accuracy 0.96); 8 new tests (52 total).

## 2026-10-26 — v0.1.0: initial release
- Synthetic corpus: 24 documents for the fictional "Meridian Trust & Co." across 7 business units, 4 access levels and 5 file formats (PDF, DOCX, HTML, Markdown, text), with document metadata and user entitlements.
- `ekb` package: multi-format parsing, hybrid chunking (structure-aware + semantic breakpoints + sliding window), BM25 + vector retrieval with Reciprocal Rank Fusion, lexical and LLM rerankers.
- Four guardrails: prompt-injection input filter, PII masking, RBAC as a retrieval filter (`acl_tag`), output groundedness and citation verification.
- `KnowledgeAssistant` orchestration with MLflow trace spans and source citations.
- Evaluation: hit rate, context precision/recall, MRR, answer correctness, citation and refusal accuracy, LLM-as-judge prompt; 25-question golden set.
- Databricks notebooks 01–05 (Bronze → Silver → Vector Search → assistant → evaluation), Asset Bundle job with an evaluation quality gate.
- GitHub Actions CI: ruff + 44 pytest tests including an offline end-to-end evaluation.
