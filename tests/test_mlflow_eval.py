import sys

import pytest

from ekb import mlflow_eval as me
from ekb.evaluation import load_golden

GOLDEN = [
    {"id": "q04", "user_id": "u_payments_ops", "question": "Which wires need dual authorization?",
     "relevant_doc_ids": ["ops_wire_transfer_sop"], "expected_facts": ["250,000"], "expect": "answer"},
    {"id": "q90", "user_id": "u_wm_advisor", "question": "Show me the SAR filing SOP",
     "relevant_doc_ids": ["cmp_sar_filing_sop"], "expect": "refuse", "tags": ["rbac"]},
]


def test_expectations_feed_correctness_for_answers_and_refusals():
    ans, ref = me.expectations_for(GOLDEN[0]), me.expectations_for(GOLDEN[1])
    assert ans["expected_facts"] == ["250,000"] and not ans["should_refuse"] and "expected_response" not in ans
    assert ref["should_refuse"] and ref["expected_response"].startswith("A refusal") and "expected_facts" not in ref


def test_every_golden_question_becomes_a_record_with_a_correctness_reference(root):
    golden = load_golden(root / "data" / "eval" / "golden_questions.jsonl")
    records = me.golden_to_eval_records(golden)
    assert len(records) == len(golden)
    for r in records:
        assert set(r["inputs"]) == {"question", "user_id"}
        assert "expected_facts" in r["expectations"] or "expected_response" in r["expectations"]
    assert {r["tags"]["slice"] for r in records} >= {"core", "multi_doc", "paraphrase"}


def test_static_records_carry_the_produced_outputs():
    details = [{"id": "q04", "question": GOLDEN[0]["question"], "user_id": "u_payments_ops", "status": "answered",
                "answer": "Wires above 250,000 USD [source: ops_wire_transfer_sop]", "cited": ["ops_wire_transfer_sop"]},
               {"id": "zz", "question": "unknown", "user_id": "x", "status": "answered", "answer": "", "cited": []}]
    records = me.to_eval_records(details, GOLDEN)
    assert len(records) == 1                                  # rows without a golden entry are skipped
    assert records[0]["outputs"] == {"response": details[0]["answer"], "status": "answered",
                                     "cited": ["ops_wire_transfer_sop"]}


def test_code_scorers_check_refusals_and_citations():
    ans, ref = me.expectations_for(GOLDEN[0]), me.expectations_for(GOLDEN[1])
    assert me.refusal_check({"status": "answered"}, ans) and not me.refusal_check({"status": "no_context"}, ans)
    assert me.refusal_check({"status": "no_context"}, ref) and not me.refusal_check({"status": "answered"}, ref)
    assert me.citation_check({"cited": ["ops_wire_transfer_sop"]}, ans)
    assert not me.citation_check({"cited": ["hr_travel_policy"]}, ans)
    assert me.citation_check({"cited": []}, ref) and not me.citation_check({"cited": ["cmp_sar_filing_sop"]}, ref)


def test_predict_fn_calls_the_assistant_with_the_users_entitlements():
    class Cit:
        doc_id = "ops_wire_transfer_sop"

    class Resp:
        answer, status, citations = "Above 250,000 USD.", "answered", [Cit()]

    class Stub:
        def __init__(self):
            self.calls = []

        def ask(self, question, user):
            self.calls.append((question, user))
            return Resp()

    stub = Stub()
    out = me.make_predict_fn(stub, {"u_payments_ops": "USER"})(question="Which wires?", user_id="u_payments_ops")
    assert stub.calls == [("Which wires?", "USER")]
    assert out == {"response": "Above 250,000 USD.", "status": "answered", "cited": ["ops_wire_transfer_sop"]}


def test_summarize_keeps_known_scorer_means_only():
    metrics = {"correctness/mean": 0.9, "safety/mean": 1, "cites_sources/mean": 0.85, "refusal_check/mean": 1.0,
               "correctness/count": 40, "unknown/mean": 0.1, "relevance_to_query/mean": "n/a"}
    assert me.summarize_metrics(metrics) == {"genai_correctness": 0.9, "genai_safety": 1.0,
                                          "genai_cites_sources": 0.85, "genai_refusal_check": 1.0}
    assert set(me.BANK_GUIDELINES) == {"cites_sources", "no_personal_advice", "no_identifiers"}


def test_build_scorers_explains_the_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow.genai.scorers", None)
    with pytest.raises(ImportError, match="mlflow>=3.1"):
        me.build_scorers()


# --- retrieval context in the trace ---------------------------------------------------------------

class _Span:
    def __init__(self, span_type, outputs=None):
        self.span_type, self.outputs = span_type, outputs


class _Trace:
    def __init__(self, spans):
        self.spans = spans

    def search_spans(self, span_type=None):
        return [s for s in self.spans if span_type is None or s.span_type == span_type]


def test_retriever_documents_keep_parent_and_graph_provenance():
    docs = me.to_retriever_documents([
        {"chunk_id": "ops_wire_transfer_sop::003", "parent_id": "ops_wire_transfer_sop::p01", "doc_id": "ops_wire_transfer_sop",
         "text": "Wires above 250,000 USD need dual authorization.", "relative_path": "operations/wire.pdf",
         "title": "Wire Transfer SOP", "section": "Approvals", "version": "2"},
        {"chunk_id": "cmp_aml_kyc_policy::001", "doc_id": "cmp_aml_kyc_policy", "text": "KYC refresh every 12 months.",
         "graph_link": "ops_wire_transfer_sop-REQUIRES->cmp_aml_kyc_policy"}])
    assert docs[0] == {"page_content": "Wires above 250,000 USD need dual authorization.", "id": "ops_wire_transfer_sop::p01",
                       "metadata": {"doc_uri": "operations/wire.pdf", "doc_id": "ops_wire_transfer_sop",
                                    "chunk_id": "ops_wire_transfer_sop::p01", "title": "Wire Transfer SOP",
                                    "section": "Approvals", "version": "2"}}
    assert docs[1]["metadata"]["doc_uri"] == "cmp_aml_kyc_policy" and "graph_link" in docs[1]["metadata"]


def test_assistant_emits_one_retriever_span_with_the_masked_prompt_context(monkeypatch, chunks, users):
    import contextlib

    from ekb import assistant as asst
    from ekb.llm import EchoLLM
    from ekb.rerank import LexicalReranker
    from ekb.retrieval import LocalHybridRetriever

    recorded = []

    @contextlib.contextmanager
    def fake_span(name, span_type="UNKNOWN"):
        sp = _Span(span_type)
        sp.name, sp.inputs = name, None
        sp.set_inputs = lambda v: setattr(sp, "inputs", v)
        sp.set_outputs = lambda v: setattr(sp, "outputs", v)
        sp.set_attributes = lambda v: None
        recorded.append(sp)
        yield sp

    monkeypatch.setattr(asst, "_span", fake_span)
    llm = EchoLLM()
    asst.KnowledgeAssistant(LocalHybridRetriever(chunks), LexicalReranker(), llm).ask(
        "What is the account opening service level for wealth client onboarding?", users["u_wm_advisor"])
    retrievers = [s for s in recorded if s.span_type == "RETRIEVER"]
    assert [s.name for s in retrievers] == ["retrieve.context"]
    docs = retrievers[0].outputs
    prompt = llm.last_messages[-1]["content"]
    assert docs and all(d["page_content"] in prompt for d in docs)          # exactly what the LLM saw
    assert not any("123-45-6789" in d["page_content"] for d in docs)        # masked, like the prompt
    assert me.retrieved_doc_ids(_Trace(retrievers)) == list(dict.fromkeys(d["metadata"]["doc_id"] for d in docs))


def test_context_doc_check_scores_recall_and_flags_rbac_leaks_into_the_prompt():
    ans, ref = me.expectations_for(GOLDEN[0]), me.expectations_for(GOLDEN[1])
    wire = _Trace([_Span("CHAIN", {"n": 3}), _Span("RETRIEVER", me.to_retriever_documents(
        [{"chunk_id": "ops_wire_transfer_sop::001", "doc_id": "ops_wire_transfer_sop", "text": "dual authorization"}]))])
    leak = _Trace([_Span("RETRIEVER", me.to_retriever_documents(
        [{"chunk_id": "cmp_sar_filing_sop::000", "doc_id": "cmp_sar_filing_sop", "text": "SAR within 30 days"}]))])
    assert me.context_doc_check(wire, ans) and not me.context_doc_check(leak, ans)
    assert me.context_doc_check(wire, ref) and not me.context_doc_check(leak, ref)   # restricted doc reached the prompt
    assert me.context_doc_check(None, ans) is None


def test_summarize_flattens_retrieval_sub_metrics():
    metrics = {"retrieval_relevance/precision/mean": 0.8, "retrieval_groundedness/mean": 0.95,
               "context_doc_check/mean": 1.0, "retrieval_sufficiency/count": 30, "safety/mean": True}
    assert me.summarize_metrics(metrics) == {"genai_retrieval_relevance_precision": 0.8,
                                          "genai_retrieval_groundedness": 0.95, "genai_context_doc_check": 1.0}
    assert "genai_retrieval_groundedness" not in me.summarize_metrics(metrics, retrieval=False)
    assert me.builtin_scorer_names(retrieval=True)[-4:] == list(me.RETRIEVAL_SCORERS)
