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
