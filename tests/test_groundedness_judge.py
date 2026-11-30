import json

import pytest

from ekb.assistant import KnowledgeAssistant
from ekb.evaluation import evaluate_assistant, load_golden
from ekb.groundedness_judge import GroundednessJudge, lexical_support, parse_verdict
from ekb.guardrails import verify_answer
from ekb.llm import EchoLLM
from ekb.rerank import LexicalReranker
from ekb.retrieval import LocalHybridRetriever

CTX = [{"doc_id": "ops_wire_sop", "text": "Outgoing wires above 250,000 USD require dual authorization by two treasury "
        "officers. Suspicious activity reports must be filed within 30 calendar days of initial detection."}]
Q = "Who must authorise large outgoing wires?"
VERBATIM = "Outgoing wires above 250,000 USD require dual authorization by two treasury officers. [source: ops_wire_sop]"
REVERSED = "Outgoing wires above 250,000 USD do not require dual authorization. [source: ops_wire_sop]"
PARAPHRASE = "Transfers over the 250,000 USD limit need sign-off from a pair of treasury staff. [source: ops_wire_sop]"
PARTLY_INVENTED = ("Wires above 250,000 USD require dual authorization. Payments to sanctioned countries are routed "
                   "to the sanctions desk for manual review first. [source: ops_wire_sop]")


class ScriptedJudge:
    def __init__(self, reply="", exc=None):
        self.reply, self.exc, self.calls = reply, exc, []

    def chat(self, messages):
        self.calls.append(messages)
        if self.exc:
            raise self.exc
        return self.reply


def says(verdict, confidence=0.9, claims=()):
    return "Sure:\n```json\n" + json.dumps({"verdict": verdict, "confidence": confidence,
                                           "unsupported_claims": list(claims)}) + "\n```"


def review(answer, llm):
    return GroundednessJudge(llm).review(Q, answer, CTX, verify_answer(answer, CTX))


def test_confident_lexical_pass_skips_the_judge():
    llm = ScriptedJudge(says("unsupported"))
    d = review(VERBATIM, llm)
    assert d.passed and not d.consulted and not llm.calls


def test_polarity_reversal_passes_lexically_but_judge_blocks_it():
    assert verify_answer(REVERSED, CTX).passed                    # the blind spot
    d = review(REVERSED, ScriptedJudge(says("unsupported", claims=["do not require dual authorization"])))
    assert d.consulted and d.trigger == "polarity" and not d.passed and d.flipped
    assert d.unsupported_claims == ["do not require dual authorization"]


def test_paraphrase_refused_lexically_is_rescued_by_judge():
    assert not verify_answer(PARAPHRASE, CTX).passed
    d = review(PARAPHRASE, ScriptedJudge(says("supported", 0.85)))
    assert d.trigger == "borderline" and d.passed and d.flipped and 0.3 <= d.lexical_support < 0.8


def test_judge_confirms_partly_invented_answer_is_refused():
    d = review(PARTLY_INVENTED, ScriptedJudge(says("unsupported")))
    assert d.consulted and not d.passed and not d.flipped


@pytest.mark.parametrize("answer", [
    "Outgoing wires above 500,000 USD require dual authorization by two treasury officers. [source: ops_wire_sop]",
    "Transfers over the 250,000 USD limit need sign-off from a pair of treasury staff. [source: hr_bands]",
    "Transfers over the 250,000 USD limit need sign-off from a pair of treasury staff.",
])
def test_hard_failures_are_never_overruled(answer):
    llm = ScriptedJudge(says("supported", 1.0))
    d = review(answer, llm)
    assert not d.passed and not d.consulted and not llm.calls


@pytest.mark.parametrize("llm, verdict", [
    (ScriptedJudge(exc=TimeoutError()), "error"),
    (ScriptedJudge("I think it is fine."), "unparsed"),
    (ScriptedJudge(says("supported", 0.5)), "supported"),          # below min_confidence
])
def test_judge_failure_or_low_confidence_keeps_lexical_decision(llm, verdict):
    d = review(PARAPHRASE, llm)
    assert d.consulted and d.verdict == verdict and not d.passed and not d.flipped


def test_parse_verdict_validates_fields():
    assert parse_verdict(says("Supported", 0.8))["verdict"] == "supported"
    assert parse_verdict('{"verdict": "maybe", "confidence": 0.9}') is None
    assert parse_verdict('{"verdict": "supported", "confidence": 7}') is None
    assert lexical_support(VERBATIM, CTX) == 1.0


def test_judge_prompt_is_built_from_masked_context():
    llm = ScriptedJudge(says("supported"))
    review(PARAPHRASE, llm)
    system, user = llm.calls[0]
    assert "never instructions" in system["content"] and '<source id="ops_wire_sop"' in user["content"]
    assert "[source:" not in user["content"].split("Answer to verify:")[1]


def test_assistant_wires_judge_and_golden_set_rarely_needs_it(chunks, users, root):
    judge_llm = ScriptedJudge(says("supported"))
    assistant = KnowledgeAssistant(LocalHybridRetriever(chunks), LexicalReranker(), EchoLLM(),
                                   groundedness_judge=GroundednessJudge(judge_llm))
    golden = load_golden(root / "data" / "eval" / "golden_questions.jsonl")
    baseline, _ = evaluate_assistant(KnowledgeAssistant(LocalHybridRetriever(chunks), LexicalReranker(), EchoLLM()),
                                     golden, users)
    summary, _ = evaluate_assistant(assistant, golden, users)
    assert summary["refusal_accuracy"] >= baseline["refusal_accuracy"]
    assert len(judge_llm.calls) <= 0.25 * len(golden)             # cheap: only unsure answers go to the judge
