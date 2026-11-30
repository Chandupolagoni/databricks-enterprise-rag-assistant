import re
from types import SimpleNamespace

import pytest

from ekb.assistant import KnowledgeAssistant
from ekb.guardrails import mask_pii
from ekb.llm import EchoLLM
from ekb.pii_detectors import (
    CompositePIIMasker,
    PIISpan,
    PresidioDetector,
    RegexDetector,
    build_masker,
    merge_spans,
)
from ekb.rerank import LexicalReranker
from ekb.retrieval import LocalHybridRetriever


class FakeAnalyzer:
    """Stand-in for presidio_analyzer.AnalyzerEngine: gazetteer 'NER' with fixed scores."""

    def __init__(self, entities: dict[str, tuple[str, float]]):
        self.entities = entities          # surface -> (entity_type, score)
        self.calls = []

    def analyze(self, text, language, entities=None, score_threshold=None):
        self.calls.append({"language": language, "entities": entities, "score_threshold": score_threshold})
        out = []
        for surface, (etype, score) in self.entities.items():
            for m in re.finditer(re.escape(surface), text):
                out.append(SimpleNamespace(entity_type=etype, start=m.start(), end=m.end(), score=score))
        return out


class BrokenAnalyzer:
    def analyze(self, **_):
        raise RuntimeError("spaCy model not loaded")


NER = FakeAnalyzer({
    "Jane Doe": ("PERSON", 0.85),
    "42 Harbour Lane, Springfield": ("LOCATION", 0.8),
    "Meridian Trust": ("ORGANIZATION", 0.9),       # not in the entity map -> ignored
    "Chief Compliance Officer": ("PERSON", 0.7),   # NER misfire on a job title -> allow-listed
    "Tom": ("PERSON", 0.4),                         # below threshold
    "within 30 days": ("DATE_TIME", 0.95),          # dates stay readable
    "123-45-6789": ("US_SSN", 0.85),                # overlaps the regex hit
})
TEXT = ("Escalate to the Chief Compliance Officer at Meridian Trust within 30 days. Example record: client "
        "Jane Doe of 42 Harbour Lane, Springfield, SSN 123-45-6789, ask Tom.")


def presidio_masker(analyzer=NER):
    return CompositePIIMasker([RegexDetector(), PresidioDetector(analyzer=analyzer)])


def test_regex_detector_matches_mask_pii_on_structured_pii():
    text = "Client SSN 123-45-6789, email jane.doe@example.com, phone 555-0199, card 4111 1111 1111 1111."
    assert CompositePIIMasker()(text).text == mask_pii(text).text


def test_presidio_adds_free_text_pii_that_regex_misses():
    assert "Jane Doe" in mask_pii(TEXT).text                     # the gap this detector closes
    red = presidio_masker()(TEXT)
    assert "Jane Doe" not in red.text and "Harbour Lane" not in red.text
    assert "[PERSON]" in red.text and "[LOCATION]" in red.text
    assert red.findings == {"PERSON": 1, "LOCATION": 1, "SSN": 1}  # overlapping SSN counted once
    assert not red.errors


def test_allow_list_threshold_and_entity_map_keep_policy_text_readable():
    red = presidio_masker()(TEXT)
    for kept in ("Chief Compliance Officer", "Meridian Trust", "within 30 days", "ask Tom"):
        assert kept in red.text
    call = NER.calls[-1]
    assert "DATE_TIME" not in call["entities"] and call["score_threshold"] == 0.6


def test_regex_label_wins_on_overlap():
    merged = merge_spans([PIISpan("PERSON", 5, 20, 0.99, "presidio"), PIISpan("ACCOUNT_NUMBER", 10, 25)])
    assert merged == [PIISpan("ACCOUNT_NUMBER", 5, 25, 1.0, "regex")]
    assert merge_spans([PIISpan("EMAIL", 0, 4), PIISpan("PHONE", 4, 8)]) == [
        PIISpan("EMAIL", 0, 4), PIISpan("PHONE", 4, 8)]           # adjacent, not overlapping


def test_broken_presidio_falls_back_to_regex_not_to_nothing():
    red = presidio_masker(BrokenAnalyzer())(TEXT)
    assert "[SSN]" in red.text and red.errors == ["presidio:RuntimeError"]


def test_build_masker_without_presidio_needs_no_dependency():
    masker = build_masker()
    assert [d.name for d in masker.detectors] == ["regex"]
    assert [d.name for d in build_masker(use_presidio=True, analyzer=NER).detectors] == ["regex", "presidio"]


@pytest.mark.parametrize("masker_factory, name_leaks", [(lambda: None, True), (presidio_masker, False)])
def test_assistant_uses_injected_masker(chunks, users, masker_factory, name_leaks):
    llm = EchoLLM()
    KnowledgeAssistant(LocalHybridRetriever(chunks), LexicalReranker(), llm, pii_masker=masker_factory()).ask(
        "What is the account opening service level for wealth client onboarding?", users["u_wm_advisor"])
    prompt = llm.last_messages[-1]["content"]
    assert "123-45-6789" not in prompt
    assert ("Jane Doe" in prompt) is name_leaks
