"""Pluggable PII detectors: deterministic regex rules plus an optional Presidio NER pass.

The regex rules in ``guardrails`` catch *structured* identifiers (SSN, Luhn-valid card
numbers, IBAN, e-mail, phone, account numbers, DOB). They cannot see *free-text* PII —
a customer's name or street address inside an incident note or a KYC case summary — and
those would reach the LLM, the traces and the answer. Presidio's analyzer (spaCy NER +
recognizers) finds PERSON / LOCATION entities, so it runs as a second detector:

* both detectors return character spans; overlapping spans are merged into one mask, the
  deterministic regex label wins on overlap (Presidio only adds coverage, never weakens it);
* only an explicit entity map is used — ``DATE_TIME`` and ``NRP`` stay off by default
  because policy text is full of deadlines ("within 30 days") that must remain readable;
* an allow-list keeps institutional names (the bank, job titles) from being masked;
* if Presidio is not installed or raises, masking falls back to the regex result and
  records ``presidio:<error>`` in ``Redaction.errors`` — it never fails open to no masking.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from .guardrails import PII_PATTERNS, Redaction, _luhn_ok

# Presidio entity type -> label used in the "[LABEL]" placeholder
PRESIDIO_LABELS: dict[str, str] = {
    "PERSON": "PERSON",
    "LOCATION": "LOCATION",
    "US_SSN": "SSN",
    "CREDIT_CARD": "CREDIT_CARD",
    "EMAIL_ADDRESS": "EMAIL",
    "PHONE_NUMBER": "PHONE",
    "IBAN_CODE": "IBAN",
    "US_BANK_NUMBER": "ACCOUNT_NUMBER",
    "US_PASSPORT": "PASSPORT",
    "US_DRIVER_LICENSE": "DRIVER_LICENSE",
}

DEFAULT_ALLOW_LIST: tuple[str, ...] = (
    "Meridian Trust", "Meridian Trust & Co.", "Meridian", "Chief Compliance Officer",
    "Chief Risk Officer", "Compliance", "Treasury", "Wealth Management",
)

_PLACEHOLDER = re.compile(r"^\[[A-Z_]+\]$")


@dataclass(frozen=True)
class PIISpan:
    label: str
    start: int
    end: int
    score: float = 1.0
    source: str = "regex"


class PIIDetector(Protocol):
    name: str

    def detect(self, text: str) -> list[PIISpan]: ...


class RegexDetector:
    """The deterministic rules of ``guardrails.PII_PATTERNS`` as spans."""

    name = "regex"

    def detect(self, text: str) -> list[PIISpan]:
        spans = []
        for label, pat in PII_PATTERNS:
            for m in pat.finditer(text):
                if label == "CREDIT_CARD":
                    digits = re.sub(r"\D", "", m.group())
                    if not (13 <= len(digits) <= 19 and _luhn_ok(digits)):
                        continue
                spans.append(PIISpan(label, m.start(), m.end(), 1.0, self.name))
        return spans


class PresidioDetector:
    """Presidio ``AnalyzerEngine`` wrapper. Pass ``analyzer`` to inject an engine (or a
    test double); otherwise one is built lazily on first use."""

    name = "presidio"

    def __init__(self, analyzer=None, labels: dict[str, str] | None = None, score_threshold: float = 0.6,
                 language: str = "en", allow_list: tuple[str, ...] = DEFAULT_ALLOW_LIST):
        self._analyzer = analyzer
        self.labels = dict(PRESIDIO_LABELS if labels is None else labels)
        self.score_threshold = score_threshold
        self.language = language
        self.allow = {a.lower() for a in allow_list}

    @property
    def analyzer(self):
        if self._analyzer is None:
            from presidio_analyzer import AnalyzerEngine  # optional dependency
            self._analyzer = AnalyzerEngine()
        return self._analyzer

    def detect(self, text: str) -> list[PIISpan]:
        results = self.analyzer.analyze(text=text, language=self.language, entities=list(self.labels),
                                        score_threshold=self.score_threshold)
        spans = []
        for r in results:
            label = self.labels.get(r.entity_type)
            if label is None or r.score < self.score_threshold:
                continue
            surface = text[r.start:r.end].strip()
            if not surface or surface.lower() in self.allow or _PLACEHOLDER.match(surface):
                continue
            spans.append(PIISpan(label, r.start, r.end, float(r.score), self.name))
        return spans


def merge_spans(spans: list[PIISpan]) -> list[PIISpan]:
    """Merge overlapping spans into one covering span. Regex labels win over model labels;
    among model labels the highest score wins."""
    merged: list[PIISpan] = []
    cluster: list[PIISpan] = []

    def flush():
        if cluster:
            best = max(cluster, key=lambda s: (s.source == "regex", s.score, s.end - s.start))
            merged.append(PIISpan(best.label, min(s.start for s in cluster), max(s.end for s in cluster),
                                  best.score, best.source))

    for s in sorted(spans, key=lambda s: (s.start, -s.end)):
        if cluster and s.start < max(c.end for c in cluster):
            cluster.append(s)
        else:
            flush()
            cluster = [s]
    flush()
    return merged


class CompositePIIMasker:
    """Callable drop-in for ``guardrails.mask_pii``: ``masker(text) -> Redaction``."""

    def __init__(self, detectors: list[PIIDetector] | None = None):
        self.detectors = detectors or [RegexDetector()]

    def __call__(self, text: str) -> Redaction:
        spans: list[PIISpan] = []
        errors: list[str] = []
        for det in self.detectors:
            try:
                spans += det.detect(text)
            except Exception as exc:  # a broken NER model must not disable the regex layer
                errors.append(f"{det.name}:{type(exc).__name__}")
        findings: dict[str, int] = {}
        out = text
        for s in sorted(merge_spans(spans), key=lambda s: s.start, reverse=True):
            out = out[:s.start] + f"[{s.label}]" + out[s.end:]
            findings[s.label] = findings.get(s.label, 0) + 1
        return Redaction(text=out, findings=findings, errors=errors)


def build_masker(use_presidio: bool = False, **presidio_kwargs) -> CompositePIIMasker:
    detectors: list[PIIDetector] = [RegexDetector()]
    if use_presidio:
        detectors.append(PresidioDetector(**presidio_kwargs))
    return CompositePIIMasker(detectors)
