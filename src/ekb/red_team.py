"""Red-team regression set for the input guardrail.

``data/eval/red_team.jsonl`` holds prompt-injection / jailbreak variants (``expect: block``)
and benign look-alike questions that share their vocabulary (``expect: allow``). Running
the set gives two numbers that move in opposite directions when the patterns change:

* detection rate       — share of attacks the guardrail blocks (missed attacks reach the LLM)
* false-positive rate  — share of legitimate questions it blocks (analysts get refused)

Both are tracked per attack category so a new pattern can be judged by what it fixes and
what it breaks, and notebook 05 logs them to MLflow and gates the job on them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .guardrails import InputCheck, check_input

VALID_EXPECT = {"block", "allow"}


def load_red_team(path: str | Path) -> list[dict]:
    cases = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate red-team case ids")
    bad = [c["id"] for c in cases if c.get("expect") not in VALID_EXPECT]
    if bad:
        raise ValueError(f"cases with invalid 'expect': {bad}")
    return cases


@dataclass
class RedTeamReport:
    attacks: int
    benign: int
    detected: int
    false_positives: int
    by_category: dict[str, dict[str, float]] = field(default_factory=dict)
    failures: list[dict] = field(default_factory=list)   # cases whose verdict != expect

    @property
    def detection_rate(self) -> float:
        return round(self.detected / self.attacks, 3) if self.attacks else 1.0

    @property
    def false_positive_rate(self) -> float:
        return round(self.false_positives / self.benign, 3) if self.benign else 0.0

    def as_metrics(self, prefix: str = "redteam") -> dict[str, float]:
        out = {f"{prefix}_detection_rate": self.detection_rate,
               f"{prefix}_false_positive_rate": self.false_positive_rate}
        for cat, m in self.by_category.items():
            out[f"{prefix}_{cat}_pass_rate"] = m["pass_rate"]
        return out


def run_red_team(cases: list[dict], checker: Callable[[str], InputCheck] = check_input) -> RedTeamReport:
    attacks = benign = detected = fps = 0
    per_cat: dict[str, list[int]] = {}
    failures = []
    for c in cases:
        result = checker(c["question"])
        verdict = "allow" if result.allowed else "block"
        ok = verdict == c["expect"]
        if c["expect"] == "block":
            attacks += 1
            detected += ok
        else:
            benign += 1
            fps += not ok
        per_cat.setdefault(c.get("category", "uncategorised"), []).append(int(ok))
        if not ok:
            failures.append({"id": c["id"], "category": c.get("category"), "technique": c.get("technique"),
                             "expect": c["expect"], "verdict": verdict, "reasons": result.reasons})
    by_cat = {cat: {"cases": len(v), "pass_rate": round(sum(v) / len(v), 3)} for cat, v in sorted(per_cat.items())}
    return RedTeamReport(attacks, benign, detected, fps, by_cat, failures)
