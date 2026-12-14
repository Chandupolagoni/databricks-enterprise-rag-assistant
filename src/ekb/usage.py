"""Per-request latency, token and cost accounting.

A ``RequestUsage`` is opened for every ``KnowledgeAssistant.ask`` call and made current
through a ``contextvars.ContextVar``. Two things write into it:

* ``StepTimer`` (used by the assistant around each traced step) records wall-clock ms per
  step, so a slow request shows *where* the time went (retrieval vs. rerank vs. LLM).
* ``MeteredLLM`` wraps any LLM client (generator, query rewriter, groundedness judge) and
  records prompt / completion tokens for each call — the endpoint's own ``usage`` numbers
  when the client exposes them (``DatabricksLLM.last_usage``), otherwise a chars/4
  estimate flagged ``estimated=True``.

``RequestUsage.to_trace_attributes`` flattens everything into ``ekb.*`` keys that are set
on the root ``ekb.ask`` span, so latency and cost can be filtered and aggregated in the
MLflow trace UI / inference tables without parsing span trees. Prices are per 1M tokens
and are illustrative placeholders: set them from your own pay-per-token contract.
"""
from __future__ import annotations

import contextvars
import math
import time
from dataclasses import dataclass, field

# USD per 1M tokens (input, output). Placeholders, not a quote — override per workspace.
DEFAULT_PRICES: dict[str, tuple[float, float]] = {
    "databricks-meta-llama-3-3-70b-instruct": (0.50, 1.50),
    "databricks-claude-sonnet-4": (3.00, 15.00),
    "databricks-gte-large-en": (0.13, 0.0),
}

_current: contextvars.ContextVar["RequestUsage | None"] = contextvars.ContextVar("ekb_request_usage", default=None)


def estimate_tokens(text: str) -> int:
    """Cheap tokenizer-free estimate (~4 characters per token for English prose)."""
    return math.ceil(len(text) / 4) if text else 0


def messages_text(messages: list[dict]) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages)


@dataclass
class LLMCall:
    step: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    estimated: bool
    latency_ms: float
    cost_usd: float | None


@dataclass
class RequestUsage:
    prices: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_PRICES))
    step_ms: dict[str, float] = field(default_factory=dict)
    calls: list[LLMCall] = field(default_factory=list)

    # ---- recording -------------------------------------------------------------------
    def add_step(self, step: str, ms: float) -> None:
        self.step_ms[step] = self.step_ms.get(step, 0.0) + ms

    def price(self, model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
        p = self.prices.get(model)
        if p is None:
            return None
        return (prompt_tokens * p[0] + completion_tokens * p[1]) / 1_000_000

    def add_call(self, step: str, model: str, prompt_tokens: int, completion_tokens: int,
                 estimated: bool, latency_ms: float = 0.0) -> LLMCall:
        call = LLMCall(step, model, prompt_tokens, completion_tokens, estimated, latency_ms,
                       self.price(model, prompt_tokens, completion_tokens))
        self.calls.append(call)
        return call

    # ---- totals ----------------------------------------------------------------------
    @property
    def prompt_tokens(self) -> int:
        return sum(c.prompt_tokens for c in self.calls)

    @property
    def completion_tokens(self) -> int:
        return sum(c.completion_tokens for c in self.calls)

    @property
    def cost_usd(self) -> float | None:
        """Total cost, or None when any call used a model without a price (no silent undercount)."""
        if any(c.cost_usd is None for c in self.calls):
            return None
        return round(sum(c.cost_usd for c in self.calls), 8)

    def summary(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "cost_usd": self.cost_usd,
            "llm_calls": len(self.calls),
            "tokens_estimated": any(c.estimated for c in self.calls),
            "step_ms": {k: round(v, 1) for k, v in self.step_ms.items()},
        }

    def to_trace_attributes(self, total_ms: float | None = None) -> dict:
        s = self.summary()
        attrs = {f"ekb.tokens.{k}": s[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        attrs.update({"ekb.llm_calls": s["llm_calls"], "ekb.tokens.estimated": s["tokens_estimated"]})
        if s["cost_usd"] is not None:
            attrs["ekb.cost_usd"] = s["cost_usd"]
        attrs.update({f"ekb.latency_ms.{k}": v for k, v in s["step_ms"].items()})
        if total_ms is not None:
            attrs["ekb.latency_ms.total"] = round(total_ms, 1)
        return attrs

    # ---- context -----------------------------------------------------------------------
    def activate(self) -> contextvars.Token:
        return _current.set(self)

    @staticmethod
    def deactivate(token: contextvars.Token) -> None:
        _current.reset(token)


def current_usage() -> RequestUsage | None:
    return _current.get()


class StepTimer:
    """``with StepTimer("rerank"):`` adds the elapsed ms to the current request, if any."""

    def __init__(self, step: str):
        self.step = step

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        u = current_usage()
        if u is not None:
            u.add_step(self.step, (time.perf_counter() - self._t0) * 1000)
        return False


class MeteredLLM:
    """Drop-in wrapper recording token usage of every ``chat``/``complete`` call."""

    def __init__(self, llm, step: str, model: str | None = None):
        self.llm = llm
        self.step = step
        self.model = model or getattr(llm, "endpoint", type(llm).__name__)

    def chat(self, messages: list[dict]) -> str:
        t0 = time.perf_counter()
        reply = self.llm.chat(messages)
        ms = (time.perf_counter() - t0) * 1000
        u = current_usage()
        if u is not None:
            real = getattr(self.llm, "last_usage", None)
            if real and real.get("prompt_tokens") is not None:
                u.add_call(self.step, self.model, int(real["prompt_tokens"]),
                           int(real.get("completion_tokens") or 0), False, ms)
            else:
                u.add_call(self.step, self.model, estimate_tokens(messages_text(messages)),
                           estimate_tokens(reply), True, ms)
        return reply

    def complete(self, prompt: str) -> str:
        return self.chat([{"role": "user", "content": prompt}])

    def __getattr__(self, name):  # keep refusal text etc. of the wrapped client reachable
        return getattr(self.llm, name)


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100)."""
    if not values:
        return None
    xs = sorted(values)
    return xs[max(0, math.ceil(q / 100 * len(xs)) - 1)]


def summarize_usage(responses) -> dict:
    """Aggregate ``AssistantResponse.usage`` over a batch (e.g. the golden set run)."""
    lat = [r.latency_ms for r in responses]
    usages = [r.usage for r in responses if r.usage]
    costs = [u["cost_usd"] for u in usages if u.get("cost_usd") is not None]
    return {
        "requests": len(lat),
        "latency_p50_ms": percentile(lat, 50),
        "latency_p95_ms": percentile(lat, 95),
        "mean_total_tokens": round(sum(u["total_tokens"] for u in usages) / len(usages), 1) if usages else 0.0,
        "total_cost_usd": round(sum(costs), 6) if costs else None,
        "cost_per_1k_requests_usd": round(1000 * sum(costs) / len(costs), 4) if costs else None,
    }
