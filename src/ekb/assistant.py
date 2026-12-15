"""End-to-end request flow of the Enterprise Knowledge Assistant.

    question ─► [1] input guardrail ─► optional follow-up rewrite (history → standalone
                question, re-checked by [1]) ─► mask PII in question
             ─► hybrid retrieval with [3] RBAC filter (top-k candidates)
             ─► rerank (top-n)
             ─► optional parent expansion (child chunk → parent passage, token budget)
             ─► optional graph expansion (linked policies one hop away, RBAC-checked)
             ─► optional context guard (redact / drop instructions planted in documents)
             ─► [2] mask PII in context
             ─► prompt + LLM
             ─► [4] output verification (groundedness + citation check) ─► mask PII in answer
             ─► answer + citations   (or a refusal)
             ─► optional audit log row (hashed question, doc ids, guardrail events)

Every step is wrapped in an MLflow trace span when MLflow is installed, so a request can
be inspected step by step in the MLflow UI (the Databricks-native equivalent of LangSmith
traces). Exactly one span is of type RETRIEVER — ``retrieve.context`` — and it emits the
PII-masked passages the LLM receives as MLflow Documents, so MLflow's retrieval judges score
the real prompt context rather than intermediate candidate lists (the search, rerank and
expansion spans only report ids).

Each request also gets a ``usage.RequestUsage``: per-step wall-clock ms and the tokens and
cost of every LLM call (generator always; rewriter / judge too when their clients are wrapped
in ``usage.MeteredLLM``). It is returned as ``AssistantResponse.usage`` and set as flat
``ekb.*`` attributes on the root span, so slow or expensive requests can be found in the
trace table without opening each trace.
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import asdict, dataclass, field

from .config import Settings
from .guardrails import check_input, mask_pii, strip_citations, verify_answer
from .mlflow_eval import to_retriever_documents
from .prompting import build_messages
from .rbac import UserContext
from .usage import MeteredLLM, RequestUsage, StepTimer, current_usage

try:  # optional dependency
    import mlflow

    def _span(name: str, span_type: str = "UNKNOWN"):
        return mlflow.start_span(name=name, span_type=span_type)
except Exception:  # pragma: no cover
    mlflow = None

    @contextlib.contextmanager
    def _span(name: str, span_type: str = "UNKNOWN"):
        class _Noop:
            def set_inputs(self, *_):  # noqa: D401
                pass

            def set_outputs(self, *_):
                pass

            def set_attributes(self, *_):
                pass
        yield _Noop()


@contextlib.contextmanager
def _step(name: str, span_type: str = "UNKNOWN"):
    """A traced step whose wall-clock time is also added to the current ``RequestUsage``."""
    with StepTimer(name), _span(name, span_type) as sp:
        yield sp


@dataclass
class Citation:
    doc_id: str
    title: str
    section: str
    path: str


@dataclass
class AssistantResponse:
    answer: str
    status: str                          # answered | refused_input | no_context | refused_ungrounded
    citations: list[Citation] = field(default_factory=list)
    groundedness: float | None = None
    guardrail_events: list[str] = field(default_factory=list)
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    latency_ms: int = 0
    standalone_question: str | None = None   # set when a follow-up was rewritten; store it in history
    audit_request_id: str | None = None      # id of the audit-log row, when an audit logger is set
    usage: dict = field(default_factory=dict)  # tokens, cost_usd, step_ms (see usage.RequestUsage.summary)

    def to_dict(self) -> dict:
        return asdict(self)


class KnowledgeAssistant:
    def __init__(self, retriever, reranker, llm, settings: Settings | None = None, context_expander=None,
                 query_rewriter=None, graph_expander=None, pii_masker=None,
                 groundedness_judge=None, context_guard=None, audit_logger=None, prices=None):
        self.retriever = retriever
        self.reranker = reranker
        self.s = settings or Settings()
        # the generator is always metered; pass MeteredLLM-wrapped rewriter / judge clients to count them too
        self.llm = llm if isinstance(llm, MeteredLLM) else MeteredLLM(llm, "llm.generate")
        self.prices = prices                          # {model: (usd_per_1M_in, usd_per_1M_out)}; None → defaults
        self.context_expander = context_expander     # e.g. parent_child.ParentExpander
        self.query_rewriter = query_rewriter         # e.g. query_rewrite.LLMQueryRewriter
        self.graph_expander = graph_expander         # e.g. graph_retrieval.GraphExpander
        self.mask = pii_masker or mask_pii           # e.g. pii_detectors.build_masker(use_presidio=True)
        self.groundedness_judge = groundedness_judge  # e.g. groundedness_judge.GroundednessJudge(judge_llm)
        self.context_guard = context_guard            # e.g. context_guard.ContextInjectionGuard()
        self.audit_logger = audit_logger              # e.g. audit.AuditLogger(delta_sink, hash_key)

    def ask(self, question: str, user: UserContext, history: list[dict] | None = None) -> AssistantResponse:
        """Answer ``question``. ``history`` is the prior chat as ``[{"role", "content"}]``;
        with a ``query_rewriter`` set, follow-ups are rewritten into standalone questions.
        Every outcome, refusals included, is written to the audit log when one is set."""
        usage = RequestUsage(**({"prices": self.prices} if self.prices is not None else {}))
        token = usage.activate()
        try:
            resp = self._answer(question, user, history)
        finally:
            RequestUsage.deactivate(token)
        if self.audit_logger is not None:
            resp.audit_request_id = self.audit_logger.log(question, user, resp).request_id
        return resp

    def _answer(self, question: str, user: UserContext, history: list[dict] | None) -> AssistantResponse:
        t0 = time.perf_counter()
        events: list[str] = []
        with _span("ekb.ask", "CHAIN") as root:
            root.set_inputs({"question": question, "user_id": user.user_id})

            # [1] input filtration
            with _step("guardrail.input", "GUARDRAIL") as sp:
                check = check_input(question)
                sp.set_outputs({"allowed": check.allowed, "reasons": check.reasons})
            if not check.allowed:
                events += [f"input_blocked:{r}" for r in check.reasons]
                return self._done(AssistantResponse(
                    "I can't help with that request.", "refused_input", guardrail_events=events), t0, root)

            standalone = None
            if self.query_rewriter is not None and history:
                with _step("query.rewrite", "PARSER") as sp:
                    rw = self.query_rewriter.rewrite(question, history)
                    sp.set_outputs({"question": rw.question, "rewritten": rw.rewritten, "method": rw.method,
                                    "reasons": rw.reasons})
                if rw.rewritten:
                    events.append(f"query_rewritten:{rw.method}")
                    recheck = check_input(rw.question)      # history is user-controlled too
                    if not recheck.allowed:
                        events += [f"input_blocked_after_rewrite:{r}" for r in recheck.reasons]
                        return self._done(AssistantResponse(
                            "I can't help with that request.", "refused_input", guardrail_events=events), t0, root)
                    question = standalone = rw.question

            q_masked = self.mask(question)
            if q_masked.found_pii:
                events.append("pii_masked:question")
            events += [f"pii_detector_error:{e}" for e in q_masked.errors]

            # [3] RBAC-filtered hybrid retrieval
            with _step("retrieve.hybrid", "CHAIN") as sp:
                candidates = self.retriever.search(q_masked.text, user=user, k=self.s.retrieve_k)
                sp.set_outputs({"n": len(candidates), "ids": [c["chunk_id"] for c in candidates]})
            with _step("rerank", "RERANKER") as sp:
                top = self.reranker.rerank(q_masked.text, candidates, top_n=self.s.rerank_top_n)
                sp.set_outputs({"ids": [c["chunk_id"] for c in top]})
            if not top:
                return self._done(AssistantResponse(self.s.refusal_text, "no_context", guardrail_events=events), t0, root, standalone)
            retrieved_ids = [c["chunk_id"] for c in top]
            if self.context_expander is not None:
                with _step("context.expand", "CHAIN") as sp:
                    top = self.context_expander.expand(top)
                    sp.set_outputs({"ids": [c.get("parent_id") or c["chunk_id"] for c in top]})
            if self.graph_expander is not None:
                with _step("graph.expand", "CHAIN") as sp:
                    top = self.graph_expander.expand(q_masked.text, top, user)
                    sp.set_outputs({"links": [c["graph_link"] for c in top if c.get("graph_link")]})

            # indirect prompt injection: instructions planted inside retrieved documents
            if self.context_guard is not None:
                with _step("guardrail.context", "GUARDRAIL") as sp:
                    scan = self.context_guard.scan(top)
                    sp.set_outputs({"findings": [f.event for f in scan.findings]})
                events += scan.events
                top = scan.chunks
                if not top:
                    return self._done(AssistantResponse(self.s.refusal_text, "no_context", guardrail_events=events,
                                                        retrieved_chunk_ids=retrieved_ids), t0, root, standalone)

            # [2] PII masking of the context before it reaches the LLM
            safe_chunks = []
            for c in top:
                red = self.mask(c["text"])
                if red.found_pii:
                    events.append(f"pii_masked:{c['chunk_id']}:{','.join(sorted(red.findings))}")
                safe_chunks.append(dict(c, text=red.text, content=self.mask(c.get("content", "")).text))
            with _step("retrieve.context", "RETRIEVER") as sp:
                sp.set_inputs({"query": q_masked.text})
                sp.set_outputs(to_retriever_documents(safe_chunks))

            with _step("llm.generate", "LLM") as sp:
                raw = self.llm.chat(build_messages(q_masked.text, safe_chunks, self.s.refusal_text))
                sp.set_outputs({"raw": raw})
                u = current_usage()
                if u is not None and u.calls:
                    c = u.calls[-1]
                    sp.set_attributes({"mlflow.chat.tokenUsage": {
                        "input_tokens": c.prompt_tokens, "output_tokens": c.completion_tokens,
                        "total_tokens": c.prompt_tokens + c.completion_tokens},
                        "ekb.tokens.estimated": c.estimated, "ekb.model": c.model})

            if strip_citations(raw).strip().rstrip(".") == self.s.refusal_text.rstrip("."):
                return self._done(AssistantResponse(self.s.refusal_text, "no_context",
                                                    guardrail_events=events,
                                                    retrieved_chunk_ids=retrieved_ids), t0, root, standalone)

            # [4] output verification
            with _step("guardrail.output", "GUARDRAIL") as sp:
                v = verify_answer(raw, safe_chunks, self.s.min_groundedness)
                sp.set_outputs(asdict(v))
            passed = v.passed
            if self.groundedness_judge is not None:
                with _step("guardrail.groundedness_judge", "GUARDRAIL") as sp:
                    jd = self.groundedness_judge.review(q_masked.text, raw, safe_chunks, v)
                    sp.set_outputs(asdict(jd))
                if jd.consulted:
                    events.append(f"groundedness_judge:{jd.trigger}:{jd.verdict}:{'flipped' if jd.flipped else 'kept'}")
                passed = jd.passed
            if not passed:
                events.append(f"output_blocked:groundedness={v.groundedness}:invalid_citations={v.invalid_citations}")
                return self._done(AssistantResponse(self.s.refusal_text, "refused_ungrounded",
                                                    groundedness=v.groundedness, guardrail_events=events,
                                                    retrieved_chunk_ids=retrieved_ids), t0, root, standalone)

            answer = self.mask(raw).text
            by_doc = {c["doc_id"]: c for c in safe_chunks}
            citations = [Citation(d, by_doc[d].get("title", ""), by_doc[d].get("section", ""),
                                  by_doc[d].get("relative_path", ""))
                         for d in dict.fromkeys(v.cited_ids) if d in by_doc]
            return self._done(AssistantResponse(answer, "answered", citations, v.groundedness, events,
                                                retrieved_ids), t0, root, standalone)

    @staticmethod
    def _done(resp: AssistantResponse, t0: float, root, standalone: str | None = None) -> AssistantResponse:
        total_ms = (time.perf_counter() - t0) * 1000
        resp.latency_ms = int(total_ms)
        resp.standalone_question = standalone
        u = current_usage()
        if u is not None:
            resp.usage = u.summary()
            root.set_attributes(u.to_trace_attributes(total_ms))
        root.set_outputs({"status": resp.status, "answer": resp.answer, "groundedness": resp.groundedness})
        return resp
