"""Package the assistant as an MLflow pyfunc chat model for Model Serving.

The served model speaks the OpenAI chat-completions schema, so any chat client (AI
Playground, the Databricks App, the OpenAI SDK pointed at the endpoint) can call it:

    {"messages": [{"role": "user", "content": "..."}, ...],
     "custom_inputs": {"user_id": "u_payments_ops"}}
  → {"object": "chat.completion", "choices": [{"message": {"role": "assistant", ...}}],
     "usage": {...}, "custom_outputs": {"status", "citations", "guardrail_events", ...}}

Security model. A serving endpoint only sees the request body, and the body is written by
the caller. So the request may name *who* is asking (``custom_inputs.user_id``, set by the
authenticated front end that holds CAN_QUERY on the endpoint), but never *what they may
read*: entitlements are looked up server-side in the ``user_entitlements`` snapshot logged
with the model. A body that carries its own ``clearance`` / ``business_units`` / ``roles``
is not trusted (the fields are ignored and a guardrail event is recorded), an unknown user
is refused before retrieval, and client ``system`` messages are dropped because they could
replace the assistant's instructions. Chat history is still subject to the input guardrail
through the assistant's follow-up rewrite step.

``ServingChatModel`` holds the request logic and has no MLflow dependency (unit-tested);
``make_pyfunc_model`` wraps it in ``mlflow.pyfunc.PythonModel`` for ``log_model``.
"""
from __future__ import annotations

import csv
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .rbac import LEVEL_RANK, UserContext

CLIENT_ENTITLEMENT_KEYS = ("clearance", "business_units", "roles", "allowed_tags", "acl_tags")
ROLES = {"user", "assistant", "system"}


class RequestError(ValueError):
    """The request body does not follow the chat schema (HTTP 400 at the endpoint)."""


@dataclass
class ChatRequest:
    question: str
    history: list[dict]
    user_id: str | None
    events: list[str] = field(default_factory=list)


def parse_chat_request(body: dict, max_turns: int = 8, max_chars: int = 4000) -> ChatRequest:
    """Validate a chat-completions body and split it into question, history and caller id."""
    if not isinstance(body, dict):
        raise RequestError("request body must be a JSON object")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("'messages' must be a non-empty list")
    events: list[str] = []
    turns: list[dict] = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
            raise RequestError(f"messages[{i}] needs a role in {sorted(ROLES)} and string content")
        if len(m["content"]) > max_chars:
            raise RequestError(f"messages[{i}] is longer than {max_chars} characters")
        if m["role"] == "system":
            events.append("client_system_message_dropped")
            continue
        turns.append({"role": m["role"], "content": m["content"]})
    if not turns or turns[-1]["role"] != "user" or not turns[-1]["content"].strip():
        raise RequestError("the last message must be a non-empty user message")
    history = turns[:-1][-max_turns:]
    custom = body.get("custom_inputs") or {}
    if not isinstance(custom, dict):
        raise RequestError("'custom_inputs' must be an object")
    ignored = sorted(k for k in CLIENT_ENTITLEMENT_KEYS if k in custom or k in body)
    if ignored:
        events.append(f"client_entitlements_ignored:{','.join(ignored)}")
    user_id = custom.get("user_id")
    if user_id is not None and not isinstance(user_id, str):
        raise RequestError("'custom_inputs.user_id' must be a string")
    return ChatRequest(turns[-1]["content"], history, (user_id or "").strip() or None, events)


def load_user_directory(path: str | Path) -> dict[str, UserContext]:
    """Entitlements snapshot (``user_entitlements.csv`` layout); rows with an unknown
    clearance are rejected so a typo cannot silently grant or remove access."""
    users = {}
    with Path(path).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["clearance"] not in LEVEL_RANK:
                raise ValueError(f"user {row['user_id']!r} has unknown clearance {row['clearance']!r}")
            users[row["user_id"]] = UserContext(
                row["user_id"], tuple(b for b in row["business_units"].split(";") if b), row["clearance"],
                tuple(r for r in (row.get("roles") or "").split(";") if r))
    return users


def to_chat_completion(resp, model: str, request_events: list[str] | None = None) -> dict:
    """Map an ``AssistantResponse`` to the chat-completions schema; governance fields go
    into ``custom_outputs`` so clients can render citations and refusals."""
    u = resp.usage or {}
    prompt, completion = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
    return {
        "id": f"chatcmpl-{resp.audit_request_id or uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": resp.answer},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion},
        "custom_outputs": {
            "status": resp.status,
            "citations": [vars(c) for c in resp.citations],
            "groundedness": resp.groundedness,
            "guardrail_events": list(request_events or []) + list(resp.guardrail_events),
            "retrieved_chunk_ids": list(resp.retrieved_chunk_ids),
            "standalone_question": resp.standalone_question,
            "audit_request_id": resp.audit_request_id,
            "latency_ms": resp.latency_ms,
            "cost_usd": u.get("cost_usd"),
        },
    }


def _refusal(text: str, status: str, model: str, events: list[str]) -> dict:
    from .assistant import AssistantResponse

    return to_chat_completion(AssistantResponse(text, status), model, events)


class ServingChatModel:
    """Request handler of the served model: parse → resolve user server-side → ``ask``."""

    def __init__(self, assistant, users: dict[str, UserContext], model_name: str = "ekb-assistant",
                 max_turns: int = 8, max_chars: int = 4000):
        self.assistant = assistant
        self.users = users
        self.model_name = model_name
        self.max_turns = max_turns
        self.max_chars = max_chars

    def chat(self, body: dict) -> dict:
        req = parse_chat_request(body, self.max_turns, self.max_chars)
        if req.user_id is None:
            return _refusal("I can't answer without an authenticated user.", "refused_unauthenticated",
                            self.model_name, req.events + ["user_missing"])
        user = self.users.get(req.user_id)
        if user is None:                       # never fall back to a default / public user
            return _refusal("I can't answer without an authenticated user.", "refused_unauthenticated",
                            self.model_name, req.events + ["user_unknown"])
        resp = self.assistant.ask(req.question, user, history=req.history or None)
        return to_chat_completion(resp, self.model_name, req.events)

    def predict_batch(self, model_input) -> list[dict]:
        """pyfunc entry point: a dict, a list of dicts or a pandas DataFrame of requests."""
        if hasattr(model_input, "to_dict"):    # pandas DataFrame from the scoring server
            model_input = model_input.to_dict(orient="records")
        rows = model_input if isinstance(model_input, list) else [model_input]
        return [self.chat(_unwrap(r)) for r in rows]


def _unwrap(row: dict) -> dict:
    # DataFrame rows carry NaN / None for absent columns
    return {k: v for k, v in row.items() if isinstance(v, (list, dict, str))}


INPUT_EXAMPLE = {
    "messages": [{"role": "user", "content": "What is the cut-off time for same-day Fedwire payments?"}],
    "custom_inputs": {"user_id": "u_payments_ops"},
}


def build_databricks_assistant(settings, parents_path: str):
    """Assistant wired to Vector Search and Foundation Model APIs, for the serving container
    (no Spark there: parents come from the JSON snapshot logged as an artifact)."""
    import json

    from .assistant import KnowledgeAssistant
    from .context_guard import ContextInjectionGuard
    from .llm import DatabricksLLM
    from .parent_child import ParentExpander
    from .query_rewrite import LLMQueryRewriter
    from .rerank import LLMReranker
    from .retrieval import DatabricksHybridRetriever
    from .usage import MeteredLLM

    parents = json.loads(Path(parents_path).read_text(encoding="utf-8"))
    llm = DatabricksLLM(settings.llm_endpoint)
    return KnowledgeAssistant(
        retriever=DatabricksHybridRetriever(settings.vs_endpoint, settings.vs_index),
        reranker=LLMReranker(llm), llm=llm, settings=settings,
        context_expander=ParentExpander(parents, settings.context_max_tokens),
        query_rewriter=LLMQueryRewriter(MeteredLLM(llm, "query.rewrite")),
        context_guard=ContextInjectionGuard())


def make_pyfunc_model(settings_overrides: dict | None = None, model_name: str = "ekb-assistant",
                      assistant_factory=None):
    """An ``mlflow.pyfunc.PythonModel`` for ``mlflow.pyfunc.log_model``. Artifacts expected:
    ``entitlements`` (CSV) and ``parents`` (JSON). ``assistant_factory(settings, artifacts)``
    replaces the Databricks wiring (tests, alternative retrievers)."""
    try:
        from mlflow.pyfunc import PythonModel
    except Exception:  # pragma: no cover - lets the logic be tested without MLflow
        PythonModel = object

    overrides = dict(settings_overrides or {})

    class EKBChatModel(PythonModel):
        def load_context(self, context):
            from .config import Settings

            s = Settings.from_env(**overrides)
            arts = context.artifacts
            factory = assistant_factory or (lambda st, a: build_databricks_assistant(st, a["parents"]))
            self.handler = ServingChatModel(factory(s, arts), load_user_directory(arts["entitlements"]), model_name)

        def predict(self, context, model_input, params=None):
            out = self.handler.predict_batch(model_input)
            return out[0] if isinstance(model_input, dict) else out

    return EKBChatModel()
