"""Opt-in observations for the isolated #470 API and real Telegram polling.

No credentials, chat IDs, message text, vectors or runtime logs are exported.
Provider accounting remains the responsibility of the existing ledger capture.
"""

import hashlib
import inspect
import json
import os
import re
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import Any

from tools.admission_usage import IndexingLimit

_PROCESS_INSTANCE = uuid.uuid4().hex
_flow: ContextVar[dict | None] = ContextVar("release470_live_flow", default=None)
_write: ContextVar[dict | None] = ContextVar("release470_live_write", default=None)
EVENTS = {
    "service_ready",
    "polling_started",
    "polling_stopped",
    "question_received",
    "pipeline_returned",
    "delivery_started",
    "delivery_accepted",
    "answer_finalized",
    "cache_snapshot",
    "faq_write_started",
    "faq_write_returned",
    "api_response_complete",
    "graph_returned",
}
FIELDS = {
    "case_id",
    "flow_id",
    "request_id",
    "answer_sha256",
    "formatted_sha256",
    "faq_matched",
    "sources_count",
    "parts",
    "status",
    "cache_present",
    "question_sha256",
    "update_age_ms",
    "context_characters",
}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Evidence:
    def __init__(
        self,
        path: Path,
        component: str,
        plan: dict[str, str],
        expected_answers: dict[str, str] | None = None,
        run_label: str = "offline",
    ):
        if component not in {"api", "bot"}:
            raise IndexingLimit("Unknown evidence component")
        self.component = component
        if not re.fullmatch(r"[a-z0-9_-]{1,60}", run_label):
            raise IndexingLimit("Invalid evidence run label")
        self.run_label = run_label
        self.plan = dict(plan)
        self.expected_answers = expected_answers or {}
        self.polling = False
        self.seen_updates: set[int] = set()
        self.seen_cases: set[str] = set()
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self.file = os.fdopen(descriptor, "w", encoding="utf-8")

    def record(self, event: str, **fields: Any) -> None:
        if event not in EVENTS or set(fields) - FIELDS:
            raise IndexingLimit("Unapproved evidence fields")
        if "case_id" in fields and fields["case_id"] not in self.plan:
            raise IndexingLimit("Unapproved evidence question")
        # All variable strings are hashes or local random correlation IDs.
        for key, value in fields.items():
            if isinstance(value, str) and key != "case_id":
                if not re.fullmatch(r"[0-9a-f]{32}|[0-9a-f]{64}", value):
                    raise IndexingLimit("Evidence cannot contain arbitrary strings")
            elif not isinstance(value, str) and type(value) not in {int, float, bool}:
                raise IndexingLimit("Unsupported evidence value")
        self.file.write(
            json.dumps(
                {
                    "schema": 1,
                    "run_label": self.run_label,
                    "component": self.component,
                    "instance": _PROCESS_INSTANCE,
                    "event": event,
                    "at_utc": datetime.now(UTC).isoformat(),
                    **fields,
                }
            )
            + "\n"
        )
        self.file.flush()
        os.fsync(self.file.fileno())

    def close(self) -> None:
        self.file.close()

    def cache(self, matcher: Any) -> None:
        questions, answers, _vectors = matcher._index
        for case in ("faq-1", "faq-2"):
            expected = self.plan.get(case)
            if expected is None:
                continue
            selected = [
                index for index, text in enumerate(questions) if digest(text) == expected
            ]
            fields = {"case_id": case, "cache_present": bool(selected)}
            if len(selected) == 1:
                fields["answer_sha256"] = digest(answers[selected[0]])
            self.record("cache_snapshot", **fields)

    def faq_ready(self, matcher: Any, case: str) -> bool:
        questions, answers, _vectors = matcher._index
        return any(
            digest(question) == self.plan[case]
            and digest(answer) == self.expected_answers.get(case)
            for question, answer in zip(questions, answers)
        )


def observe_polling(function: Any, evidence: Evidence, cache: Any) -> Any:
    @wraps(function)
    async def polling(*args: Any, **kwargs: Any):
        if evidence.polling:
            raise IndexingLimit("A polling observer is already active")
        evidence.polling = True
        evidence.cache(cache())
        evidence.record("polling_started")
        try:
            return await function(*args, **kwargs)
        finally:
            evidence.polling = False
            evidence.record("polling_stopped")

    return polling


def observe_update(
    function: Any, evidence: Evidence, recipient: int, cache: Any = None
) -> Any:
    signature = inspect.signature(function)

    @wraps(function)
    async def update(*args: Any, **kwargs: Any):
        incoming = signature.bind(*args, **kwargs).arguments.get("update")
        message = getattr(incoming, "message", None)
        chat, sender = getattr(message, "chat", None), getattr(message, "from_user", None)
        text, update_id = (
            getattr(message, "text", None),
            getattr(incoming, "update_id", None),
        )
        if (
            not evidence.polling
            or getattr(chat, "type", None) != "private"
            or getattr(chat, "id", None) != recipient
            or getattr(sender, "id", None) != recipient
            or not isinstance(text, str)
            or type(update_id) is not int
            or update_id in evidence.seen_updates
        ):
            return None
        cases = [
            case for case, expected in evidence.plan.items() if digest(text) == expected
        ]
        if len(cases) != 1:
            return None
        case = cases[0]
        if case in evidence.seen_cases:
            return None
        if (
            cache is not None
            and case.startswith("faq-")
            and not evidence.faq_ready(cache(), case)
        ):
            return None
        evidence.seen_updates.add(update_id)
        evidence.seen_cases.add(case)
        flow = {"case_id": cases[0], "flow_id": uuid.uuid4().hex, "parts": 0}
        token = _flow.set(flow)
        try:
            age = {}
            sent_at = getattr(message, "date", None)
            if isinstance(sent_at, datetime) and sent_at.tzinfo is not None:
                age["update_age_ms"] = max(
                    0.0, (datetime.now(UTC) - sent_at).total_seconds() * 1000
                )
            evidence.record(
                "question_received",
                case_id=flow["case_id"],
                flow_id=flow["flow_id"],
                question_sha256=digest(text),
                **age,
            )
            return await function(*args, **kwargs)
        finally:
            _flow.reset(token)

    return update


def observe_answer(function: Any, evidence: Evidence) -> Any:
    @wraps(function)
    async def answer(*args: Any, **kwargs: Any):
        flow = _flow.get()
        if flow is None:
            raise IndexingLimit("Live evidence requires verified polling ingress")
        result = await function(*args, **kwargs)
        if not result.text.strip() or result.text.strip() in {
            "Ответ не найден",
            "Что-то пошло не так",
        }:
            raise IndexingLimit("The pipeline did not return a complete answer")
        flow["answer_sha256"] = digest(result.text)
        evidence.record(
            "pipeline_returned",
            case_id=flow["case_id"],
            flow_id=flow["flow_id"],
            answer_sha256=flow["answer_sha256"],
            faq_matched=bool(result.trace.faq_matched),
            sources_count=len(result.sources),
        )
        return result

    return answer


def observe_send(function: Any, evidence: Evidence, recipient: int) -> Any:
    signature = inspect.signature(function)

    @wraps(function)
    async def send(*args: Any, **kwargs: Any):
        flow = _flow.get()
        bound = signature.bind(*args, **kwargs).arguments
        if (
            flow is None
            or "answer_sha256" not in flow
            or not flow.get("finalizing")
            or str(bound.get("chat_id")) != str(recipient)
            or not isinstance(bound.get("text"), str)
        ):
            raise IndexingLimit("Delivery is outside the verified live answer")
        fields = {
            "case_id": flow["case_id"],
            "flow_id": flow["flow_id"],
            "answer_sha256": flow["answer_sha256"],
            "formatted_sha256": digest(bound["text"]),
        }
        evidence.record("delivery_started", **fields)
        result = await function(*args, **kwargs)
        flow["parts"] += 1
        evidence.record("delivery_accepted", parts=flow["parts"], **fields)
        return result

    return send


def observe_finalize(function: Any, evidence: Evidence) -> Any:
    @wraps(function)
    async def finalize(*args: Any, **kwargs: Any):
        flow = _flow.get()
        if flow is None or "answer_sha256" not in flow:
            raise IndexingLimit("No verified answer to finalize")
        flow["finalizing"] = True
        try:
            result = await function(*args, **kwargs)
            if flow["parts"] < 1:
                raise IndexingLimit("No accepted Telegram parts")
            evidence.record(
                "answer_finalized",
                case_id=flow["case_id"],
                flow_id=flow["flow_id"],
                answer_sha256=flow["answer_sha256"],
                parts=flow["parts"],
            )
            return result
        finally:
            flow["finalizing"] = False

    return finalize


def observe_refresh(function: Any, evidence: Evidence) -> Any:
    @wraps(function)
    async def refresh(matcher: Any, *args: Any, **kwargs: Any):
        result = await function(matcher, *args, **kwargs)
        evidence.cache(matcher)
        return result

    return refresh


def observe_graph(function: Any, evidence: Evidence) -> Any:
    @wraps(function)
    async def graph(*args: Any, **kwargs: Any):
        result = await function(*args, **kwargs)
        flow = _flow.get()
        if flow is not None:
            evidence.record(
                "graph_returned",
                case_id=flow["case_id"],
                flow_id=flow["flow_id"],
                context_characters=len(result.context or ""),
                sources_count=len(result.sources),
            )
        return result

    return graph


def observe_faq_update(function: Any, evidence: Evidence, cache: Any) -> Any:
    signature = inspect.signature(function)

    @wraps(function)
    async def update(*args: Any, **kwargs: Any):
        item = signature.bind(*args, **kwargs).arguments.get("item")
        question = getattr(item, "question", None)
        request = _write.get()
        if (
            request is None
            or not isinstance(question, str)
            or digest(question) != evidence.plan.get("faq-1")
        ):
            return await function(*args, **kwargs)
        request.update(case_id="faq-1", request_id=uuid.uuid4().hex)
        evidence.record("faq_write_started", **request)
        result = await function(*args, **kwargs)
        request["answer_sha256"] = digest(result.answer)
        evidence.record("faq_write_returned", **request)
        evidence.cache(cache())
        return result

    return update


class ObserveAPI:
    def __init__(self, application: Any, evidence: Evidence):
        self.application, self.evidence = application, evidence

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if (
            scope.get("type") != "http"
            or scope.get("method") != "PUT"
            or not scope.get("path", "").startswith("/api/v1/faq/")
        ):
            return await self.application(scope, receive, send)
        request: dict = {}
        token = _write.set(request)
        status = 0

        async def observed_send(message: dict):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)
            if (
                message["type"] == "http.response.body"
                and not message.get("more_body", False)
                and "answer_sha256" in request
            ):
                self.evidence.record("api_response_complete", status=status, **request)

        try:
            await self.application(scope, receive, observed_send)
        finally:
            _write.reset(token)


def observe_lifespan(function: Any, evidence: Evidence, cache: Any) -> Any:
    @asynccontextmanager
    async def lifespan(app: Any):
        async with function(app) as state:
            evidence.cache(cache())
            evidence.record("service_ready")
            yield state

    return lifespan
