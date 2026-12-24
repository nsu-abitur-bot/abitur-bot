"""Meter physical provider attempts in a user question, including worker threads."""

import asyncio
import json
import logging
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Never, Protocol

logger = logging.getLogger(__name__)


class Ledger(Protocol):
    async def reserve(
        self, question_id: int, inputs: int, outputs: int, embeddings: int
    ) -> int | None: ...

    async def settle(
        self, attempt_id: int, inputs: int, outputs: int, embeddings: int
    ) -> None: ...


class BudgetUnavailable(RuntimeError):
    """The operation cannot be funded, including when accounting is unavailable."""


@dataclass
class QuestionBudget:
    ledger: Ledger
    question_id: int
    loop: asyncio.AbstractEventLoop
    denied: bool = False

    def reject(self) -> Never:
        self.denied = True
        raise BudgetUnavailable("Недостаточно бюджета для обработки вопроса")

    async def reserve(self, inputs: int, outputs: int, embeddings: int) -> int:
        try:
            result = await self.ledger.reserve(
                self.question_id, inputs, outputs, embeddings
            )
        except Exception:
            logger.error("Token reservation failed for question %s", self.question_id)
            result = None
        if result is None:
            self.reject()
        return result

    async def settle(
        self, attempt: int, inputs: int, outputs: int, embeddings: int
    ) -> None:
        try:
            await self.ledger.settle(attempt, inputs, outputs, embeddings)
        except Exception:
            # The committed hold is durable. Never replay a successful API call.
            logger.error("Token settlement pending for attempt %s", attempt)


current_budget: ContextVar[QuestionBudget | None] = ContextVar(
    "question_budget", default=None
)


@contextmanager
def bind_budget(budget: QuestionBudget | None) -> Generator[None]:
    token = current_budget.set(budget)
    try:
        yield
    finally:
        current_budget.reset(token)


def require_metered_provider(provider: str, supported: set[str]) -> None:
    budget = current_budget.get()
    if budget and provider not in supported:
        budget.reject()


async def reserve_generation(
    messages: list[dict[str, Any]], params: dict[str, Any]
) -> int | None:
    budget = current_budget.get()
    if budget is None:
        return None
    # Text-only BPE: use bytes, not characters. Cover role delimiters and
    # provider-side tool formatting in addition to the complete serialized input.
    if type(params.get("max_tokens")) is not int or params["max_tokens"] < 1:
        budget.reject()
    payload = json.dumps([messages, params], ensure_ascii=False).encode("utf-8")
    framing = 512 + 32 * len(messages) + 256 * len(params.get("tools") or [])
    return await budget.reserve(len(payload) + framing, params["max_tokens"], 0)


async def finish_generation(attempt: int | None, usage: Any) -> None:
    budget = current_budget.get()
    if budget is None or attempt is None or usage is None:
        return
    inputs = getattr(usage, "prompt_tokens", getattr(usage, "input_tokens", None))
    outputs = getattr(usage, "completion_tokens", getattr(usage, "output_tokens", None))
    total = getattr(usage, "total_tokens", None)
    if (
        type(inputs) is int
        and inputs > 0
        and type(outputs) is int
        and outputs >= 0
        and type(total) is int
        and total == inputs + outputs
    ):
        await budget.settle(attempt, inputs, outputs, 0)


async def reserve_embedding_batch(batch: list[str]) -> int | None:
    budget = current_budget.get()
    if budget is None or not batch:
        return None
    bound = sum(len(text.encode("utf-8")) + 32 for text in batch)
    return await budget.reserve(0, 0, bound)


async def settle_embedding_batch(attempt: int | None, tokens: object) -> None:
    budget = current_budget.get()
    if budget and attempt is not None and type(tokens) is int and tokens > 0:
        await budget.settle(attempt, 0, 0, tokens)


def reserve_embeddings(batch: list[str]) -> int | None:
    """Sync FAQ and graph clients run under asyncio.to_thread on the caller's loop."""
    budget = current_budget.get()
    if budget is None:
        return None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is budget.loop or not budget.loop.is_running():
        budget.reject()
    return asyncio.run_coroutine_threadsafe(
        reserve_embedding_batch(batch), budget.loop
    ).result()


def finish_embeddings(attempt: int | None, tokens: object) -> None:
    budget = current_budget.get()
    if budget and attempt is not None and type(tokens) is int and tokens > 0:
        asyncio.run_coroutine_threadsafe(
            settle_embedding_batch(attempt, tokens), budget.loop
        ).result()
