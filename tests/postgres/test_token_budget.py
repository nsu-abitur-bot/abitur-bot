"""Production ledger against a disposable PostgreSQL, no provider network."""

import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.messages import BaseMessage, HumanMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from db.postgres.models import TokenAttempt, timestamp
from db.postgres.services import token_budget
from db.postgres.services.settings import SettingsService
from db.postgres.services.token_budget import TokenLedger, daily_limits, daily_usage
from llm.profiles import LLMProfile
from llm.providers.cloudru import CloudRuEmbedding
from llm.providers.gemini import GeminiProvider
from llm.providers.openai import OpenAIProvider
from llm.token_budget import BudgetUnavailable, QuestionBudget, bind_budget


async def test_last_slot_is_atomic_and_reservations_survive_restart(test_engine):
    sessions = async_sessionmaker(test_engine)
    async with sessions() as session:
        assert await daily_limits(session) == (400000, 20000, 20000)
    attempts = await asyncio.gather(
        *[
            TokenLedger(sessions).reserve(question, 250000, 500, 0)
            for question in (101, 102)
        ]
    )
    assert attempts.count(None) == 1
    attempt = next(x for x in attempts if x is not None)
    ledger = TokenLedger(sessions)
    assert await ledger.reserve(103, 150001, 10, 0) is None
    assert await ledger.reserve(103, 1, 19501, 0) is None
    assert await ledger.reserve(103, 0, 0, 20000)
    assert await ledger.reserve(104, 0, 0, 1) is None
    await ledger.settle(attempt, 17, 7, 0)
    await ledger.settle(attempt, 1, 2, 0)
    async with sessions() as session:
        today = timestamp().date()
        assert await daily_usage(session, today, confirmed=True) == (17, 7, 0)
        assert await daily_usage(session, today, confirmed=False) == (0, 0, 20000)
        await SettingsService(session).set_value(
            "rate_limit_embedding_tokens_per_day", "1"
        )
    assert await ledger.reserve(104, 399983, 19993, 0)
    assert await ledger.reserve(105, 1, 1, 0) is None


async def test_midnight_and_late_usage(test_engine, monkeypatch):
    sessions = async_sessionmaker(test_engine)
    ledger = TokenLedger(sessions)
    now = datetime(2026, 12, 24, 23, 59, 59)
    monkeypatch.setattr(token_budget, "timestamp", lambda: now)
    before = await ledger.reserve(1, 400000, 100, 0)
    assert before
    now += timedelta(seconds=1)
    assert await ledger.reserve(2, 400000, 10, 0)
    await ledger.settle(before, 123, 7, 0)
    async with sessions() as session:
        assert await daily_usage(session, now.date()) == (400000, 10, 0)
        assert await daily_usage(session, now.date() - timedelta(days=1)) == (123, 7, 0)


async def test_switch_generation_provider_preserves_usage(test_engine):
    sessions = async_sessionmaker(test_engine)
    ledger = TokenLedger(sessions)
    openai = object.__new__(OpenAIProvider)
    openai.model_name = "test"
    openai.proxy_url = None
    openai.client = Mock()
    create = AsyncMock(
        return_value=SimpleNamespace(
            output_text="a",
            usage=SimpleNamespace(input_tokens=15, output_tokens=7, total_tokens=22),
        )
    )
    openai.client.with_options.return_value.responses.create = create
    gemini = object.__new__(GeminiProvider)
    gemini.model_name = "test"
    gemini.client = Mock()
    generate = AsyncMock(
        return_value=SimpleNamespace(
            text="b",
            usage_metadata=SimpleNamespace(
                prompt_token_count=12, candidates_token_count=2, total_token_count=17
            ),
        )
    )
    gemini.client.aio.models.generate_content = generate
    profile = LLMProfile(max_tokens=10, temperature=0, timeout=5)
    messages: list[BaseMessage] = [HumanMessage(content="test")]
    async with sessions() as session:
        await SettingsService(session).set_value("rate_limit_output_tokens_per_day", "17")
    with bind_budget(QuestionBudget(ledger, 7, asyncio.get_running_loop())):
        await openai.generate_with_usage(messages, profile)
        await gemini.generate_with_usage(messages, profile)
        with pytest.raises(BudgetUnavailable):
            await openai.generate_with_usage(messages, profile)
    create.assert_awaited_once()
    generate.assert_awaited_once()
    async with sessions() as session:
        assert await daily_usage(session, timestamp().date()) == (27, 12, 0)


async def test_embedding_timeout_retains_reservation(test_engine):
    sessions = async_sessionmaker(test_engine)

    def timeout(request):
        raise httpx.ReadTimeout("timeout")

    adapter = CloudRuEmbedding(api_key="test", transport=httpx.MockTransport(timeout))
    with bind_budget(
        QuestionBudget(TokenLedger(sessions), 9, asyncio.get_running_loop())
    ):
        with pytest.raises(RuntimeError, match="Cloud.ru"):
            await adapter(["hello"])
    async with sessions() as session:
        usage = await SettingsService(session).get_rate_limit_usage()
        assert usage.embedding_tokens.used == 0
        assert usage.embedding_tokens.reserved == 37
        assert await daily_usage(session, timestamp().date(), confirmed=False) == (
            0,
            0,
            37,
        )


async def test_cloud_batches_and_missing_usage(test_engine):
    sessions = async_sessionmaker(test_engine)
    ledger = TokenLedger(sessions)
    calls = []

    def respond(request):
        calls.append(request)
        size = 16 if len(calls) == 1 else 1
        data = [{"index": i, "embedding": [0.1] * 2048} for i in range(size)]
        usage = {"prompt_tokens": 23, "total_tokens": 23} if len(calls) == 1 else {}
        return httpx.Response(200, json={"usage": usage, "data": data})

    adapter = CloudRuEmbedding(api_key="test", transport=httpx.MockTransport(respond))
    with bind_budget(QuestionBudget(ledger, 77, asyncio.get_running_loop())):
        assert len(await adapter(["hello"] * 17)) == 17
        async with sessions() as session:
            await SettingsService(session).set_value(
                "rate_limit_embedding_tokens_per_day", "60"
            )
        with pytest.raises(BudgetUnavailable):
            await adapter(["hello"])
    assert len(calls) == 2
    # Offline indexing outside the question does not touch the ledger.
    await adapter(["hello"])
    async with sessions() as session:
        rows = (
            await session.scalars(select(TokenAttempt).order_by(TokenAttempt.id))
        ).all()
        assert [(r.question_id, r.confirmed, r.embedding_tokens) for r in rows] == [
            (77, True, 23),
            (77, False, 37),
        ]
