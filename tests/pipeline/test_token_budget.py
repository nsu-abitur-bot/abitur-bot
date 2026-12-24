import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llm.token_budget import BudgetUnavailable, current_budget
from pipeline import llm_client
from rag.trace import RetrievalResult


@pytest.fixture
def isolated_pipeline(monkeypatch):
    ledger = AsyncMock()
    monkeypatch.setattr(llm_client, "TokenLedger", lambda sessions: ledger)
    monkeypatch.setattr(llm_client, "_save_log_to_db", AsyncMock())
    monkeypatch.setattr(llm_client, "_classify_intent_bg", AsyncMock())
    monkeypatch.setattr(llm_client, "_expand_abbrevs", lambda text, session_id: text)
    monkeypatch.setattr(llm_client, "get_faq_matcher", lambda: None)
    monkeypatch.setattr(llm_client, "_match_faq", AsyncMock(return_value=None))
    monkeypatch.setattr(llm_client, "answer_study_plan", AsyncMock(return_value=None))
    monkeypatch.setattr(
        llm_client,
        "load_crag_config",
        AsyncMock(return_value=SimpleNamespace(enabled=True)),
    )
    return ledger


@pytest.mark.parametrize("failure", [False, True])
async def test_swallowed_retrieval_denial_cannot_generate_without_sources(
    isolated_pipeline, monkeypatch, failure
):
    ledger = isolated_pipeline
    ledger.reserve.return_value = None
    if failure:
        ledger.reserve.side_effect = ConnectionError()
    generate = AsyncMock()

    async def retrieval(*args, **kwargs):
        scope = current_budget.get()
        assert scope
        with pytest.raises(BudgetUnavailable):
            await scope.reserve(0, 0, 20)
        return RetrievalResult(context="")

    monkeypatch.setattr(llm_client, "query_graph_with_crag", retrieval)
    monkeypatch.setattr(llm_client, "_generate_answer", generate)
    answer = await llm_client.ask_local_llm(
        "test", "s", log_entry_id=23, prior_history=[]
    )
    assert answer.budget_limited and answer.failed
    assert "бюджета" in answer.text
    generate.assert_not_awaited()
    ledger.reserve.assert_awaited_once_with(23, 0, 0, 20)
    assert current_budget.get() is None


async def test_background_denial_does_not_block_cached_faq(
    isolated_pipeline, monkeypatch
):
    ledger = isolated_pipeline
    ledger.reserve.return_value = None
    ready = asyncio.Event()

    async def classify(*args):
        scope = current_budget.get()
        assert scope
        try:
            await scope.reserve(10, 10, 0)
        except BudgetUnavailable:
            ready.set()

    async def cached_faq(*args):
        await asyncio.wait_for(ready.wait(), timeout=2)
        return "FAQ"

    monkeypatch.setattr(llm_client, "_classify_intent_bg", classify)
    monkeypatch.setattr(llm_client, "_match_faq", cached_faq)
    answer = await llm_client.ask_local_llm(
        "test", "s", log_entry_id=11, prior_history=[]
    )
    assert answer.text == "FAQ" and not answer.failed
    ledger.reserve.assert_awaited_once_with(11, 10, 10, 0)
    assert current_budget.get() is None
