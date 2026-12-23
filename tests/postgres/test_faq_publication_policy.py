"""Only staff-confirmed FAQ may bypass retrieval and generation."""

from datetime import datetime
from pathlib import Path

from sqlalchemy.ext.asyncio import async_sessionmaker

import faq.matcher as matcher_module
from api.schemas.faq import FaqItem
from api.services.faq import FaqService
from faq.matcher import FAQMatcher
from tests.postgres.test_faq_live_refresh import ExactEmbeddings


async def test_draft_does_not_answer_and_revocation_removes_cached_answer(
    test_engine, tmp_path: Path, monkeypatch
):
    sessions = async_sessionmaker(test_engine, expire_on_commit=False)
    monkeypatch.setattr(matcher_module, "AsyncSessionLocal", sessions)
    matcher = FAQMatcher(faq_path=tmp_path / "absent.yaml", embedder=ExactEmbeddings())
    async with sessions() as session:
        service = FaqService(session)
        item = await service.create(
            FaqItem(question="Когда подать документы?", answer="25 июля")
        )
        await matcher.refresh_from_db()
        assert await matcher.match_async(item.question) is None
        assert item.id is not None
        item_id = item.id
        item = await service.update(
            item_id,
            FaqItem(
                question=item.question,
                answer=item.answer,
                verification_status="confirmed",
                confirmed_by="Редактор",
                confirmed_at=datetime(2026, 12, 10),
            ),
        )
        await matcher.refresh_from_db()
        assert await matcher.match_async(item.question) == "25 июля"
        await service.update(
            item_id,
            FaqItem(
                question=item.question,
                answer=item.answer,
                verification_status="draft",
            ),
        )
        await matcher.refresh_from_db()
        assert await matcher.match_async(item.question) is None
        assert len(await service.get_all()) == 1

    import db.postgres.db as database
    from main import _load_faq_and_abbrev

    monkeypatch.setattr(database, "AsyncSessionLocal", sessions)
    monkeypatch.setattr(matcher_module, "get_faq_matcher", lambda: matcher)
    await _load_faq_and_abbrev()
    assert await matcher.match_async(item.question) is None
    async with sessions() as session:
        confirmed = await FaqService(session).create(
            FaqItem(
                question="Где найти приёмную комиссию?",
                answer="В учебном корпусе",
                verification_status="confirmed",
                confirmed_by="Редактор",
                confirmed_at=datetime(2026, 12, 10),
            )
        )
    await _load_faq_and_abbrev()
    assert await matcher.match_async(item.question) is None
    assert await matcher.match_async(confirmed.question) == confirmed.answer
