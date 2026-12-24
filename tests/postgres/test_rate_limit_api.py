from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker

from api.auth.dependencies import get_current_admin
from api.main import app
from db.postgres.db import get_async_session
from db.postgres.models import AdminRole, MessageLog
from db.postgres.services import rate_limits, token_budget
from db.postgres.services.settings import SettingsService
from db.postgres.services.token_budget import TokenLedger
from pipeline import chat_access
from pipeline.chat_access import RateLimitExceeded, reserve_chat_question

URL = "/api/v1/settings/rate-limit"
DEFAULTS = {
    "system_requests_per_day": 50,
    "user_requests_per_day": 5,
    "user_requests_per_minute": 2,
    "input_tokens_per_day": 400_000,
    "output_tokens_per_day": 20_000,
    "embedding_tokens_per_day": 20_000,
}
CUSTOM = {
    "system_requests_per_day": 4,
    "user_requests_per_day": 3,
    "user_requests_per_minute": 1,
    "input_tokens_per_day": 120,
    "output_tokens_per_day": 35,
    "embedding_tokens_per_day": 25,
}


@pytest.fixture
async def client(test_engine, monkeypatch):
    sessions = async_sessionmaker(test_engine, expire_on_commit=False)

    async def session():
        async with sessions() as connection:
            yield connection

    monkeypatch.setitem(app.dependency_overrides, get_async_session, session)
    monkeypatch.setitem(
        app.dependency_overrides,
        get_current_admin,
        lambda: SimpleNamespace(role=AdminRole.admin),
    )
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as api:
        yield api


@pytest.mark.parametrize(
    ("role", "status"),
    [
        (None, 401),
        (AdminRole.viewer, 403),
        (AdminRole.admin, 200),
        (AdminRole.superadmin, 200),
    ],
)
async def test_admin_permissions(client, monkeypatch, role, status):
    if role is None:
        monkeypatch.delitem(app.dependency_overrides, get_current_admin)
    else:
        monkeypatch.setitem(
            app.dependency_overrides,
            get_current_admin,
            lambda: SimpleNamespace(role=role),
        )
    assert (await client.get(URL)).status_code == status
    assert (await client.put(URL, json=CUSTOM)).status_code == status
    assert (await client.get(f"{URL}/usage")).status_code == status


async def test_legacy_partial_and_failed_updates(client, session):
    assert (await client.get(URL)).json() == DEFAULTS
    assert (await client.put(URL, json=CUSTOM)).json() == CUSTOM
    legacy = {"system_requests_per_day": 100, "user_requests_per_day": 10}
    assert (await client.put(URL, json=legacy)).json() == {**CUSTOM, **legacy}
    partial = {**legacy, "input_tokens_per_day": 900}
    expected = {**CUSTOM, **partial}
    assert (await client.put(URL, json=partial)).json() == expected
    # Fail the last write after the other changes have been flushed.
    await session.execute(
        text("ALTER TABLE settings ADD CONSTRAINT test_failure CHECK (value <> '999')")
    )
    await session.commit()
    failed = await client.put(URL, json={**CUSTOM, "embedding_tokens_per_day": 999})
    assert failed.status_code == 503
    assert (await client.get(URL)).json() == expected


async def test_invalid_stored_limit_does_not_allow_partial_save(client, session):
    settings = SettingsService(session)
    await settings.set_value("rate_limit_input_tokens_per_day", str(2**53))
    assert (await client.get(f"{URL}/usage")).status_code == 503
    legacy = {"system_requests_per_day": 9, "user_requests_per_day": 3}
    assert (await client.put(URL, json=legacy)).status_code == 503
    assert await settings.get_value("rate_limit_system_requests_per_day") is None
    assert (await client.put(URL, json=CUSTOM)).json() == CUSTOM


async def test_snapshot_and_live_limits(client, test_engine, monkeypatch):
    now = datetime(2026, 12, 24, 23, 59, 59)
    for module in (rate_limits, token_budget, chat_access):
        monkeypatch.setattr(module, "timestamp", lambda: now)
    sessions = async_sessionmaker(test_engine)
    ledger = TokenLedger(sessions)

    async def ask(user_id):
        async with sessions.begin() as session:
            return await reserve_chat_question(
                session, user_id, "private", "question", "telegram"
            )

    async def usage():
        response = await client.get(f"{URL}/usage")
        assert response.status_code == 200
        return response.json()

    assert (await client.put(URL, json=CUSTOM)).status_code == 200
    assert (await usage())["requests"] == {
        "limit": 4,
        "used": 0,
        "reserved": 0,
        "remaining": 4,
    }
    first = await ask(1)
    assert isinstance(first, int)
    assert isinstance(await ask(1), RateLimitExceeded)
    second = await ask(2)
    assert isinstance(second, int)
    async with sessions.begin() as session:
        session.add(
            MessageLog(
                user_id=1,
                session_id="private",
                message_type="llm_response",
                content="answer",
                created_at=now,
            )
        )
    settled = await ledger.reserve(first, 80, 20, 0)
    assert settled
    await ledger.settle(settled, 65, 12, 0)
    pending = await ledger.reserve(second, 50, 20, 0)
    assert pending
    assert await ledger.reserve(second, 0, 0, 25)
    assert await usage() == {
        "date": "2026-12-24",
        "as_of": "2026-12-24T23:59:59Z",
        "resets_at": "2026-12-25T00:00:00Z",
        "requests": {"limit": 4, "used": 2, "reserved": 0, "remaining": 2},
        "input_tokens": {"limit": 120, "used": 65, "reserved": 50, "remaining": 5},
        "output_tokens": {"limit": 35, "used": 12, "reserved": 20, "remaining": 3},
        "embedding_tokens": {"limit": 25, "used": 0, "reserved": 25, "remaining": 0},
    }

    reduced = {**CUSTOM, "system_requests_per_day": 1, "input_tokens_per_day": 60}
    assert (await client.put(URL, json=reduced)).status_code == 200
    snapshot = await usage()
    assert snapshot["requests"] == {"limit": 1, "used": 2, "reserved": 0, "remaining": 0}
    assert snapshot["input_tokens"] == {
        "limit": 60,
        "used": 65,
        "reserved": 50,
        "remaining": 0,
    }
    assert isinstance(await ask(3), RateLimitExceeded)
    assert await ledger.reserve(second, 1, 0, 0) is None
    assert await ledger.reserve(second, 0, 0, 1) is None
    assert (await client.put(URL, json=CUSTOM)).status_code == 200
    assert isinstance(await ask(3), int)
    assert await ledger.reserve(second, 5, 3, 0)
    assert await ledger.reserve(second, 1, 0, 0) is None
    assert (await usage())["input_tokens"]["remaining"] == 0

    now += timedelta(seconds=1)
    await ledger.settle(pending, 40, 10, 0)
    midnight = await usage()
    assert midnight["date"] == "2026-12-25"
    for key in ("requests", "input_tokens", "output_tokens", "embedding_tokens"):
        assert midnight[key]["used"] == midnight[key]["reserved"] == 0
        assert midnight[key]["remaining"] == midnight[key]["limit"]
    assert isinstance(await ask(4), int)
    assert (await usage())["requests"]["used"] == 1
