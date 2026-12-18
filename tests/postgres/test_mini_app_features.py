import hmac
import json
import time
from datetime import UTC, datetime, timedelta

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from api.main import app
from db.postgres.db import get_async_session
from db.postgres.models import (
    AdmissionScore,
    Faculty,
    FaqEntry,
    Leaderboard,
    Program,
    User,
    UserRating,
)
from db.postgres.services.settings import SettingsService

SECRET = "local-test-key-with-at-least-32-characters"
BASE = "/api/v1/mini-app"


def auth(
    platform: str = "telegram",
    external_id: int = 42,
    instance: str = "nsu-test",
    *,
    ttl: int = 45,
) -> dict[str, str]:
    expires = int(time.time()) + ttl
    identity = f"{platform}:{external_id}:{expires}"
    claim = f"infovuz:v1:{instance}:{identity}"
    signature = hmac.digest(SECRET.encode(), claim.encode(), "sha256").hex()
    return {"Authorization": f"MiniApp {identity}:{signature}"}


@pytest.fixture
async def mini_api(test_engine, monkeypatch):
    monkeypatch.setenv("MINI_APP_INSTANCE_ID", "nsu-test")
    monkeypatch.setenv("MINI_APP_SHARED_SECRET", SECRET)
    maker = async_sessionmaker(test_engine, expire_on_commit=False)

    async def session():
        async with maker() as connection:
            yield connection

    monkeypatch.setitem(app.dependency_overrides, get_async_session, session)
    async with AsyncClient(
        transport=ASGITransport(app), base_url="http://test"
    ) as client:
        yield client, maker


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        ("GET", f"{BASE}/admission-scores", None),
        ("GET", f"{BASE}/applications", None),
        ("PUT", f"{BASE}/applications/applicant-id", {"applicant_id": "1234567"}),
        ("DELETE", f"{BASE}/applications/lb-1", None),
        ("GET", f"{BASE}/timeline", None),
        ("GET", f"{BASE}/suggestions", None),
        ("GET", f"{BASE}/profile", None),
        ("PUT", f"{BASE}/profile", {"exam_score": 250, "completed_steps": ["docs"]}),
    ],
)
async def test_features_require_valid_mini_app_auth(mini_api, method, path, payload):
    client, _ = mini_api
    kwargs = {"json": payload} if payload is not None else {}

    assert (await client.request(method, path, **kwargs)).status_code == 401
    assert (
        await client.request(method, path, headers=auth(ttl=-1), **kwargs)
    ).status_code == 401
    assert (
        await client.request(method, path, headers=auth(instance="other"), **kwargs)
    ).status_code == 401


async def test_admission_scores_only_active_and_sorted(mini_api):
    client, maker = mini_api
    async with maker.begin() as session:
        fit = Faculty(name="ФИТ", aliases=["ФИТ"], is_active=True)
        mmf = Faculty(name="ММФ", aliases=["ММФ"], is_active=True)
        archived_fac = Faculty(name="АрхивФ", aliases=[], is_active=False)
        session.add_all([fit, mmf, archived_fac])
        await session.flush()

        p_fit_b = Program(
            faculty_id=fit.id,
            name="Информатика",
            code="09.03.01",
            level="bachelor",
            is_active=True,
        )
        p_fit_a = Program(
            faculty_id=fit.id,
            name="Аналитика",
            code="09.03.02",
            level="bachelor",
            is_active=True,
        )
        p_fit_inactive = Program(
            faculty_id=fit.id,
            name="Старая программа",
            code="09.03.03",
            level="bachelor",
            is_active=False,
        )
        p_mmf = Program(
            faculty_id=mmf.id,
            name="Математика",
            code="01.03.01",
            level="bachelor",
            is_active=True,
        )
        p_archived_fac = Program(
            faculty_id=archived_fac.id,
            name="Скрытая",
            code="02.03.01",
            level="bachelor",
            is_active=True,
        )
        session.add_all([p_fit_b, p_fit_a, p_fit_inactive, p_mmf, p_archived_fac])
        await session.flush()

        session.add_all(
            [
                AdmissionScore(
                    program_id=p_fit_b.id,
                    year=2024,
                    admission_basis="budget",
                    study_form="full_time",
                    passing_score=260.0,
                    average_score=275.5,
                    seat_count=50,
                    source_url="https://example.org/secret-internal",
                ),
                AdmissionScore(
                    program_id=p_fit_a.id,
                    year=2025,
                    admission_basis="paid",
                    study_form="full_time",
                    passing_score=210.0,
                    average_score=None,
                    seat_count=20,
                ),
                AdmissionScore(
                    program_id=p_mmf.id,
                    year=2025,
                    admission_basis="budget",
                    study_form=None,
                    passing_score=255.0,
                    average_score=268.0,
                    seat_count=60,
                ),
                AdmissionScore(
                    program_id=p_fit_inactive.id,
                    year=2025,
                    admission_basis="budget",
                    passing_score=240.0,
                ),
                AdmissionScore(
                    program_id=p_archived_fac.id,
                    year=2025,
                    admission_basis="budget",
                    passing_score=230.0,
                ),
            ]
        )

    resp = await client.get(f"{BASE}/admission-scores", headers=auth())
    assert resp.status_code == 200, resp.text
    items = resp.json()
    assert [(i["year"], i["faculty_name"], i["program_name"]) for i in items] == [
        (2025, "ММФ", "Математика"),
        (2025, "ФИТ", "Аналитика"),
        (2024, "ФИТ", "Информатика"),
    ]
    assert set(items[0].keys()) == {
        "id",
        "faculty_name",
        "program_name",
        "code",
        "level",
        "year",
        "admission_basis",
        "study_form",
        "passing_score",
        "average_score",
        "seat_count",
    }
    assert items[2]["passing_score"] == 260.0
    assert items[2]["average_score"] == 275.5
    assert items[2]["seat_count"] == 50


async def test_applications_applicant_id_and_delete_isolation(mini_api):
    client, maker = mini_api
    now = datetime.now(UTC).replace(tzinfo=None)
    earlier = now - timedelta(hours=2)

    async with maker.begin() as session:
        lb_active_1 = Leaderboard(
            id="lb-1",
            url="https://example.org/lb1",
            direction="Прикладная математика",
            is_active=True,
            last_parsed_at=now,
            data_updated_at=now,
        )
        lb_active_2 = Leaderboard(
            id="lb-2",
            url="https://example.org/lb2",
            direction="Информатика",
            is_active=True,
            last_parsed_at=earlier,
            data_updated_at=earlier,
        )
        lb_inactive = Leaderboard(
            id="lb-3",
            url="https://example.org/lb3",
            direction="Архив",
            is_active=False,
            last_parsed_at=now + timedelta(hours=1),
        )
        session.add_all([lb_active_1, lb_active_2, lb_inactive])

    empty = await client.get(f"{BASE}/applications", headers=auth())
    assert empty.status_code == 200, empty.text
    empty_data = empty.json()
    assert empty_data["applicant_id"] is None
    assert empty_data["items"] == []
    assert empty_data["leaderboards_count"] == 2
    assert datetime.fromisoformat(empty_data["last_parsed_at"]) == now.replace(tzinfo=UTC)

    for bad in ["12345678", "123\x0045"]:
        bad_resp = await client.put(
            f"{BASE}/applications/applicant-id",
            json={"applicant_id": bad},
            headers=auth(),
        )
        assert bad_resp.status_code == 422
        assert "7 символов" in bad_resp.json()["detail"]

    set_resp = await client.put(
        f"{BASE}/applications/applicant-id",
        json={"applicant_id": " 1234567 "},
        headers=auth(),
    )
    assert set_resp.status_code == 200, set_resp.text
    assert set_resp.json()["applicant_id"] == "1234567"

    async with maker.begin() as session:
        user = await session.scalar(select(User).where(User.telegram_id == 42))
        assert user is not None
        session.add_all(
            [
                UserRating(
                    user_id=user.user_id,
                    leaderboard_id="lb-1",
                    place=15,
                    competition_type="Общий конкурс",
                    status="Участвует в конкурсе",
                ),
                UserRating(
                    user_id=user.user_id,
                    leaderboard_id="lb-2",
                    place=7,
                    competition_type="БВИ",
                    status="Оригинал подан",
                ),
            ]
        )

    loaded = await client.get(f"{BASE}/applications", headers=auth())
    assert loaded.status_code == 200
    items = loaded.json()["items"]
    assert [i["leaderboard_id"] for i in items] == ["lb-2", "lb-1"]
    assert items[0]["place"] == 7
    assert items[0]["updated_at"].endswith("+00:00") or items[0]["updated_at"].endswith(
        "Z"
    )

    # Same applicant_id preserves ratings
    same_resp = await client.put(
        f"{BASE}/applications/applicant-id",
        json={"applicant_id": "1234567"},
        headers=auth(),
    )
    assert same_resp.status_code == 200
    assert len(same_resp.json()["items"]) == 2

    # Another user cannot delete user 42's rating
    assert (
        await client.delete(f"{BASE}/applications/lb-2", headers=auth(external_id=43))
    ).status_code == 404
    assert (
        await client.delete(f"{BASE}/applications/lb-2", headers=auth(platform="max"))
    ).status_code == 404

    # Owner deletes one rating
    del_resp = await client.delete(f"{BASE}/applications/lb-2", headers=auth())
    assert del_resp.status_code == 200
    assert del_resp.json() == {"deleted": True}
    assert (
        await client.delete(f"{BASE}/applications/lb-2", headers=auth())
    ).status_code == 404

    # Changing to a different non-null applicant_id clears stale ratings
    changed = await client.put(
        f"{BASE}/applications/applicant-id",
        json={"applicant_id": "7654321"},
        headers=auth(),
    )
    assert changed.status_code == 200
    assert changed.json()["applicant_id"] == "7654321"
    assert changed.json()["items"] == []

    # Add a rating again, then clear applicant_id via whitespace -> null & cleared ratings
    async with maker.begin() as session:
        user = await session.scalar(select(User).where(User.telegram_id == 42))
        assert user is not None
        session.add(
            UserRating(
                user_id=user.user_id,
                leaderboard_id="lb-1",
                place=3,
                competition_type="Общий конкурс",
                status="В конкурсе",
            )
        )
    cleared = await client.put(
        f"{BASE}/applications/applicant-id",
        json={"applicant_id": "   "},
        headers=auth(),
    )
    assert cleared.status_code == 200
    assert cleared.json()["applicant_id"] is None
    assert cleared.json()["items"] == []


async def test_timeline_default_and_custom_setting(mini_api):
    client, maker = mini_api

    default_resp = await client.get(f"{BASE}/timeline", headers=auth())
    assert default_resp.status_code == 200, default_resp.text
    default_data = default_resp.json()
    assert default_data["year"] == 2026
    assert [step["id"] for step in default_data["steps"]] == [
        "docs_submit",
        "achievements_check",
        "lists_publish",
        "original_submit",
        "enrollment_order",
        "dorm_apply",
    ]
    assert [step["is_key"] for step in default_data["steps"]] == [
        False,
        False,
        False,
        True,
        False,
        False,
    ]

    custom_steps = [
        {
            "id": "custom_1",
            "title": "Подать документы в вуз",
            "deadline": "до 20 июля",
            "description": "Онлайн или очно",
            "is_key": True,
        }
    ]
    async with maker() as session:
        await SettingsService(session).set_value(
            "mini_app_timeline", json.dumps(custom_steps)
        )

    custom_resp = await client.get(f"{BASE}/timeline", headers=auth())
    assert custom_resp.status_code == 200
    assert custom_resp.json() == {"year": 2026, "steps": custom_steps}

    # Invalid JSON falls back to default steps
    async with maker() as session:
        await SettingsService(session).set_value("mini_app_timeline", "{not json")
    fallback_resp = await client.get(f"{BASE}/timeline", headers=auth())
    assert fallback_resp.status_code == 200
    assert len(fallback_resp.json()["steps"]) == 6


async def test_suggestions_default_verified_faq_and_custom_setting(mini_api):
    client, maker = mini_api

    default_resp = await client.get(f"{BASE}/suggestions", headers=auth())
    assert default_resp.status_code == 200, default_resp.text
    assert [item["label"] for item in default_resp.json()] == [
        "Программы обучения",
        "Подача документов",
        "Проходные баллы",
        "Общежитие",
    ]

    async with maker.begin() as session:
        session.add_all(
            [
                FaqEntry(
                    id="0001",
                    question="Когда начинается приём документов на бюджет?",
                    aliases=[],
                    answer="20 июня.",
                    verification_status="draft",
                ),
                FaqEntry(
                    id="0002",
                    question="Сколько стоит обучение на ФИТ?",
                    aliases=[],
                    answer="Уточняйте в прайсе.",
                    verification_status="confirmed",
                ),
                FaqEntry(
                    id="0003",
                    question=(
                        "Какие документы нужно принести в приёмную комиссию "
                        "при очной подаче заявления в университет?"
                    ),
                    aliases=[],
                    answer="Паспорт и аттестат.",
                    verification_status="confirmed",
                ),
            ]
        )

    faq_resp = await client.get(f"{BASE}/suggestions", headers=auth())
    assert faq_resp.status_code == 200
    faq_items = faq_resp.json()
    assert len(faq_items) == 2
    assert faq_items[0] == {
        "label": "Сколько стоит обучение на ФИТ?",
        "question": "Сколько стоит обучение на ФИТ?",
    }
    assert faq_items[1]["label"].endswith("…")
    assert len(faq_items[1]["label"]) <= 40
    assert faq_items[1]["question"].startswith("Какие документы нужно принести")

    custom = [{"label": "Свои вопросы", "question": "Как поступить по олимпиаде?"}]
    async with maker() as session:
        await SettingsService(session).set_value(
            "mini_app_suggestions", json.dumps(custom)
        )

    custom_resp = await client.get(f"{BASE}/suggestions", headers=auth())
    assert custom_resp.status_code == 200
    assert custom_resp.json() == custom


async def test_profile_persistence_validation_and_owner_isolation(mini_api, monkeypatch):
    client, _ = mini_api

    initial = await client.get(f"{BASE}/profile", headers=auth())
    assert initial.status_code == 200, initial.text
    assert initial.json() == {"exam_score": None, "completed_steps": []}

    for invalid in [
        {"exam_score": -1, "completed_steps": []},
        {"exam_score": 401, "completed_steps": []},
        {"exam_score": True, "completed_steps": []},
        {"exam_score": 250, "completed_steps": ["   "]},
        {"exam_score": 250, "completed_steps": ["x" * 65]},
        {
            "exam_score": 250,
            "completed_steps": [f"step_{i}" for i in range(51)],
        },
    ]:
        bad = await client.put(f"{BASE}/profile", json=invalid, headers=auth())
        assert bad.status_code == 422

    saved = await client.put(
        f"{BASE}/profile",
        json={
            "exam_score": 278,
            "completed_steps": [" docs_submit ", "lists_publish", "docs_submit"],
        },
        headers=auth(),
    )
    assert saved.status_code == 200, saved.text
    assert saved.json() == {
        "exam_score": 278,
        "completed_steps": ["docs_submit", "lists_publish"],
    }

    assert (await client.get(f"{BASE}/profile", headers=auth())).json() == saved.json()

    # Different external_id or platform must be isolated
    assert (await client.get(f"{BASE}/profile", headers=auth(external_id=43))).json() == {
        "exam_score": None,
        "completed_steps": [],
    }
    assert (await client.get(f"{BASE}/profile", headers=auth(platform="max"))).json() == {
        "exam_score": None,
        "completed_steps": [],
    }

    # Different instance_id must also be isolated
    monkeypatch.setenv("MINI_APP_INSTANCE_ID", "other")
    assert (
        await client.get(f"{BASE}/profile", headers=auth(instance="other"))
    ).json() == {"exam_score": None, "completed_steps": []}
